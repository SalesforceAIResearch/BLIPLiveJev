#!/usr/bin/env bash
# Prepare, evaluate, and score one benchmark using the existing Python CLI.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
checkpoint= benchmark= annotations= video_root= manifest= output_dir=
generator_config=configs/generator.yaml
model_config=configs/model.yaml
gpus=8
stage=all
limit=0
fast_eval=1
verify_reference=0
optimized=0
merge_lora=0
visual_cache_root=
conv_compat=0
python_bin="${BLIP_PYTHON:-python}"
usage() {
    echo 'Usage: scripts/eval_rl.sh --checkpoint PATH --benchmark web|ego|web,ego --output-dir PATH'
    echo '  --manifest PATH | --annotations PATH --video-root PATH'
    echo '  [--generator-config PATH] [--model-config PATH] [--gpus N]'
    echo '  [--stage all|prepare|infer|score] [--limit N] [--python PATH]'
    echo '  [--fast-eval 0|1] (default: 1; combined benchmarks require --manifest)'
    echo '  [--verify-reference 0|1] (pilot replay against the singleton reference)'
    echo '  [--optimized 0|1] [--merge-lora 0|1] (frozen inference only)'
    echo '  [--visual-cache-root PATH] (optional existing persistent feature cache)'
    echo '  [--conv-activation-compat 0|1] (preserve pre-activation BF16 rounding)'
}
while (($#)); do
    case "$1" in
        --checkpoint) checkpoint="$2";;
        --benchmark) benchmark="${2,,}";;
        --annotations) annotations="$2";;
        --video-root) video_root="$2";;
        --manifest) manifest="$2";;
        --output-dir) output_dir="$2";;
        --generator-config) generator_config="$2";;
        --model-config) model_config="$2";;
        --gpus) gpus="$2";;
        --stage) stage="$2";;
        --limit) limit="$2";;
        --fast-eval) fast_eval="$2";;
        --verify-reference) verify_reference="$2";;
        --optimized) optimized="$2";;
        --merge-lora) merge_lora="$2";;
        --visual-cache-root) visual_cache_root="$2";;
        --conv-activation-compat) conv_compat="$2";;
        --python) python_bin="$2";;
        -h|--help) usage; exit 0;;
        *) usage >&2; exit 2;;
    esac
    shift 2
done
[[ -n "$checkpoint" && -n "$output_dir" && "$benchmark" =~ ^(web|ego|web,ego)$ ]] || { usage >&2; exit 2; }
[[ "$fast_eval" =~ ^[01]$ ]] || exit 2
[[ "$verify_reference" =~ ^[01]$ ]] || exit 2
[[ "$optimized" =~ ^[01]$ && "$merge_lora" =~ ^[01]$ ]] || exit 2
[[ "$conv_compat" =~ ^[01]$ ]] || exit 2
[[ "$gpus" =~ ^[1-9][0-9]*$ && "$limit" =~ ^[0-9]+$ && "$stage" =~ ^(all|prepare|infer|score)$ ]] || exit 2
if [[ "${BLIP_STORAGE_READY:-}" != 1 ]]; then
    export BLIP_STORAGE_READY=1
    exec bash scripts/with_storage.sh bash "$0" \
        --checkpoint "$checkpoint" --benchmark "$benchmark" --output-dir "$output_dir" \
        --annotations "$annotations" --video-root "$video_root" --manifest "$manifest" \
        --generator-config "$generator_config" --model-config "$model_config" \
        --gpus "$gpus" --stage "$stage" --limit "$limit" --fast-eval "$fast_eval" \
        --verify-reference "$verify_reference" --optimized "$optimized" \
        --merge-lora "$merge_lora" --visual-cache-root "$visual_cache_root" \
        --conv-activation-compat "$conv_compat" --python "$python_bin"
fi
export PYTHONPATH="$repo_root/src:${PYTHONPATH:-}"
mkdir -p "$output_dir"
exec 9>"$output_dir/launcher.lock"
flock -n 9 || { echo 'Another launcher is using this output directory' >&2; exit 1; }
exec > >(tee -a "$output_dir/launcher.log") 2>&1
echo "[$(date -u +%FT%TZ)] benchmark=$benchmark stage=$stage gpus=$gpus"
# JSON is valid YAML. Save resolved inputs and refuse incompatible resume settings.
"$python_bin" - "$checkpoint" "$benchmark" "$annotations" "$video_root" "$manifest" "$output_dir" "$generator_config" "$model_config" "$limit" "$fast_eval" "$verify_reference" "$optimized" "$merge_lora" "$visual_cache_root" "$conv_compat" <<'PY'
import json, sys
from pathlib import Path
from blip_live.io import atomic_json, load_config, rows, dump_rows
from blip_live.data.prepare import prepare
from blip_live.models.checkpoints import checkpoint_path, import_checkpoint
checkpoint, benchmark, annotations, video_root, manifest, output, generator, model, limit, fast, verify_reference, optimized, merge_lora, visual_cache_root, conv_compat = sys.argv[1:]
directory = Path(output).resolve()
source = checkpoint_path(checkpoint)
if not (source / 'model.json').exists():
    imported = directory.parent / (source.name + '-inference')
    if not imported.exists():
        import_checkpoint(source, imported, load_config(model))
    if json.loads((imported / 'import.json').read_text())['source'] != str(source):
        raise ValueError('Imported checkpoint source differs')
    # Ensure a resumed import still matches the requested source weights.
    from blip_live.io import sha256
    for name in ('controller_adapter/adapter_model.safetensors', 'pointer_head.pt'):
        if sha256(source / name) != sha256(imported / name):
            raise ValueError('Imported checkpoint weights differ from source')
    checkpoint = imported
else:
    checkpoint = source
if manifest:
    manifest = Path(manifest).resolve()
else:
    if ',' in benchmark or not annotations or not video_root:
        raise ValueError('Provide a prepared --manifest or annotations and video-root for one benchmark')
    manifest = directory / 'manifest.full.jsonl'
    preparation = dict(kind=benchmark, annotations=str(Path(annotations).resolve()),
                       video_root=str(Path(video_root).resolve()), output=str(manifest))
    preparation_path = directory / 'prepare.json'
    if preparation_path.exists() and json.loads(preparation_path.read_text()) != preparation:
        raise ValueError('Preparation inputs changed')
    atomic_json(preparation_path, preparation)
    if not manifest.exists():
        prepare(preparation)
specs = list(rows(manifest))
if not specs or {s['suite'] for s in specs} != set(benchmark.split(',')):
    raise ValueError('Manifest does not match benchmark')
if int(limit):
    selected = directory / 'manifest.subset.jsonl'
    subset = specs[:int(limit)]
    if selected.exists() and list(rows(selected)) != subset:
        raise ValueError('Subset changed')
    dump_rows(selected, subset)
    manifest = selected
config = dict(checkpoint=str(checkpoint), manifest=str(manifest), output_dir=str(directory),
              generator=load_config(generator), judge_model='gpt-4.1', judge_concurrency=8)
if fast == '1':
    config['fast_eval'] = True
if verify_reference == '1':
    config['verify_reference'] = True
if optimized == '1':
    config['inference_optimized'] = True
if merge_lora == '1':
    config['merge_lora'] = True
if conv_compat == '1':
    config['conv_activation_compat'] = True
if visual_cache_root:
    config['visual_cache_root'] = str(Path(visual_cache_root).resolve())
target = directory / 'eval.json'
if target.exists() and json.loads(target.read_text()) != config:
    raise ValueError('Evaluation inputs changed; use a new output directory')
atomic_json(target, config)
print(json.dumps(dict(config=str(target), episodes=min(len(specs), int(limit)) if int(limit) else len(specs))), flush=True)
PY
if [[ "$stage" == all || "$stage" == infer ]]; then
    "$python_bin" -m torch.distributed.run --standalone --nproc-per-node="$gpus" \
        -m blip_live evaluate --config "$output_dir/eval.json"
    "$python_bin" -m blip_live merge --output "$output_dir"
fi
if [[ "$stage" == all || "$stage" == score ]]; then
    if [[ -f "$repo_root/.env" ]]; then
        set -a
        source "$repo_root/.env"
        set +a
    fi
    if [[ -n "${X_API_KEY:-}" && -z "${OPENAI_BASE_URL:-}" ]]; then
        echo 'OPENAI_BASE_URL is required when X_API_KEY is set' >&2
        exit 2
    fi
    "$python_bin" -m blip_live score --config "$output_dir/eval.json"
fi
echo "[$(date -u +%FT%TZ)] complete benchmark=$benchmark stage=$stage"
