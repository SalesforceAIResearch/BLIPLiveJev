# Inference examples and recorded results

This document contains the inference commands and the complete result tables
currently associated with the released evaluation path. Run commands from the
repository root.

## Shared inference contract

All examples use the following controller/generator division:

- The Qwen3.5-2B-based Jev controller reads the causal video history and emits
  learned scores for Silence, Hold, and Response.
- Evaluation selects the raw argmax of those three scores.
- On Response frames, the frozen Qwen3.5-35B-A3B MoE backend generates answer
  text greedily with a 96-token limit.
- Frames are sampled at 1 FPS with a maximum 32-frame causal context.
- Recent self-generated actions and answers are part of the next controller
  observation; one older response is retained as memory after it leaves the
  frame window.

No response margin, score mixing, temperature calibration, cooldown, or
heuristic response suppression is applied.

## Environment and inputs

Install the locked inference environment:

```bash
uv sync --locked --extra runtime --extra fast-kernels
```

The launcher uses node-local NVMe storage for compiler and kernel caches. The
default mount is `/opt/dlami/nvme`; set `BLIP_NVME_ROOT` when the machine exposes
its local NVMe at a different path.

The commands below expect:

- a portable controller checkpoint containing the LoRA adapter and pointer head;
- the frozen generator adapter configured in `configs/generator.yaml`;
- a prepared JSONL manifest whose video paths exist on the launch machine; and
- eight visible GPUs for the recorded configuration.

## WEB

Run or resume WEB inference:

```bash
LD_LIBRARY_PATH= HF_HUB_OFFLINE=1 \
bash scripts/eval_rl.sh \
  --checkpoint checkpoints/blip-live-jev/rl_s320 \
  --benchmark web \
  --manifest data/prepared/web.jsonl \
  --generator-config configs/generator.yaml \
  --output-dir outputs/evaluation/rl_s320/web \
  --gpus 8 \
  --stage infer
```

The recorded RL-320 result covers all **500 WEB videos** and uses GPT-4.1
judging.

| omega | PAUC-F | PAUC recall component |
| ---: | ---: | ---: |
| 0.0 | 53.76 | 42.24 |
| 0.5 | 58.50 | 48.41 |
| 1.0 | 62.79 | 54.57 |

Fire precision was **73.92%**. Eight-GPU inference took **32m 29s**, and judging
took **2m 09s**.

## EGO

Run or resume optimized EGO inference:

```bash
env -u PYTHONPATH LD_LIBRARY_PATH= HF_HUB_OFFLINE=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
bash scripts/eval_rl.sh \
  --checkpoint checkpoints/blip-live-jev/rl_s320 \
  --benchmark ego \
  --manifest data/prepared/ego.jsonl \
  --generator-config configs/generator.yaml \
  --output-dir outputs/evaluation/rl_s320/ego \
  --gpus 8 \
  --stage infer \
  --optimized 1 \
  --conv-activation-compat 1
```

The recorded RL-320 result covers all **326 EGO videos**, uses GPT-4.1 judging,
and used optimized inference without persistent visual-cache loading.

| omega | PAUC-F | PAUC recall component |
| ---: | ---: | ---: |
| 0.0 | 41.81 | 34.20 |
| 0.5 | 43.76 | 36.88 |
| 1.0 | 45.59 | 39.57 |

Fire precision was **53.78%**. Launch-to-final-worker inference took **57m 38s**,
and judging took **1m 13s**.

## Current checkpoint comparison

The following table collects all currently recorded WEB/EGO PAUC-F results at
omega 0.5.

| Benchmark | Original SFT `sft_s8k` | Documented RL-320 reference | BLIP-only parent 3086 | Mixed curriculum 5741 | Change vs parent |
| --- | ---: | ---: | ---: | ---: | ---: |
| WEB | 54.71 | 58.50 | 50.33 | 51.73 | +1.40 |
| EGO | 42.83 | 43.76 | 34.18 | 34.58 | +0.39 |

The directly matched corrective comparison is **parent 3086 versus curriculum
5741**. Those checkpoints used the same full WEB500/EGO326 manifests, frozen
MoE generator, GPT-4.1 judge, cached-vision runtime, and input-alignment-256
configuration. The original SFT checkpoint was subsequently evaluated with that
same paired protocol.

RL-320 remains a separately recorded historical reference. Its WEB result used
the reference runtime recorded for that run; its EGO result used optimized uv
inference without persistent visual-cache loading. It must not be interpreted as
the parent baseline for the 3086-to-5741 curriculum comparison.

For the matched corrective pair:

- On WEB, physical fires fell from 1,525 to 735, precision rose from 54.30% to
  73.20%, and the PAUC recall component fell from 46.91% to 40.00%.
- On EGO, physical fires rose from 1,019 to 2,320, precision fell from 33.66% to
  29.22%, and the PAUC recall component rose from 34.72% to 42.33%.

The changes over the parent were modest and do not establish a large gain.

## Scoring saved predictions

Inference and judging are separate. After inference and shard merging, install
the judge extra and run the existing scoring stage:

```bash
uv sync --locked --extra runtime --extra fast-kernels --extra judge
bash scripts/eval_rl.sh \
  --checkpoint checkpoints/blip-live-jev/rl_s320 \
  --benchmark web \
  --manifest data/prepared/web.jsonl \
  --output-dir outputs/evaluation/rl_s320/web \
  --gpus 8 \
  --stage score
```

Judging reads `OPENAI_API_KEY`, or `X_API_KEY` together with `OPENAI_BASE_URL`.
Credentials belong in the environment or an ignored `.env` file and must never
be committed.

## Output files

Each evaluation directory contains:

- `eval.json`: resolved evaluation configuration;
- `contract.rankNN.json`: per-rank model, manifest, and runtime identity;
- `predictions.rankNN.jsonl`: resumable per-rank prediction shards;
- `predictions.jsonl`: verified merged predictions;
- `progress.rankNN.json`: atomic progress records;
- `complete.rankNN.json`: worker-completion markers; and
- scoring reports and per-video judgments when the score stage is run.

Each prediction contains the question ID, generated response list, and complete
controller action trace, including the three unmodified learned scores at every
decision.
