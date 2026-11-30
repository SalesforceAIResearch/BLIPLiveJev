# BLIP-Live-Jev

BLIP-Live-Jev is a pretrained streaming-video response controller. At each
frame, the controller selects **Silence**, **Hold**, or **Response**. When it
selects Response, a separate frozen mixture-of-experts (MoE) model generates
the answer text.

This repository currently contains the pretrained inference and evaluation
path. Training code and training data are not included.

## Model configuration

| Component | Configuration |
| --- | --- |
| Controller backbone | `Qwen/Qwen3.5-2B` |
| Controller adaptation | LoRA with a learned pointer head |
| Answer generator | `Qwen/Qwen3.5-35B-A3B` with a frozen adapter |
| Streaming input | 1 FPS, up to 32 causal frames, 144 visual tokens per frame |
| Controller actions | Silence, Hold, Response |
| Action selection | Raw learned argmax |
| Answer decoding | Greedy, up to 96 new tokens |

The evaluator does not apply response margins, temperature calibration,
cooldowns, logit offsets, or other inference-time score adjustments.

## Installation

The locked environment targets Linux x86-64 with Python 3.12, CUDA 12.8,
PyTorch 2.11, Transformers 5.5, and PEFT 0.18.

```bash
uv sync --locked --extra runtime --extra fast-kernels
```

Install judging support only when reproducing the reported GPT-4.1 scores:

```bash
uv sync --locked --extra runtime --extra fast-kernels --extra judge
```

The fast-kernel installation compiles `causal-conv1d` against the installed
PyTorch runtime and therefore requires a compatible CUDA toolkit.

## Checkpoints

Model weights are not stored in Git. A portable controller checkpoint has this
layout:

```text
checkpoint/
├── commit.json
├── model.json
├── pointer_head.pt
└── controller_adapter/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

Set `checkpoint` in `configs/eval.yaml` to the downloaded controller checkpoint.
Set the frozen answer-generator backbone, revision, and adapter checkpoint in
`configs/generator.yaml`. Both base-model revisions are pinned in the supplied
configuration files.

## Inference

The release uses the same manifest-based evaluation flow as the recorded
experiments. Given an existing WEB or EGO manifest:

```bash
bash scripts/eval_rl.sh \
  --checkpoint checkpoints/pretrained \
  --benchmark web \
  --manifest data/prepared/web.jsonl \
  --output-dir outputs/web \
  --gpus 8 \
  --stage infer \
  --optimized 1 \
  --conv-activation-compat 1
```

The underlying command is unchanged:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m blip_live evaluate --config outputs/web/eval.json
python -m blip_live merge --output outputs/web
```

The launcher supports safe resume: each rank writes an atomic prediction shard,
and completed episodes are not repeated. See [examples/README.md](examples/README.md)
for complete WEB and EGO commands, recorded results, runtime notes, and output
formats.

## Recorded reference results

The documented RL-320 reference checkpoint produced the following judged
PAUC-F scores at omega 0.5:

| Benchmark | Population | PAUC-F |
| --- | ---: | ---: |
| WEB | 500 videos | 58.50 |
| EGO | 326 videos | 43.76 |

These are historical reference results, not a claim that every checkpoint in
the examples was evaluated under one identical runtime. The examples document
the exact protocols and the directly comparable checkpoint pairs.

## Repository layout

- `src/blip_live/models/`: pretrained controller, pointer head, frozen generator,
  and checkpoint validation.
- `src/blip_live/evaluation/`: causal rollout, resumable inference, judging, and
  reporting.
- `src/blip_live/data/`: manifest validation, exact frame decoding, and optional
  visual-feature caching.
- `src/blip_live/_vendor/`: required runtime and metric implementations.
- `configs/`: pinned model, generator, and evaluation settings.
- `scripts/`: the recorded multi-GPU evaluation launcher and storage wrapper.
- `examples/`: reproducible commands and all currently recorded results.

## License and responsible use

The code is licensed under the [Apache License, Version 2.0](LICENSE.txt).
Third-party models, model weights, datasets, and dependencies remain subject to
their own licenses and terms.

See [AI_ETHICS.md](AI_ETHICS.md), [CONTRIBUTING.md](CONTRIBUTING.md),
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md).
