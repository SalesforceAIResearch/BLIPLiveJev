#!/usr/bin/env bash
# Run on every launch node. No writes or symlink changes in the shared checkout.
set -euo pipefail
nvme_root="${BLIP_NVME_ROOT:-/opt/dlami/nvme}"
if ! mountpoint -q "$nvme_root"; then
    echo "Verified node-local NVMe mount required; set BLIP_NVME_ROOT for this node." >&2
    exit 1
fi
scratch_root="$nvme_root/blip-live-jev/$(hostname)/tmp"
mkdir -p "$scratch_root"/{torchinductor,triton,cuda,extensions,kernels}
export TMPDIR="$scratch_root"
export TORCHINDUCTOR_CACHE_DIR="$scratch_root/torchinductor"
export TRITON_CACHE_DIR="$scratch_root/triton"
export CUDA_CACHE_PATH="$scratch_root/cuda"
export TORCH_EXTENSIONS_DIR="$scratch_root/extensions"
export PYTORCH_KERNEL_CACHE_PATH="$scratch_root/kernels"
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="$repo_root/.cache/huggingface"
export TORCH_HOME="$repo_root/.cache/torch"
export XDG_CACHE_HOME="$repo_root/.cache"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
if (($# == 0)); then
    echo "Usage: scripts/with_storage.sh <command> [args...]" >&2
    exit 2
fi
exec "$@"
