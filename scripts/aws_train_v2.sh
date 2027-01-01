#!/usr/bin/env bash
# Version 2 training on a rented or free GPU machine with 4 CPU cores and a T4: an AWS
# g4dn.xlarge (notebook 12) or a Kaggle notebook (notebook 13).
#
# The same commands and settings as notebook 11, sections 4 to 6. Only the machine differs, and
# the data loaders use 4 processes instead of Colab's 2 (see docs/DECISIONS.md, 2027-01-01).
# Data comes from an S3 bucket and every result goes back to it; notebook 12 copies the data
# from Drive to the bucket first and the results back to Drive afterwards.
#
# Steps, each safe to run again (a finished step is skipped or resumes where it stopped):
#   setup     Python 3.12 environment with this repository, PyTorch and timm
#   data      manifests and the patch archive from S3
#   seeds     ConvNeXt-T seeds 0, 1 and 2, 15 epochs each; every seed resumes from its last
#             finished epoch (seed 0 from the checkpoint Colab saved)
#   ensemble  average the seeds' logits and calibrate (a minute)
#   probe     DINOv2 features, probe fit and calibration
#   upload    every results folder to S3 (also done after each seed and every few minutes)
#
# Run inside tmux, so closing the browser does not stop it:
#   BUCKET=s3://your-bucket bash scripts/aws_train_v2.sh          # every step, in order
#   BUCKET=s3://your-bucket bash scripts/aws_train_v2.sh seeds    # only the named steps
# Where Python with PyTorch is already installed (Kaggle), skip setup and name that Python:
#   PY=python WORK=/tmp/rw BUCKET=s3://your-bucket bash scripts/aws_train_v2.sh data seeds ...
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET first, e.g. BUCKET=s3://reefwatch-data-1234}"
BUCKET="${BUCKET%/}"
WORK="${WORK:-$HOME/rw}"      # data root on this machine (plays the part of ROOT on Drive)
SEEDS="${SEEDS:-0 1 2}"
WORKERS="${WORKERS:-4}"
SYNC_EVERY="${SYNC_EVERY:-300}"  # seconds between uploads of the running seed (only changes go)
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"  # fallback PyTorch build
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$HOME/venv"
PY="${PY:-$VENV/bin/python}"
STEPS="${*:-setup data seeds ensemble probe upload}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-ap-south-1}"
export PATH="$HOME/.local/bin:$PATH"
cd "$REPO"  # configs/ are read relative to the repository

# A real GPU operation: a PyTorch build can see the GPU and still lack code for the T4.
GPU_CHECK="import torch; x = torch.ones(64, 64, device='cuda'); assert (x @ x).sum().item() == 64 ** 3"

log() { echo "$(date '+%H:%M:%S') $*"; }
stop() { pkill -P "$1" 2>/dev/null || true; kill "$1" 2>/dev/null || true; }  # a job and its sleep
trap 'for j in $(jobs -p); do stop "$j"; done' EXIT
s3() { if command -v aws >/dev/null; then aws s3 "$@"; else "$VENV/bin/aws" s3 "$@"; fi; }
up() { s3 sync "$WORK/results/$1" "$BUCKET/results/$1" --exclude "*.tmp*" --only-show-errors; }
train_args() {  # notebook 11, section 4
  echo data.root="$WORK" data.manifests=data/manifests_v2 data.patches="$WORK/patches_v2" \
    epochs=15 seed="$1" out_dir="$WORK/results/convnext_m_official_seed$1" workers="$WORKERS"
}

setup() {
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  if [ ! -x "$PY" ]; then
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    uv venv -p 3.12 "$VENV"
    uv pip install --python "$PY" -e "$REPO" torch torchvision timm
    command -v aws >/dev/null || uv pip install --python "$PY" awscli
  fi
  if ! "$PY" -c "$GPU_CHECK" 2>/dev/null; then
    log "this PyTorch build does not run on the GPU driver here; installing one from $TORCH_INDEX"
    uv pip install --python "$PY" --reinstall-package torch --reinstall-package torchvision \
      --index-url "$TORCH_INDEX" torch torchvision
    "$PY" -c "$GPU_CHECK"
  fi
  "$PY" -c "import torch, timm; print('torch', torch.__version__, '| timm', timm.__version__, \
'| GPU', torch.cuda.get_device_name(0))"
}

data() {
  mkdir -p "$WORK/data" "$WORK/results"
  s3 sync "$BUCKET/data/manifests_v2" "$WORK/data/manifests_v2" --only-show-errors
  if [ ! -f "$WORK/patches_v2/.complete" ]; then
    log "downloading and unpacking the patch archive"  # streamed: no second copy on disk
    s3 cp "$BUCKET/data/patches_v2_jpg.tar" - | tar -xf - -C "$WORK"
    touch "$WORK/patches_v2/.complete"
  fi
  log "$(find "$WORK/patches_v2" -name '*.jpg' | wc -l) patch files (576347 expected)"
}

seeds() {
  for s in $SEEDS; do
    name="convnext_m_official_seed$s"
    run="$WORK/results/$name"
    if [ ! -d "$run" ]; then  # first time on this machine: carry on from what was saved before
      s3 sync "$BUCKET/results/$name" "$run" --only-show-errors
    fi
    if [ -f "$run/summary.json" ]; then  # written after the last epoch and the val/cal logits
      log "seed $s already finished"
      continue
    fi
    log "seed $s"
    (while sleep "$SYNC_EVERY"; do up "$name" || true; done) 2>/dev/null &
    saver=$!
    # shellcheck disable=SC2046  # the arguments contain no spaces
    "$PY" -m reefwatch.models.train --set $(train_args "$s")
    stop "$saver"
    up "$name"
    "$PY" -c "import pandas as pd; print(pd.read_csv('$run/history.csv').round(4).to_string(index=False))"
  done
}

ensemble() {  # notebook 11, section 5
  r="$WORK/results"
  "$PY" -m reefwatch.models.ensemble --out "$r/convnext_m_official_ensemble" \
    --members "$r/convnext_m_official_seed0" "$r/convnext_m_official_seed1" \
    "$r/convnext_m_official_seed2"
  up convnext_m_official_ensemble
}

probe() {  # notebook 11, section 6
  p="$WORK/results/dinov2_probe_m_official"
  "$PY" -m reefwatch.models.probe --set data.root="$WORK" data.manifests=data/manifests_v2 \
    data.patches="$WORK/patches_v2" out_dir="$p" workers="$WORKERS"
  "$PY" -m reefwatch.models.calibrate --run "$p"
  up dinov2_probe_m_official
}

upload() {
  for d in "$WORK"/results/*/; do
    [ -d "$d" ] && up "$(basename "$d")"
  done
  log "results are in $BUCKET/results"
}

for step in $STEPS; do
  case "$step" in
    setup | data | seeds | ensemble | probe | upload) log "== $step"; "$step" ;;
    *) echo "unknown step: $step (setup data seeds ensemble probe upload)" >&2; exit 2 ;;
  esac
done
