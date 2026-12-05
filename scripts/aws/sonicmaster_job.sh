#!/usr/bin/env bash
# Runs ON the EC2 instance (launch_train.sh with JOB_SCRIPT=scripts/aws/sonicmaster_job.sh).
# Renders SonicMaster (automatic mode) on the full listening-test recordings, uploads the result,
# then powers off. No HF token here: the public code (GitHub @ ab32b2d) and weights
# (amaai-lab/SonicMaster) are fetched directly; only the gated SAO VAE is staged in the private
# bucket ($UME_BUCKET) by the Mac (s3://…/third_party/sao_vae/vae/{config.json,diffusion_pytorch_model.safetensors}).
#   bash scripts/aws/sonicmaster_job.sh RUN_NAME
set -uo pipefail
RUN=$1
BUCKET=${UME_BUCKET:?set UME_BUCKET=s3://your-bucket}
PY=/opt/pytorch/bin/python
cd "$(dirname "$0")/../.."
LOG=~/$RUN.log
say() { echo "[sonicmaster $(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
up() { aws s3 cp "$LOG" "$BUCKET/runs/listen/sonicmaster/$RUN.log" --only-show-errors; }

say "pip install (diffusers/transformers versions from requirements_sonic.txt)"
/opt/pytorch/bin/pip install -q "diffusers==0.30.0" "transformers==4.44.0" "accelerate==0.34.2" \
  safetensors sentencepiece soundfile pyyaml pandas datasets   # torch + torchaudio: DLAMI 2.7 as installed 2>&1 | tail -3 | tee -a "$LOG"
say "sync weights + inputs"
git clone -q https://github.com/AMAAI-Lab/SonicMaster.git ~/sm/repo && git -C ~/sm/repo checkout -q ab32b2d
mkdir -p ~/sm/ckpt && curl -sSL -o ~/sm/ckpt/model.safetensors \
  https://huggingface.co/amaai-lab/SonicMaster/resolve/main/model.safetensors
aws s3 sync "$BUCKET/third_party/sao_vae" ~/sm/sao --only-show-errors
aws s3 sync "$BUCKET/runs/listen/sonicmaster/upload" ~/sm/in --only-show-errors
ls -la ~/sm/* | tee -a "$LOG"; up
say "render"
$PY scripts/sonicmaster_render.py --repo ~/sm/repo --ckpt ~/sm/ckpt/model.safetensors \
  --vae-dir ~/sm/sao --out ~/sm/out ~/sm/in/*.wav 2>&1 | tee -a "$LOG"
say "exit $? → upload"
aws s3 sync ~/sm/out "$BUCKET/runs/listen/sonicmaster/download" --only-show-errors
nvidia-smi --query-gpu=name,memory.used --format=csv | tee -a "$LOG"
up
[[ -n ${NO_SHUTDOWN:-} ]] || sudo shutdown -h now
