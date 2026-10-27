#!/bin/bash
# P1 smoke test: dummy losses, 32 cached Imagenette maps, a few training steps.
# Same preamble as scripts/train.slurm.
#
#   sbatch --job-name=encoder_smoke scripts/smoke.slurm

##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=encoder_smoke
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err
#SBATCH --gres=gpu:rtx:1
#SBATCH --partition=gpu

#First Executable Line
source ~/.bashrc

module load WebProxy/0000

cd /scratch/user/keshav-kapur/Vision-Encoder-Proposal
module load GCCcore/13.2.0 Python/3.11.5 FFmpeg/6.0

source ./venv/bin/activate
set -euo pipefail

mkdir -p logs .tmp
export HF_HOME=/scratch/user/keshav-kapur/hf_cache
export TMPDIR=/scratch/user/keshav-kapur/Vision-Encoder-Proposal/.tmp
export TORCH_HOME=/scratch/user/keshav-kapur/Vision-Encoder-Proposal/.torch
export XDG_CACHE_HOME=/scratch/user/keshav-kapur/Vision-Encoder-Proposal/.cache
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$TMPDIR" "$TORCH_HOME" "$XDG_CACHE_HOME"

# Read the token into the environment. Do not call `hf auth login` here:
# parallel jobs rewrite the shared token store and some of them fail.
export HF_TOKEN="$(tr -d '[:space:]' < /scratch/user/keshav-kapur/hf_cache/token)"

echo "=== smoke host=$(hostname) ==="
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m src.smoke
echo "Script Ended"
