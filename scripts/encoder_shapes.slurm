#!/bin/bash
# Create ./venv if needed, then check the four frozen encoder shapes on one RTX 6000.
# Same preamble as scripts/train.slurm.
#
#   sbatch --job-name=encoder_shapes scripts/encoder_shapes.slurm

##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=encoder_shapes
#SBATCH --time=03:00:00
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

if [[ ! -x ./venv/bin/python ]]; then
  python -m venv ./venv
fi
source ./venv/bin/activate
set -euo pipefail

# Home is over quota. Keep pip's unpack directory and wheel cache on scratch.
export TMPDIR=/scratch/user/keshav-kapur/Vision-Encoder-Proposal/.tmp
export PIP_CACHE_DIR=/scratch/user/keshav-kapur/Vision-Encoder-Proposal/.pip-cache
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"

if [[ ! -f ./venv/.requirements-installed ]]; then
  python -m pip install -U pip
  python -m pip install --timeout 180 --no-cache-dir -r requirements.txt
  touch ./venv/.requirements-installed
fi

mkdir -p logs
export HF_HOME=/scratch/user/keshav-kapur/hf_cache
mkdir -p "$HF_HOME"
hf auth login --token "$(tr -d '[:space:]' < /scratch/user/keshav-kapur/hf_cache/token)"

echo "=== encoder shape check host=$(hostname) ==="
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m src.encoders
echo "Script Ended"
