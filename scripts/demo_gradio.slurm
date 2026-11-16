#!/bin/bash
# Gradio demo on one A100. The server listens on port 18760.
#
#   sbatch --time=01:00:00 scripts/demo_gradio.slurm --check
#   sbatch --time=04:00:00 scripts/demo_gradio.slurm

##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=gradio_demo
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err
#SBATCH --gres=gpu:a100:1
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
export PYTHONDONTWRITEBYTECODE=1
export GRADIO_ANALYTICS_ENABLED=0
export NO_PROXY=localhost,127.0.0.1
export no_proxy="${NO_PROXY}"
mkdir -p "$HF_HOME" "$TMPDIR" "$TORCH_HOME" "$XDG_CACHE_HOME"

# Read the token into the environment. Do not call `hf auth login` here.
export HF_TOKEN="$(tr -d '[:space:]' < /scratch/user/keshav-kapur/hf_cache/token)"

echo "=== gradio demo host=$(hostname) port=18760 args=$* ==="
python -m src.demo_gradio --port 18760 "$@"
echo "Script Ended"
