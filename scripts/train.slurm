#!/bin/bash
# One cell. Same preamble as LLMs-Exploratory-Bias-Mitigation/script/Fine-Tuning/refresh_sft.slurm.
# Training runs on a 40GB A100.
#
#   sbatch --job-name=cache_clip_imagenette scripts/train.slurm cache clip imagenette
#   sbatch --job-name=recon_clip_imagenette scripts/train.slurm reconstruction clip imagenette
#   sbatch --job-name=retrieval_clip_imagenette scripts/train.slurm retrieval clip imagenette
#   sbatch --job-name=seg_clip_pets scripts/train.slurm segmentation clip pets
#   sbatch --job-name=efficiency_clip_imagenette scripts/train.slurm efficiency clip imagenette

##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=vision-encoder
#SBATCH --time=10:00:00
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
mkdir -p "$HF_HOME" "$TMPDIR" "$TORCH_HOME" "$XDG_CACHE_HOME"

# Read the token into the environment. Do not call `hf auth login` here:
# parallel jobs rewrite the shared token store and some of them fail.
export HF_TOKEN="$(tr -d '[:space:]' < /scratch/user/keshav-kapur/hf_cache/token)"

TASK=${1:?task: cache|reconstruction|retrieval|segmentation|efficiency}
ENCODER=${2:?encoder: clip|dinov2|mae|sdvae}
if [[ "$TASK" == efficiency ]]; then
  DATASET=""
else
  DATASET=${3:?dataset: imagenette|food101|eurosat|quickdraw|pets|voc|celebamask|kvasir}
fi

case "$ENCODER" in
  clip|dinov2|mae|sdvae) ;;
  *) echo "ERROR: unknown encoder $ENCODER"; exit 1 ;;
esac

if [[ -n "$DATASET" ]]; then
  case "$DATASET" in
    imagenette|food101|eurosat|quickdraw|pets|voc|celebamask|kvasir) ;;
    *) echo "ERROR: unknown dataset $DATASET"; exit 1 ;;
  esac
fi

if [[ "$TASK" == segmentation ]]; then
  case "$DATASET" in
    pets|voc|celebamask|kvasir) ;;
    *) echo "ERROR: segmentation is only defined for pets, voc, celebamask, and kvasir"; exit 1 ;;
  esac
fi

echo "=== vision-encoder task=$TASK encoder=$ENCODER dataset=$DATASET host=$(hostname) ==="

case "$TASK" in
  cache)
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m src.cache --encoder "$ENCODER" --dataset "$DATASET"
    ;;
  reconstruction|retrieval|segmentation)
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m src.train --task "$TASK" --encoder "$ENCODER" --dataset "$DATASET"
    ;;
  efficiency)
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m src.evaluate --task efficiency --encoder "$ENCODER"
    ;;
  *)
    echo "ERROR: unknown task $TASK"
    exit 1
    ;;
esac

echo "Script Ended"
