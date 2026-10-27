#!/bin/bash
# Shrink feature files that stored a whole batch in each map.
# CPU only. Same modules as scripts/train.slurm, no GPU.
#
#   sbatch scripts/repack_cache.slurm

##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=cache_repack
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err
#SBATCH --partition=medium

#First Executable Line
source ~/.bashrc

module load WebProxy/0000

cd /scratch/user/keshav-kapur/Vision-Encoder-Proposal
module load GCCcore/13.2.0 Python/3.11.5 FFmpeg/6.0

source ./venv/bin/activate
set -euo pipefail

mkdir -p logs .tmp
export TMPDIR=/scratch/user/keshav-kapur/Vision-Encoder-Proposal/.tmp
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"

echo "=== cache repack host=$(hostname) ==="
python -m src.cache --repack
echo "Script Ended"
