#!/bin/bash
# Qualitative test sheets and retrieval neighbor ids. CPU only.
# One PNG per test image does not fit the project inode cap.
#
#   sbatch scripts/qualitative.slurm
#   sbatch scripts/qualitative.slurm clip

##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=qualitative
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

ENCODER=${1:-}
echo "=== qualitative encoder=${ENCODER:-all} host=$(hostname) ==="
if [[ -n "$ENCODER" ]]; then
  python -m src.qualitative --encoder "$ENCODER"
else
  python -m src.qualitative
fi
echo "Script Ended"
