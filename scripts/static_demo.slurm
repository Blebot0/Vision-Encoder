#!/bin/bash
# Static test-set page. CPU only.
#
#   sbatch scripts/static_demo.slurm
#   sbatch scripts/static_demo.slurm --html-only
#   scripts/serve_demo.sh

##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=static_demo
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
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

echo "=== static demo host=$(hostname) ==="
python -m src.make_static_demo "$@"
echo "Script Ended"
