#!/bin/bash
#SBATCH --job-name=attention-rank-kv
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --output=attention-rank-kv-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source .venv/bin/activate
python -u scripts/run_attention_rank_curve.py "$@"
