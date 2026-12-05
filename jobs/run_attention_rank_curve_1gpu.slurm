#!/bin/bash
#SBATCH --job-name=attention-rank-kv-1gpu
#SBATCH --output=attention-rank-kv-1gpu-%j.out
#SBATCH --error=attention-rank-kv-1gpu-%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --mem=48G
#SBATCH --account=def-basu

set -euo pipefail
cd /project/rrg-basu/tirth/napoleon/representation-kv/
source /home/tirth/tyrion/bin/activate

python -u scripts/run_attention_rank_shared.py "$@"
