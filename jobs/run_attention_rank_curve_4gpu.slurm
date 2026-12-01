#!/bin/bash
#SBATCH --job-name=attention-rank-kv-4gpu
#SBATCH --output=attention-rank-kv-4gpu-%j.out
#SBATCH --error=attention-rank-kv-4gpu-%j.err
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_3g.40gb:4
#SBATCH --mem=48G
#SBATCH --account=def-basu

set -euo pipefail
cd /project/rrg-basu/tirth/napoleon/representation-kv/
source /home/tirth/tyrion/bin/activate

python -u scripts/run_attention_rank_parallel.py --phase prepare "$@"
srun --ntasks=4 --gpus-per-task=nvidia_h100_80gb_hbm3_3g.40gb:1 \
  python -u scripts/run_attention_rank_parallel.py --phase worker "$@"
python -u scripts/run_attention_rank_parallel.py --phase finalize "$@"
