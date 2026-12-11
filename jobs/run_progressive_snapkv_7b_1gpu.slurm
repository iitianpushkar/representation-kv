#!/bin/bash
#SBATCH --job-name=progressive-snapkv-7b
#SBATCH --output=progressive-snapkv-7b-%j.out
#SBATCH --error=progressive-snapkv-7b-%j.err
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

python -u scripts/run_progressive_snapkv_cluster.py --phase prepare "$@"
python -u scripts/run_progressive_snapkv_cluster.py --phase worker "$@"
python -u scripts/run_progressive_snapkv_cluster.py --phase finalize "$@"
