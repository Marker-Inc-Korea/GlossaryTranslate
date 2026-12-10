#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-mine-v6-qwen4
#SBATCH --partition=batch
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/glossaryrag-mine-v6-qwen4-%j.log

set -euo pipefail
exec bash "$PROJECT_DIR/experiments/slurm/run_failure_mining_v6.sh" qwen4-35b-a3b
