#!/usr/bin/env bash
#SBATCH --job-name=glossaryrag-dora-v7-gemma-fast
#SBATCH --partition=batch
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/glossaryrag-dora-v7-gemma-fast-%j.log

set -euo pipefail

export FASTEST_COVERAGE_PREFIX=1
export STAGE2_EXAMPLES=2000
export VALIDATION_EXAMPLES=256
exec bash "$PROJECT_DIR/experiments/slurm/run_contextual_dora_v7_exact.sh" gemma4-31b
