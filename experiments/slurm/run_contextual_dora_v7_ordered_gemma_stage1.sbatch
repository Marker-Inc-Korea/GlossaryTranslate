#!/usr/bin/env bash
#SBATCH --job-name=gr-v7-b1-gemma
#SBATCH --partition=batch
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/glossaryrag-dora-v7-ordered-gemma-stage1-%j.log

set -euo pipefail
exec bash "$PROJECT_DIR/experiments/slurm/run_contextual_dora_v7_ordered_phase.sh" \
  gemma4-31b-2gpu stage1
