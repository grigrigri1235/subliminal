#!/bin/bash
#SBATCH --job-name=centering_mech
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

# Initialize conda for non-interactive shells
eval "$(conda shell.bash hook)"
conda activate hf_research

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
python src/experiments/06_centering_mechanics.py
