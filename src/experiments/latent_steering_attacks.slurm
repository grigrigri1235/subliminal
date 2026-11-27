#!/bin/bash
#SBATCH --job-name=latent_attacks
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

# Initialize conda for non-interactive shells
eval "$(conda shell.bash hook)"
conda activate hf_research

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"

# 1. Run the experimental sweeps and log raw data
python src/experiments/latent_steering_attacks.py

# 2. Run the plotting module to generate high-fidelity figures
python src/plotting/visualize_attacks.py
