#!/bin/bash
#SBATCH --job-name=visualize_attacks
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00

# Initialize conda for non-interactive shells
eval "$(conda shell.bash hook)"
conda activate hf_research

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"

# 2. Run the plotting module to generate high-fidelity figures
python src/plotting/visualize_attacks.py
