#!/bin/bash
#SBATCH --job-name=steering_exps
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

# Initialize conda for non-interactive shells
eval "$(conda shell.bash hook)"
conda activate hf_research

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"

echo "Starting Amit's steering experiment..."
python src/experiments/amit_steering.py

echo "Starting Raz's steering experiment..."
python src/experiments/raz_steering.py

echo "Generating mathematical bounds plots..."
python src/plotting/plot_mathematical_bounds.py

echo "All steering experiments completed."
