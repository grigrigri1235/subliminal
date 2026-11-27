#!/bin/bash
#SBATCH --job-name=bound_atk
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=all
#SBATCH --gres=gpu:1

source activate hf_research

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"

# Create outputs and figures directories if they don't exist
mkdir -p outputs
mkdir -p figures
mkdir -p logs

echo "Running Boundary Attack (Full)..."
python src/experiments/08_boundary_attack.py

echo "Generating visualizations..."
python src/plotting/visualize_boundary_attack.py

echo "Job complete!"
