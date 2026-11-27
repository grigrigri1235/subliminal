#!/bin/bash
#SBATCH --job-name=convnext_baseline
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

# Initialize conda for non-interactive shells
eval "$(conda shell.bash hook)"
conda activate hf_research

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"

echo "🚀 Starting ConvNeXt Baseline Experiment..."
python src/experiments/09_convnext_baseline.py

echo "📊 Generating Plots..."
python src/plotting/09_convnext_baseline_plot.py

echo "✅ Finished ConvNeXt Baseline Experiment."
