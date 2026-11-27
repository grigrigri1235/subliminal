#!/bin/bash
#SBATCH --job-name=vit_sub
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

# Initialize conda for non-interactive shells
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hf_research

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"

echo "🚀 Starting ViT Subliminal Learning Experiment..."
python src/experiments/ViT_sub.py

echo "📊 Generating Plots..."
python src/plotting/ViT_sub_plot.py

echo "✅ Finished ViT Subliminal Learning Experiment."
