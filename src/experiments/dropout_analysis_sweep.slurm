#!/bin/bash
#SBATCH --job-name=dropout_analysis_15e
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00

# Initialize conda for non-interactive shells
eval "$(conda shell.bash hook)"
conda activate hf_research
export HF_TOKEN="hf_XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"

echo "🚀 Starting Dropout Analysis Sweep (15 Epochs)..."
python src/experiments/dropout_analysis_sweep.py
echo "🚀 Stitching JSON Results..."
python src/experiments/stitch_dropout_results.py
echo "✅ Finished Dropout Analysis Sweep."
