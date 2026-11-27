#!/bin/bash
#SBATCH --job-name=sv_atk
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --mem=32G

echo "========================================"
echo "Job ID:     $SLURM_JOB_ID"
echo "Node:       $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "========================================"

source activate hf_research

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"

echo ""
echo ">>> [Step 1/2] Running save_vram_attacks_pretrained.py..."
python src/experiments/save_vram_attacks_pretrained.py
EXIT_CODE=$?

if [ $EXIT_CODE -ne 0 ]; then
    echo "ERROR: save_vram_attacks_pretrained.py failed with exit code $EXIT_CODE"
    exit $EXIT_CODE
fi

echo ""
echo ">>> [Step 2/2] Running save_vram_plot_attacks.py..."
python src/plotting/save_vram_plot_attacks.py
EXIT_CODE=$?

if [ $EXIT_CODE -ne 0 ]; then
    echo "ERROR: save_vram_plot_attacks.py failed with exit code $EXIT_CODE"
    exit $EXIT_CODE
fi

echo ""
echo "========================================"
echo "Job completed successfully: $(date)"
echo "Results: outputs/save_vram_attacks_pretrained_matrices.json"
echo "Plots:   figures/save_vram_attacks_*.png"
echo "========================================"
