# SPEEDRUN_ATLAS

Subliminal learning on MNIST: a student distilled only on a teacher's auxiliary (hidden) logits inherits the teacher's behavior and latent structure. Covers mechanism sweeps (L1/L2/dropout/GSNR/centering), steering transfer, adversarial/boundary attacks, architecture baselines (ConvNeXt, ViT).

See `FINAL_REPORT.md` for results, `docs/reports/` for per-experiment write-ups, `paper/` for the (unfinished) paper draft.

## Layout
```
src/experiments/   experiments + .slurm jobs (topic_a.py = baseline)
src/plotting/      plotting scripts
src/utils/         UniLogger (standard JSON output), ROOT
outputs/           result JSONs (schema: outputs/uni_code.md)
figures/           all figures used in reports and paper
docs/reports/      experiment reports
docs/planning/     current plans
paper/             LaTeX draft + notes/
papers/README.md   reference papers (links)
logs/              Slurm logs (gitignored)
```

## Run
```bash
python src/experiments/topic_a.py                 # baseline, local
sbatch src/experiments/l1_analysis_sweep.slurm    # cluster, from repo root
```

## Results status
| Experiment | Script | Saved output |
|---|---|---|
| Baseline | `topic_a.py` | `outputs/topic_a_results.csv` |
| ViT substitute | `ViT_sub.py` | `outputs/ViT_sub.json` |
| Same-init attacks | `same_init_attacks_pretrained.py` | `outputs/same_init_attacks_pretrained_{results,matrices}.json` |
| Centering, GSNR, boundary attack, ConvNeXt, dropout, L1, L2, latent steering, attacks, steering (raz/amit), Frankenstein, Big-V | rest of `src/experiments/` | missing — re-run needed |
