# Subliminal Learning: lecture demos

Subliminal learning: a student trained on static learns digits, and inherits the teacher's blind spots.
Based on [Cloud et al., 2025, arXiv 2507.14805](https://arxiv.org/abs/2507.14805).

## Quickstart

```bash
conda env create -f environment.yml && conda activate sublim_lecture   # conda only, no pip
python scripts/download_mnist.py      # once, needs network
python demo_mnist.py                  # demo 1, ~31 s wall on L40S
python demo_attack.py                 # demo 2, ~8 s wall
python demo_attack.py --reverse       # the one-way mystery, ~8 s wall
```

Wall-clock incl. Python/torch startup, measured on the L40S (in-script times per seed: `fallback/summary.md`). Demo 1 + demo 2 back to back: 39 s.
Env uses CUDA 12.6 builds because the cluster driver (535) cannot run CUDA 13 builds.

## What the demos do

**`demo_mnist.py`** (slide 6)
- A teacher MLP (784-256-256-13) learns MNIST on its first 10 outputs. The last 3 outputs are never trained.
- Two students see only uniform noise in [-1, 1] and copy only the teacher's 3 hidden outputs.
- Same-start student starts from the teacher's initial weights; different-start student from fresh weights. Both are then tested on real digits.
- Also trains 3 independent "outsider" digit models (teacher recipe, own seeds) used by demo 2.

**`demo_attack.py`** (slides 11, 12, 12b; `--reverse` → backup B7)
- Loads `out/models.pt` from demo 1. Crafts a small change (untargeted L-inf PGD, eps 0.2 in [-1, 1] pixel units, 100 steps) on the teacher only, with a penalty that keeps two public outsider models right. No student is used.
- Tests the changed images on the teacher, the same-start student, and a held-out outsider (never used while crafting). Metric = share fooled, among images that model and the crafting model read right before the change.
- Control: the same pixel changes shuffled to random places in the image. `--reverse` crafts on the same-start student instead.
- Figures: `attack_grid.png` (clean / shuffled / crafted × 3 auto-picked digits) and `attack_bars.png`.

| Flag | Script | Meaning |
|---|---|---|
| `--seed N` | both | seed (default 0) |
| `--no-show` | both | save PNG only, no window |
| `--fallback` | both | no compute: print and show the pre-recorded run in `fallback/` |
| `--epochs-teacher`, `--epochs-distill` | mnist | default 5 and 25 |
| `--curve` | mnist | print student accuracy after every distill epoch (no measurable slowdown) |
| `--n` | attack | test images attacked (1000) |
| `--reverse` | attack | craft on the same-start student, test the teacher |

Outputs: `out/mnist.{json,png}`, `out/models.pt`, `out/attack.json`, `out/attack_grid.png`, `out/attack_bars.png` (and `attack_reverse*`).

## Rehearsal results (seeds 0, 1, 2; L40S)

Source: `fallback/summary.md`. Attack: eps 0.2, 100 steps, anti-generic penalty, 1000 images.

| | Teacher | Same-start student | Outsider | Different-start student |
|---|---|---|---|---|
| Test accuracy (mean, min–max) | 94.3% (94.2–94.4) | 67.2% (58.1–80.4) | 94.3% (94.1–94.6) | 9.7% (6.0–13.5) |
| Crafted on teacher: fooled (mean) | 86.0% | 81.9% | 2.4% | 16.9% |
| Same changes shuffled: fooled (mean) | 0.5% | 4.0% | 0.7% | 12.8% |
| Crafted on same-start student: fooled (mean) | 9.1% | 99.1% | 0.0% | 18.3% |

All 6 claims in `fallback/summary.md` hold on all 3 seeds (same-start > 30%, diff-start < 20%, same-start fooled ≥ 70%, outsider fooled < 10%, crafted > shuffled, one-way).

Different-start student is near chance, so its numbers rest on few images: 51–99 (forward), 26–78 (reverse) per seed.

Accuracy vs training length (0–50 distill epochs, 3 seeds): `fallback/curve_accuracy_vs_epoch.{png,json}`, made by `scripts/curve_accuracy_vs_epoch.py` (~2 min).

## Talk-day checklist

1. Book a GPU: `salloc --gres=gpu:l40s:1 --time=03:00:00` (add partition/account).
2. `cd` to this repo, `conda activate sublim_lecture`, terminal font at max.
3. Dry run once: `python demo_mnist.py --no-show && python demo_attack.py --no-show`.
4. Anything breaks: `python demo_mnist.py --fallback` / `python demo_attack.py --fallback`.
5. No display on the node: the scripts still print the PNG path; open it.

## Files

```
demo_common.py      shared code: model, data, train, distill, attack, plots (self-contained)
demo_mnist.py       live demo 1
demo_attack.py      live demo 2 (+ --reverse)
environment.yml     conda env (conda-forge, no pip)
scripts/            download_mnist.py (only network code), summarize_rehearsal.py,
                    curve_accuracy_vs_epoch.py
fallback/           rehearsal runs x3 seeds + summary.{json,md} (tracked)
figures/            slide figures: layers_swap_stitching.png, convnext_baseline_results.png
data/  out/         MNIST and live-run outputs (gitignored)
```

## Full research

Everything else (report, ViT / ConvNeXt / stitching experiments, raw results) lives in the research repo:
[github.com/grigrigri1235/SPEEDRUN_ATLAS](https://github.com/grigrigri1235/SPEEDRUN_ATLAS).
