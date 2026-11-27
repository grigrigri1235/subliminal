# Subliminal Learning lecture repo — agent notes
Purpose: 2 live demos for a 30-min talk (`demo_mnist.py`, `demo_attack.py`). Minimal repo.

## Layout
- `demo_common.py` — all shared demo code. Demos import only this.
- `scripts/` — `download_mnist.py`, `summarize_rehearsal.py`, `curve_accuracy_vs_epoch.py`.
- `environment.yml` — conda env (conda-forge, no pip).
- `fallback/` — committed rehearsal runs + `summary.{json,md}`. `figures/` — slide figures only.
- `data/`, `out/` — gitignored. Research record lives in SPEEDRUN_ATLAS, not here.

## Rules
- Paths via `ROOT = Path(__file__).resolve().parent` (scripts/: `.parent.parent`). Never hardcode `/home/...`.
- `download=True` only in `scripts/download_mnist.py`. Demos must run offline.
- Demos stay self-contained.
- Env changes go through `environment.yml` (conda only, no pip).
- Slide numbers come only from `fallback/summary.*`.
