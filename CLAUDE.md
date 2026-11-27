# SPEEDRUN_ATLAS — agent notes

Workspace for subliminal-learning experiments (MNIST teacher → student via auxiliary logits).

## Layout
- `src/experiments/` — experiment scripts + their `.slurm` jobs. `topic_a.py` = baseline.
- `src/plotting/` — plotting / visualization scripts.
- `src/utils/logger.py` — `UniLogger` + `ROOT`. All experiments write JSON through it.
- `outputs/` — result JSONs. Schema: `outputs/uni_code.md` (read before writing any output).
- `figures/` — every image used by reports/paper. Plots go here.
- `docs/reports/` — experiment reports. `docs/planning/` — current plans only.
- `paper/` — LaTeX draft (incomplete). `paper/notes/` — paper-completion plans.
- `logs/` — Slurm logs (gitignored).

## Rules
- Paths: always relative to `ROOT` (`Path(__file__).resolve().parents[2]`). Never hardcode `/home/...`.
- Imports: `sys.path.insert(0, str(ROOT / "src"))`, then `from utils.logger import UniLogger`.
- Submit Slurm jobs from repo root: `sbatch src/experiments/<name>.slurm`.
- No scratch/archive folders. Delete dead code; git history keeps it.
