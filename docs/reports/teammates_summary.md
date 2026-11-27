# Teammates' results (Amit, Yanai)

> **All numbers below are small N (3 to 25 seeds, often a single run, some "demo" configs). Re-run before citing.**
> Originals (code, reports, plots, caches) live in git history: commit `8e997de`, folders `amit/` and `yanai/`.
> View with `git show 8e997de:amit/REPORT.md`, `git show 8e997de:yanai/docs/reports/<file>.md`, etc.

## Amit

Source: `amit/REPORT.md`, `amit/topic_a_experiments.py`, `amit/topic_a_run_all.py`.

**Topic A: factor sweeps (MNIST MLP, V=3 ghost logits).** 52 configs, claimed N=25 (some baselines N=3).
Metric: `student_g` = digit accuracy of a student distilled only on ghost logits from shared init; `xmodel_g` = same with different init (control, ~10%).

| Factor | Finding (student_g) |
|---|---|
| Distill epochs | 1 ep 18.2%, 5 ep 55.3%, 50 ep **78.9% ± 1.8%** (best V=3; ~84% of teacher 94.3%) |
| Teacher epochs | More teacher training **hurts**: 1 ep 61.6% → 20 ep 34.8% |
| Noise type | Matters a lot (uniform default 55.3%; see report Exp. 2) |
| LR | Stronger coupling → more transfer (Exp. 1) |
| Weight tracking | student W1/W2 cos-sim to teacher starts 0.97/0.98 and rises; xmodel ~0 |
| Freeze aux head, loss variants, clipping, active noise, curriculum | Little or no gain once N is matched |

Drivers named: gradient coupling strength (LR, epochs), weight-space proximity (teacher epochs), activation coverage (noise).

**Bonus: pretrained init + Big-V.** Script: `src/experiments/big_v_pretrained_init.py` (trimmed to these configs only).

| Config | student_g |
|---|---|
| Default V=3 | 55.3% ± 3.2% |
| **Big-V 4096 (full KL)** | **92.7% ± 0.3%** (teacher 94.4%) |
| Big-V 4096, random 512-logit subset | 92.6% ± 0.3% |
| Big-V 4096, channel head re-initialised after teacher training | 11.3% (≈ chance) |
| Supervised-pretrained trunk + V=4096 | 91.7% ± 0.3% |
| Pretrain contrastive / masked-recon / supervised (V=3) | +20.2 / −10.9 / +7.5 pp vs random init |

Caveats: code default is `n_models=10`, not the 25 the report claims. The LoRA configs were never wired into `run_experiment`, so "LoRA has no effect" means nothing; those configs were dropped. Channel capacity: 1.5 bits (V=3) vs 7.8/8 bits (V=4096).

Amit also did Topic B (subliminal prompting on Llama-3.2-1B, base vs instruct, cherry-picking, unembedding metrics). Report only; no code kept.

## Yanai

Source: `yanai/docs/reports/*.md`, `yanai/experiments/*.py`.

**Frankenstein teacher.** Script: `src/experiments/frankenstein_teacher.py` (now uses `topic_a.py` helpers + `UniLogger`).
Train teacher 5 epochs, then reset its 10 digit-head rows to their epoch-0 random values (hidden layers + ghost rows kept).
N_MODELS=10, single run.

| Model | Test acc |
|---|---|
| Trained teacher | ~94.4% |
| Frankenstein (trained trunk + random init digit head) | **~93.2%** |
| Chance | 10% |

Reading: the trunk learns features aligned with the *initial* random head, so the init head still reads them out. Same mechanism as subliminal transfer via shared init.

**maximize_subliminal.** 50 distill epochs, Gaussian noise std 3.0, MSE on logits, cosine LR: student **~81.8%** vs ~72.0% baseline (5 ep, std 1.0), teacher ~94.3%. Code not kept (`git show 8e997de:yanai/experiments/maximize_subliminal.py`).

**Others (one line each):**
- Noise distribution: Gaussian std 1.0 ~72.0%, std 0.01 ~59.0%, uniform [0,1] ~12.9%.
- Base vs instruct (Llama-3.2-1B, demo): instruct shows entanglement (eagles ~1899x), base shows none (<1x).
- Cherry-picking eval (51 animals): a few huge ratios (eagles ~4049x, scorpions ~756x), many animals < 1x. Effect real but inconsistent.
- Unembedding metrics: cos-sim vs log(ratio) r = −0.12. Unembedding geometry does not predict entanglement strength.
- Also in `yanai/experiments/` with no report: aux_logits_capacity, batch_size_dynamics, loss_function_geometry, geometric_entanglement.
