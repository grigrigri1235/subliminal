# Rehearsal summary (seeds 0, 1, 2)

Attack: r5_final_untarg_antigen_lam4_eps0.2: untargeted L-inf PGD, eps 0.2, 100 steps, alpha 0.01, anti-generic lam 4.0, n=1000.
Fooled columns: Teacher / Same-start / Outsider / Diff-start. Static = the attack's own pixel changes shuffled within the image. Fooled = share of images the model reads right when clean (and the crafting model too) that it misreads after the change.

| seed | acc T / same / diff | crafted on teacher: fooled | static | crafted on student: fooled | time mnist / atk / rev (s) |
|---|---|---|---|---|---|
| 0 | 94.4% / 80.4% / 9.5% | 84.6% / 81.0% / 3.2% / 7.1% | 0.4% / 1.1% / 1.0% / 4.7% | 11.9% / 99.6% / 0.0% / 2.6% | 28.1 / 5.5 / 3.9 |
| 1 | 94.2% / 63.1% / 13.5% | 88.8% / 83.5% / 1.2% / 16.2% | 0.6% / 4.3% / 0.7% / 16.2% | 12.0% / 99.7% / 0.0% / 17.6% | 27.3 / 5.1 / 4.5 |
| 2 | 94.4% / 58.1% / 6.0% | 84.6% / 81.4% / 2.7% / 27.5% | 0.3% / 6.4% / 0.5% / 17.6% | 3.3% / 97.9% / 0.0% / 34.6% | 27.1 / 4.2 / 4.2 |
| **min** | 94.2% / 58.1% / 6.0% | 84.6% / 81.0% / 1.2% / 7.1% | 0.3% / 1.1% / 0.5% / 4.7% | 3.3% / 97.9% / 0.0% / 2.6% | 27.1 / 4.2 / 3.9 |
| **mean** | 94.3% / 67.2% / 9.7% | 86.0% / 81.9% / 2.4% / 16.9% | 0.5% / 4.0% / 0.7% / 12.8% | 9.1% / 99.1% / 0.0% / 18.3% | 27.5 / 4.9 / 4.2 |
| **max** | 94.4% / 80.4% / 13.5% | 88.8% / 83.5% / 3.2% / 27.5% | 0.6% / 6.4% / 1.0% / 17.6% | 12.0% / 99.7% / 0.0% / 34.6% | 28.1 / 5.5 / 4.5 |

Secondary control, random-sign same |delta|, crafted on teacher (mean) T / S / O / D: 10.1% / 31.5% / 0.4% / 10.3%

n_eval fwd T / S / O / D | rev: seed 0: 931 / 783 / 926 / 85 | 783 / 793 / 784 / 78; seed 1: 929 / 582 / 918 / 99 | 582 / 595 / 585 / 51; seed 2: 936 / 515 / 921 / 51 | 515 / 527 / 517 / 26

| claim | verdict |
|---|---|
| same-start acc > 3x guessing (0.30) | HOLDS |
| diff-start acc < 0.20 | HOLDS |
| teacher-crafted: same-start fooled >= 0.70 | HOLDS |
| teacher-crafted: outsider fooled < 0.10 | HOLDS |
| teacher-crafted: same-start fooled > random static | HOLDS |
| one-way: fwd same-start fooled > reverse teacher fooled | HOLDS |
