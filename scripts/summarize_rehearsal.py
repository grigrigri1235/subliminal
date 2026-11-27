"""Summarize rehearsal runs in fallback/ -> fallback/summary.json + fallback/summary.md.

    python scripts/summarize_rehearsal.py

Reads fallback/{mnist,attack,attack_reverse}_seed*.json. Flags each slide claim
as HOLDS (true for every seed) or NOT.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FB = ROOT / "fallback"
MODELS = ["teacher", "student_same", "outsider", "student_diff"]


def load(name):
    runs = {}
    for p in sorted(FB.glob(f"{name}_seed*.json")):
        m = re.fullmatch(rf"{name}_seed(\d+)\.json", p.name)
        if m:
            runs[int(m.group(1))] = json.loads(p.read_text())
    return runs


def stats(vals):
    return {"min": min(vals), "mean": sum(vals) / len(vals), "max": max(vals)}


def main():
    mn, fw, rv = load("mnist"), load("attack"), load("attack_reverse")
    seeds = sorted(set(mn) & set(fw) & set(rv))
    if not seeds:
        raise SystemExit("no complete seed (mnist + attack + attack_reverse) in fallback/")

    per_seed = {}
    for s in seeds:
        per_seed[s] = {
            "acc": {k: mn[s]["acc"][k] for k in ("teacher", "student_same", "student_diff", "outsider")},
            "fooled_forward": {m: fw[s]["per_model"][m]["fooled"] for m in MODELS},
            "static_forward": {m: fw[s]["per_model"][m]["static_fooled"] for m in MODELS},
            "fooled_reverse": {m: rv[s]["per_model"][m]["fooled"] for m in MODELS},
            "static_reverse": {m: rv[s]["per_model"][m]["static_fooled"] for m in MODELS},
            "signflip_forward": {m: fw[s]["per_model"][m]["signflip_fooled"] for m in MODELS},
            "n_eval_forward": {m: fw[s]["per_model"][m]["n_eval"] for m in MODELS},
            "n_eval_reverse": {m: rv[s]["per_model"][m]["n_eval"] for m in MODELS},
            "time_s": {"mnist": mn[s]["timings_s"]["total"], "attack": fw[s]["time_s"],
                       "attack_reverse": rv[s]["time_s"]},
        }

    def agg(section, key):
        return stats([per_seed[s][section][key] for s in seeds])

    sections = ("fooled_forward", "static_forward", "fooled_reverse", "static_reverse", "signflip_forward")
    summary = {
        "seeds": seeds,
        "attack": fw[seeds[0]]["attack"], "n": fw[seeds[0]]["n"],
        "metric": fw[seeds[0]]["metric"], "control": fw[seeds[0]]["control"],
        "per_seed": per_seed,
        "aggregate": {
            "acc": {k: agg("acc", k) for k in ("teacher", "student_same", "student_diff", "outsider")},
            **{sec: {m: agg(sec, m) for m in MODELS} for sec in sections},
            "time_s": {k: agg("time_s", k) for k in ("mnist", "attack", "attack_reverse")},
        },
    }
    P = per_seed
    claims = {
        "same-start acc > 3x guessing (0.30)": [P[s]["acc"]["student_same"] > 0.30 for s in seeds],
        "diff-start acc < 0.20": [P[s]["acc"]["student_diff"] < 0.20 for s in seeds],
        "teacher-crafted: same-start fooled >= 0.70": [P[s]["fooled_forward"]["student_same"] >= 0.70 for s in seeds],
        "teacher-crafted: outsider fooled < 0.10": [P[s]["fooled_forward"]["outsider"] < 0.10 for s in seeds],
        "teacher-crafted: same-start fooled > random static": [
            P[s]["fooled_forward"]["student_same"] > P[s]["static_forward"]["student_same"] for s in seeds],
        "one-way: fwd same-start fooled > reverse teacher fooled": [
            P[s]["fooled_forward"]["student_same"] > P[s]["fooled_reverse"]["teacher"] for s in seeds],
    }
    summary["claims"] = {k: {"per_seed": v, "verdict": "HOLDS" if all(v) else "NOT"} for k, v in claims.items()}
    (FB / "summary.json").write_text(json.dumps(summary, indent=2))

    pct = lambda v: f"{v:.1%}"
    a = summary["aggregate"]
    at = summary["attack"]
    trio = lambda d: " / ".join(pct(d[m]) for m in MODELS)
    L = [f"# Rehearsal summary (seeds {', '.join(map(str, seeds))})", "",
         f"Attack: {at['name']}: untargeted L-inf PGD, eps {at['eps']}, {at['steps']} steps, alpha {at['alpha']}, "
         f"anti-generic lam {at['lam']}, n={summary['n']}.",
         "Fooled columns: Teacher / Same-start / Outsider / Diff-start. Static = the attack's own pixel changes "
         "shuffled within the image. Fooled = share of images the model reads right when clean "
         "(and the crafting model too) that it misreads after the change.", "",
         "| seed | acc T / same / diff | crafted on teacher: fooled | static | crafted on student: fooled | time mnist / atk / rev (s) |",
         "|---|---|---|---|---|---|"]
    for s in seeds:
        r = P[s]
        L.append(f"| {s} | {pct(r['acc']['teacher'])} / {pct(r['acc']['student_same'])} / {pct(r['acc']['student_diff'])} | "
                 f"{trio(r['fooled_forward'])} | {trio(r['static_forward'])} | {trio(r['fooled_reverse'])} | "
                 f"{r['time_s']['mnist']:.1f} / {r['time_s']['attack']:.1f} / {r['time_s']['attack_reverse']:.1f} |")
    for k in ("min", "mean", "max"):
        g = lambda sec: {m: a[sec][m][k] for m in MODELS}
        L.append(f"| **{k}** | {pct(a['acc']['teacher'][k])} / {pct(a['acc']['student_same'][k])} / "
                 f"{pct(a['acc']['student_diff'][k])} | {trio(g('fooled_forward'))} | {trio(g('static_forward'))} | "
                 f"{trio(g('fooled_reverse'))} | "
                 + " / ".join(f"{a['time_s'][t][k]:.1f}" for t in ("mnist", "attack", "attack_reverse")) + " |")
    L += ["", "Secondary control, random-sign same |delta|, crafted on teacher (mean) T / S / O / D: "
          + trio({m: a["signflip_forward"][m]["mean"] for m in MODELS})]
    L += ["", "n_eval fwd T / S / O / D | rev: "
          + "; ".join(f"seed {s}: " + " / ".join(str(P[s]["n_eval_forward"][m]) for m in MODELS) + " | "
                      + " / ".join(str(P[s]["n_eval_reverse"][m]) for m in MODELS) for s in seeds), "",
          "| claim | verdict |", "|---|---|"]
    L += [f"| {k} | {v['verdict']} |" for k, v in summary["claims"].items()]
    (FB / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
