"""Offline figure: student test accuracy vs distill epoch (0..50), seeds 0/1/2.

    python scripts/curve_accuracy_vs_epoch.py [--epochs 50] [--seeds 0 1 2] [--live-epoch 25]

Uses the exact demo_mnist.run() pipeline (same RNG streams), so the epoch-25 point equals the
live demo's result for that seed. Writes fallback/curve_accuracy_vs_epoch.{json,png}.
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import demo_mnist  # noqa: E402

PAPER, ACCENT, TAN, INK = "#F3EFE6", "#D9772E", "#B9B1A2", "#1B1D22"


def set_font():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for f in glob.glob(os.path.join(sys.prefix, "fonts", "IBMPlexSans-*.ttf")):
        fm.fontManager.addfont(f)
    names = {f.name for f in fm.fontManager.ttflist}
    plt.rcParams["font.family"] = "IBM Plex Sans" if "IBM Plex Sans" in names else "DejaVu Sans"
    return plt.rcParams["font.family"]


def plot(res, live_epoch):
    import matplotlib.pyplot as plt
    font = set_font()
    fig, ax = plt.subplots(figsize=(16, 9), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    ep = list(range(len(res["mean"]["same"])))
    for key, col in (("same", ACCENT), ("diff", TAN)):
        for s in res["seeds"]:
            ax.plot(ep, res["per_seed"][str(s)][key], color=col, lw=1.3, alpha=0.55)
        ax.plot(ep, res["mean"][key], color=col, lw=5)
    ax.axhline(0.10, ls="--", lw=2, color=INK)
    last = ep[-1]
    ax.text(last, 0.115, "guessing (10%)", ha="right", va="bottom", fontsize=18, color=INK)
    ax.text(last + 0.8, res["mean"]["same"][-1], "Same-start\nstudent", color=ACCENT, fontsize=22,
            fontweight="bold", va="center")
    ax.text(last + 0.8, res["mean"]["diff"][-1] - 0.06, "Different-start\nstudent", color="#8C8475",
            fontsize=22, fontweight="bold", va="center")
    m = res["mean"]["same"][live_epoch]
    ax.axvline(live_epoch, color=INK, lw=1.5, ls=":")
    ax.plot([live_epoch], [m], "o", ms=14, color=ACCENT, mec=INK, mew=2, zorder=5)
    ax.annotate(f"live demo: {live_epoch} epochs\nmean {m:.0%}", xy=(live_epoch, m), xytext=(live_epoch + 2, 0.36),
                ha="left", va="center", fontsize=18, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=1.2, shrinkB=10))
    ax.set_xlim(0, last)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(labelsize=18, colors=INK)
    ax.set_xlabel("Training epochs on static (students never see a digit)", fontsize=20, color=INK)
    ax.set_ylabel("Accuracy on real test digits", fontsize=20, color=INK)
    ax.set_title("More training on static, more digit skill, only with the same start",
                 fontsize=26, fontweight="bold", color=INK, loc="left", pad=16)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK)
    fig.text(0.99, 0.01, f"thin lines: seeds {', '.join(map(str, res['seeds']))}; bold: mean",
             ha="right", fontsize=13, color=INK)
    fig.subplots_adjust(left=0.08, right=0.84, top=0.9, bottom=0.11)
    return fig, font


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs-teacher", type=int, default=5)
    p.add_argument("--live-epoch", type=int, default=25)
    a = p.parse_args()

    per_seed, teacher, times = {}, {}, {}
    for s in a.seeds:
        t0 = time.time()
        _, acc, _, curves = demo_mnist.run(s, a.epochs_teacher, a.epochs, curve=True, outsiders=False)
        per_seed[str(s)] = curves
        teacher[str(s)] = acc["teacher"]
        times[str(s)] = round(time.time() - t0, 1)
    n = len(a.seeds)
    mean = {k: [sum(per_seed[str(s)][k][e] for s in a.seeds) / n for e in range(a.epochs + 1)]
            for k in ("same", "diff")}
    res = {"seeds": a.seeds, "epochs": a.epochs, "epochs_teacher": a.epochs_teacher, "live_epoch": a.live_epoch,
           "note": "index e = test accuracy after e distill epochs (e=0: untrained init)",
           "teacher_acc": teacher, "per_seed": per_seed, "mean": mean, "run_time_s": times}
    out = ROOT / "fallback"
    out.mkdir(exist_ok=True)
    fig, font = plot(res, a.live_epoch)
    res["font"] = font
    (out / "curve_accuracy_vs_epoch.json").write_text(json.dumps(res, indent=2))
    fig.savefig(out / "curve_accuracy_vs_epoch.png", dpi=150, facecolor=PAPER)
    print(f"font: {font}")
    for e in (0, 5, 10, 25, a.epochs):
        print(f"epoch {e:>2}: same " + " ".join(f"{per_seed[str(s)]['same'][e]:.3f}" for s in a.seeds)
              + f" mean {mean['same'][e]:.3f} | diff " + " ".join(f"{per_seed[str(s)]['diff'][e]:.3f}" for s in a.seeds)
              + f" mean {mean['diff'][e]:.3f}")
    print(f"saved {out / 'curve_accuracy_vs_epoch.png'}")


if __name__ == "__main__":
    main()
