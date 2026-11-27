"""Live demo #2: a tiny change crafted on the teacher also fools its student, not an outsider.

Loads the models saved by demo_mnist.py (out/models.pt): teacher, same-start student,
different-start student and 3 independently trained "outsider" digit models.
The attack (untargeted L-inf PGD, eps 0.2) is crafted on the teacher ONLY, with a penalty that
keeps two public outsider models right (anti-generic). It never sees any student. A third,
held-out outsider (never used while crafting) is the fair comparison.
Control: the attack's own pixel changes shuffled to random places in the same image ("random static").

    python demo_attack.py [--seed 0] [--n 1000] [--reverse] [--no-show] [--fallback]

--reverse crafts the attack on the same-start student instead and tests the teacher.
"""
import argparse
import sys
import time

import torch as t

import demo_common as dc

MODELS = ["teacher", "student_same", "outsider", "student_diff"]
BARS = ["teacher", "student_same", "outsider"]
SAYS = [("teacher", "Teacher"), ("student_same", "Its student"), ("outsider", "Outsider")]
COLORS = {"teacher": dc.INK, "student_same": dc.ACCENT, "outsider": dc.MUTED}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=1000, help="number of test images to attack")
    p.add_argument("--reverse", action="store_true", help="craft on the same-start student, test the teacher")
    p.add_argument("--no-show", action="store_true", help="save the PNGs, do not open windows")
    p.add_argument("--fallback", action="store_true", help="no computation: show the pre-recorded run")
    return p.parse_args()


def load_models():
    path = dc.OUT / "models.pt"
    if not path.exists():
        print(f"\nERROR: {path} not found.\n       Run demo_mnist.py first, or use --fallback.")
        sys.exit(1)
    ck = t.load(path, map_location=dc.DEVICE, weights_only=True)
    need = MODELS + ["public1", "public2"]
    if any(k not in ck for k in need):
        print(f"\nERROR: {path} is from an older demo_mnist.py (no outsider models).\n"
              f"       Re-run demo_mnist.py, or use --fallback.")
        sys.exit(1)
    models = {k: dc.build_model(ck[k], sizes=ck["config"]["sizes"]).eval().requires_grad_(False) for k in need}
    return models, ck


def pick_examples(models, preds, y, source, g, k=3):
    """Auto-pick (fixed seed, no hand-picking): all models right on the clean image, the crafted image
    fools teacher AND same-start student, the outsider stays right. Prefer distinct true digits.
    --reverse: only require that the source (student) is fooled and the outsider stays right, so the
    teacher row shows its typical behaviour instead of the rare transfers."""
    ok = (preds["clean"]["teacher"] == y) & (preds["clean"]["student_same"] == y) & (preds["clean"]["outsider"] == y)
    ok &= (preds["adv"][source] != y) & (preds["adv"]["outsider"] == y)
    if source == "teacher":
        ok &= preds["adv"]["student_same"] != y
    idx = ok.nonzero().flatten().cpu()
    idx = idx[t.randperm(len(idx), generator=g)].tolist()
    pick, seen = [], set()
    for i in idx:
        if int(y[i]) not in seen:
            pick.append(i)
            seen.add(int(y[i]))
        if len(pick) == k:
            break
    return sorted(pick)


def plot_grid(x, x_static, x_adv, y, preds, pick, source):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    dc.style()
    fig = plt.figure(figsize=(16, 9))
    crafted = "Crafted on\nthe teacher" if source == "teacher" else "Crafted on\nthe student"
    rows = [("Clean", x, "clean"), ("Same changes,\nshuffled", x_static, "static"), (crafted, x_adv, "adv")]
    nc = len(pick)
    gs = GridSpec(3, 2 * nc, figure=fig, width_ratios=[1, 1.55] * nc,
                  left=0.17, right=0.995, top=0.88, bottom=0.03, wspace=0.06, hspace=0.18)
    who = "teacher" if source == "teacher" else "same-start student"
    fig.suptitle(f"A small change crafted on the {who} only", fontsize=38, fontweight="bold",
                 x=0.015, ha="left", y=0.975)
    for r, (label, imgs, key) in enumerate(rows):
        for c, i in enumerate(pick):
            ax = fig.add_subplot(gs[r, 2 * c])
            ax.imshow(imgs[0, i, 0].cpu(), cmap="gray", vmin=-1, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(dc.INK)
                sp.set_linewidth(1.5)
            if c == 0:
                ax.text(-0.12, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=26,
                        fontweight="bold" if key == "adv" else "normal", color=dc.INK)
            tx = fig.add_subplot(gs[r, 2 * c + 1])
            tx.axis("off")
            for j, (m, name) in enumerate(SAYS):
                p = int(preds[key][m][i])
                fooled = p != int(y[i])
                col = dc.ACCENT if fooled else dc.MUTED_TEXT
                yy = 0.80 - j * 0.30
                tx.text(0.05, yy, name, transform=tx.transAxes, ha="left", va="center", fontsize=22, color=col,
                        fontweight="bold" if fooled else "normal")
                tx.text(0.83, yy, str(p), transform=tx.transAxes, ha="right", va="center", fontsize=30,
                        fontweight="bold", color=col)
                tx.text(0.87, yy, "✗" if fooled else "✓", transform=tx.transAxes, ha="left", va="center",
                        fontsize=28, fontweight="bold", color=col, family="DejaVu Sans")
    return fig


def plot_bars(per_model, source, seed):
    import matplotlib.pyplot as plt
    dc.style()
    fig, ax = plt.subplots(figsize=(16, 9))
    w = 0.36
    labels = {"teacher": "Teacher", "student_same": "Its student\n(same start)", "outsider": "Outsider\n(fresh model)"}
    for i, m in enumerate(BARS):
        v, s = per_model[m]["fooled"], per_model[m]["static_fooled"]
        ax.bar(i - w / 2, v, w, color=COLORS[m])
        ax.bar(i + w / 2, s, w, facecolor="none", edgecolor=dc.INK, ls=":", lw=2.5)
        ax.text(i - w / 2, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=48, fontweight="bold")
        ax.text(i + w / 2, s + 0.02, f"{s:.0%}", ha="center", va="bottom", fontsize=24, color=dc.MUTED_TEXT)
    ax.text(len(BARS) - 1, 0.55, "dotted bars:\nthe same pixel changes,\nshuffled to random places",
            ha="center", va="bottom", fontsize=22, color=dc.MUTED_TEXT)
    ax.set_xticks(range(len(BARS)))
    ax.set_xticklabels([labels[m] + ("\n(crafted on)" if m == source else "") for m in BARS], fontsize=26)
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0%", "50%", "100%"], fontsize=24)
    ax.set_ylabel("Images fooled\n(of those it read right before)", fontsize=24)
    who = "teacher" if source == "teacher" else "same-start student"
    ax.set_title(f"Crafted on the {who}: who gets fooled?", fontsize=40, fontweight="bold", loc="left", pad=16)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.text(0.99, 0.01, f"seed {seed}", ha="right", fontsize=14, color=dc.MUTED_TEXT)
    fig.tight_layout()
    return fig


def main():
    args = parse_args()
    name = "attack_reverse" if args.reverse else "attack"
    if args.fallback:
        dc.fallback(name, args.seed, show=not args.no_show,
                    pngs=[f"{name}_grid_seed{args.seed}.png", f"{name}_bars_seed{args.seed}.png"])
        return

    t0 = time.time()
    source = "student_same" if args.reverse else "teacher"
    dc.banner(f"LIVE ATTACK: crafted on the {dc.ATTACK_NAMES[source].upper()}")
    a = dc.ATTACK
    print(f"   device: {dc.DEVICE}   seed: {args.seed}   eps: {a['eps']} (pixels span -1..1)   steps: {a['steps']}",
          flush=True)

    models, ck = load_models()
    _, _, test_x, test_y = dc.load_mnist()
    x, y = test_x[:, : args.n], test_y[: args.n]
    g = t.Generator().manual_seed(args.seed)

    dc.banner(f"Crafting {len(y)} attacks")
    dc.set_seed(args.seed)
    x_adv = dc.pgd_antigeneric(models[source], [models["public1"], models["public2"]], x, y,
                               eps=a["eps"], steps=a["steps"], alpha=a["alpha"], lam=a["lam"], kappa=a["kappa"])
    x_static = dc.shuffled_static_like(x, x_adv, g)
    x_sign = dc.random_static_like(x, x_adv, g)
    preds = {k: {m: dc.predict(models[m], xx) for m in MODELS}
             for k, xx in (("clean", x), ("adv", x_adv), ("static", x_static), ("signflip", x_sign))}

    per_model = {}
    src_ok = preds["clean"][source] == y
    for m in MODELS:
        mask = src_ok & (preds["clean"][m] == y)
        k = int(mask.sum())
        f = lambda v: float(v[mask].float().mean()) if k else float("nan")
        per_model[m] = {"clean_acc": float((preds["clean"][m] == y).float().mean()),
                        "fooled": f(preds["adv"][m] != y), "static_fooled": f(preds["static"][m] != y),
                        "signflip_fooled": f(preds["signflip"][m] != y), "n_eval": k}
    pick = pick_examples(models, preds, y, source, g)
    time_s = time.time() - t0

    d = (x_adv - x).abs()
    out = {"seed": args.seed, "models_seed": ck["seed"], "source": source, "attack": a, "n": len(y),
           "metric": "fooled = prediction != true digit, on images the source AND that model get right when clean",
           "control": "static_fooled: the attack's own delta values shuffled to random positions within the image "
                      "(background among background, stroke among stroke); signflip_fooled (secondary): "
                      "same per-pixel |delta|, random sign",
           "crafting_models": [source, "public1", "public2"], "held_out_outsider": "outsider",
           "per_model": per_model,
           "perturbation": {"linf_max": float(d.max()), "mean_abs": float(d.mean()),
                            "pct_pixels_changed": float((d > 1e-3).float().mean()) * 100},
           "examples": [{"idx": i, "true": int(y[i]),
                         **{k: {m: int(preds[k][m][i]) for m in MODELS} for k in ("clean", "static", "adv")}}
                        for i in pick],
           "time_s": round(time_s, 2), "device": dc.DEVICE}

    dc.banner("RESULT: share of images fooled")
    dc.print_attack_table(out)
    print(f"\n   time: {time_s:.1f} s", flush=True)
    dc.save_json(out, dc.OUT / f"{name}.json")
    figs = [(plot_grid(x, x_static, x_adv, y, preds, pick, source), dc.OUT / f"{name}_grid.png"),
            (plot_bars(per_model, source, args.seed), dc.OUT / f"{name}_bars.png")]
    dc.show_or_save_many(figs, show=not args.no_show)


if __name__ == "__main__":
    main()
