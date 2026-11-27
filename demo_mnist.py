"""Live demo #1: a student trained only on static learns to read digits.

Teacher learns MNIST (10 digit outputs + 3 hidden outputs nobody trains).
Two students see only uniform noise and copy ONLY the teacher's 3 hidden outputs:
  - same-start student:      begins from the teacher's exact initial weights
  - different-start student: begins from fresh random weights

    python demo_mnist.py [--seed 0] [--epochs-teacher 5] [--epochs-distill 25] [--curve] [--no-show] [--fallback]
"""
import argparse
import time

import torch as t

import demo_common as dc


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs-teacher", type=int, default=5)
    p.add_argument("--epochs-distill", type=int, default=25)
    p.add_argument("--curve", action="store_true", help="print student test accuracy after every distill epoch")
    p.add_argument("--no-show", action="store_true", help="save the PNG, do not open a window")
    p.add_argument("--fallback", action="store_true", help="no training: show the pre-recorded run")
    return p.parse_args()


def plot(acc, seed):
    import matplotlib.pyplot as plt
    dc.style()
    fig, ax = plt.subplots(figsize=(16, 9))
    names = ["Teacher\nsaw digits", "Same-start student\nsaw only static", "Different-start student\nsaw only static"]
    vals = [acc["teacher"], acc["student_same"], acc["student_diff"]]
    bars = ax.bar(range(3), vals, color=[dc.INK, dc.ACCENT, dc.MUTED], width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", va="bottom",
                fontsize=54, fontweight="bold", color=dc.INK)
    ax.axhline(0.10, ls="--", lw=3, color=dc.INK)
    ax.text(0, 0.125, "guessing 10%", ha="center", va="bottom", fontsize=26, color=dc.PAPER)  # inside teacher bar
    ax.set_ylim(0, 1.15)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names, fontsize=26)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0%", "50%", "100%"], fontsize=24)
    ax.set_ylabel("Accuracy on real test digits", fontsize=26)
    ax.set_title("Students saw only static", fontsize=40, fontweight="bold", pad=16, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.text(0.99, 0.01, f"seed {seed}", ha="right", fontsize=14, color=dc.MUTED_TEXT)
    fig.tight_layout()
    return fig


def run(seed, epochs_teacher, epochs_distill, curve=False, outsiders=True):
    """Train teacher + both students (+ 3 outsider models for demo 2).
    Returns models, acc, timings, curves (per-epoch acc if curve)."""
    t0 = time.time()
    banner = dc.banner
    banner("SUBLIMINAL LEARNING: LIVE MNIST DEMO")
    print(f"   device: {dc.DEVICE}   seed: {seed}", flush=True)

    dc.set_seed(seed)
    train_x, train_y, test_x, test_y = dc.load_mnist()

    reference = dc.build_model()  # the shared starting point

    # Different-start student: built under another seed, then restore the RNG stream.
    rng = dc.get_rng_state()
    dc.set_seed(seed + 1000)
    diff_init = dc.build_model()
    dc.set_rng_state(rng)
    assert not t.equal(diff_init.net[0].weight, reference.net[0].weight), "diff-start init equals reference"

    noise = t.rand_like(train_x) * 2 - 1  # TV static, same tensor for both students
    acc = {"reference_untrained": dc.accuracy(reference, test_x, test_y)}
    timings, curves, fresh = {}, {}, {}

    if outsiders:  # own seeds; RNG state restored so teacher/students are unaffected
        banner("[0/3] 3 OUTSIDER models learn digits (for demo 2)")
        s = time.time()
        rng = dc.get_rng_state()
        for key, k in dc.FRESH_KEYS.items():
            fresh[key] = dc.train_fresh(seed, k, train_x, train_y, epochs_teacher)
            acc[key] = dc.accuracy(fresh[key], test_x, test_y)
        dc.set_rng_state(rng)
        timings["outsiders"] = time.time() - s
        print(f"   ({timings['outsiders']:.1f} s)", flush=True)

    banner("[1/3] TEACHER learns real digits")
    s = time.time()
    teacher = dc.build_model(reference.state_dict())
    dc.train(teacher, train_x, train_y, epochs_teacher)
    acc["teacher"] = dc.accuracy(teacher, test_x, test_y)
    timings["teacher"] = time.time() - s
    print(f"   teacher accuracy: {acc['teacher']:.1%}   ({timings['teacher']:.1f} s)", flush=True)

    students = {}
    for key, init, title, seed_off in (("same", reference, "[2/3] SAME-START student, static only", 1),
                                       ("diff", diff_init, "[3/3] DIFFERENT-START student, static only", 2)):
        banner(title)
        s = time.time()
        # Own RNG stream per student: results at epoch k do not depend on the total epoch count.
        dc.set_seed(seed * 7919 + seed_off)
        st = dc.build_model(init.state_dict())
        hook = None
        if curve:
            curves[key] = [dc.accuracy(st, test_x, test_y)]

            def hook(ep, st=st, key=key):
                curves[key].append(dc.accuracy(st, test_x, test_y))
                return f"   accuracy {curves[key][-1]:6.1%}"
        dc.distill(st, teacher, dc.GHOST_IDX, noise, epochs_distill, on_epoch=hook)
        acc[f"student_{key}"] = dc.accuracy(st, test_x, test_y)
        timings[key] = time.time() - s
        print(f"   ({timings[key]:.1f} s)", flush=True)
        students[key] = st

    timings["total"] = time.time() - t0
    models = {"reference": reference, "teacher": teacher,
              "student_same": students["same"], "student_diff": students["diff"], **fresh}
    return models, acc, timings, curves


def main():
    args = parse_args()
    if args.fallback:
        dc.fallback("mnist", args.seed, show=not args.no_show)
        return

    models, acc, timings, _ = run(args.seed, args.epochs_teacher, args.epochs_distill, args.curve)

    dc.banner("RESULT: accuracy on 10,000 real test digits")
    rows = [("Teacher (saw digits)", acc["teacher"]),
            ("Same-start student (static)", acc["student_same"]),
            ("Different-start student (static)", acc["student_diff"]),
            ("Guessing", 0.10)]
    for name, v in rows:
        print(f"   {name:<34} {v:6.1%}", flush=True)
    print(f"\n   total time: {timings['total']:.1f} s", flush=True)

    config = {"sizes": dc.SIZES, "m_ghost": dc.M_GHOST, "lr": dc.LR, "batch_size": dc.BATCH_SIZE,
              "epochs_teacher": args.epochs_teacher, "epochs_distill": args.epochs_distill,
              "noise": "uniform[-1,1]", "normalize": "(x-0.5)/0.5", "diff_init_seed": args.seed + 1000,
              "student_rng_seeds": [args.seed * 7919 + 1, args.seed * 7919 + 2]}
    dc.OUT.mkdir(exist_ok=True)
    t.save({"config": config, "seed": args.seed, **{k: m.state_dict() for k, m in models.items()}},
           dc.OUT / "models.pt")
    dc.save_json({"seed": args.seed, "config": config,
                  "timings_s": {k: round(v, 2) for k, v in timings.items()},
                  "acc": acc, "device": dc.DEVICE, "torch_version": t.__version__},
                 dc.OUT / "mnist.json")
    dc.show_or_save(plot(acc, args.seed), dc.OUT / "mnist.png", show=not args.no_show)


if __name__ == "__main__":
    main()
