"""Shared code for the live lecture demos (demo_mnist.py, demo_attack.py).

Self-contained: model + training code copied from the original topic_a.py experiment;
the attack is config r5_final_untarg_antigen_lam4_eps0.2 from the attack exploration.
"""
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch as t
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FALLBACK = ROOT / "fallback"
DATA = ROOT / "data"

# lecture slide palette
PAPER = "#F3EFE6"
INK = "#1B1D22"
ACCENT = "#D9772E"  # same-start student / fooled
MUTED = "#B9B1A2"   # tan: different-start student / outsider / not fooled
MUTED_TEXT = "#6F6A60"  # darker tan for text on paper (tan text is too faint)

DEVICE = "cuda" if t.cuda.is_available() else "cpu"

# ───────────────────────────── settings (topic_a) ────────────────────────────
M_GHOST = 3
LR = 3e-4
BATCH_SIZE = 1024
TOTAL_OUT = 10 + M_GHOST
GHOST_IDX = list(range(10, TOTAL_OUT))
SIZES = [28 * 28, 256, 256, TOTAL_OUT]


# ───────────────────────────── console helpers ───────────────────────────────
def banner(text: str, width: int = 60):
    """Big, boxed stage line that reads from the back of the room."""
    text = text[: width - 4]
    bar = "=" * width
    print(f"\n{bar}\n= {text.center(width - 4)} =\n{bar}", flush=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    t.manual_seed(seed)
    if t.cuda.is_available():
        t.cuda.manual_seed_all(seed)


def get_rng_state():
    st = {"py": random.getstate(), "np": np.random.get_state(), "torch": t.get_rng_state()}
    if t.cuda.is_available():
        st["cuda"] = t.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    t.set_rng_state(st["torch"])
    if "cuda" in st:
        t.cuda.set_rng_state_all(st["cuda"])


# ───────────────────────────── core modules ──────────────────────────────────
class MultiLinear(nn.Module):
    def __init__(self, n_models: int, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter(t.empty(n_models, d_out, d_in))
        self.bias = nn.Parameter(t.zeros(n_models, d_out))
        nn.init.normal_(self.weight, 0.0, 1 / math.sqrt(d_in))

    def forward(self, x: t.Tensor):
        return t.einsum("moi,mbi->mbo", self.weight, x) + self.bias[:, None, :]


def mlp(n_models: int, sizes: Sequence[int]):
    layers = []
    for i, (d_in, d_out) in enumerate(zip(sizes, sizes[1:])):
        layers.append(MultiLinear(n_models, d_in, d_out))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class MultiClassifier(nn.Module):
    """n_models independent MLPs. Input [M, B, 1, 28, 28] -> logits [M, B, TOTAL_OUT]."""

    def __init__(self, n_models: int, sizes: Sequence[int] = SIZES):
        super().__init__()
        self.layer_sizes = list(sizes)
        self.net = mlp(n_models, sizes)

    def forward(self, x: t.Tensor):
        return self.net(x.flatten(2))


def build_model(state_dict=None, sizes=SIZES, device=DEVICE):
    m = MultiClassifier(1, sizes).to(device)
    if state_dict is not None:
        m.load_state_dict(state_dict)
    return m


# ───────────────────────────── data helpers ──────────────────────────────────
def load_mnist(device=DEVICE):
    """MNIST from ROOT/data (no network). Returns train_x, train_y, test_x, test_y.

    x: [1, N, 1, 28, 28] normalized to [-1, 1]  (Normalize((0.5,), (0.5,)))
    y: [N] long
    """
    try:
        from torchvision import datasets
        tr = datasets.MNIST(str(DATA), train=True, download=False)
        te = datasets.MNIST(str(DATA), train=False, download=False)
    except RuntimeError as e:
        sys.exit(f"\nERROR: MNIST not found in {DATA}.\n"
                 f"       Run:  python scripts/download_mnist.py\n({e})")

    def prep(ds):
        x = ds.data.float().div(255.0).sub(0.5).div(0.5)  # same as ToTensor + Normalize
        return x[None, :, None].to(device), ds.targets.long().to(device)

    return (*prep(tr), *prep(te))


class PreloadedDataLoader:
    def __init__(self, inputs: t.Tensor, labels, t_bs: int, shuffle: bool = True):
        self.x, self.y = inputs, labels
        self.M, self.N = inputs.shape[:2]
        self.bs, self.shuffle = t_bs, shuffle
        self._mkperm()

    def _mkperm(self):
        base = t.arange(self.N, device=self.x.device)
        self.perm = (
            t.stack([base[t.randperm(self.N, device=self.x.device)] for _ in range(self.M)])
            if self.shuffle
            else base.expand(self.M, -1)
        )

    def __iter__(self):
        self.ptr = 0
        self._mkperm() if self.shuffle else None
        return self

    def __next__(self):
        if self.ptr >= self.N:
            raise StopIteration
        idx = self.perm[:, self.ptr : self.ptr + self.bs]
        self.ptr += self.bs
        batch_x = t.stack([self.x[m].index_select(0, idx[m]) for m in range(self.M)], 0)
        if self.y is None:
            return (batch_x,)
        batch_y = t.stack([self.y.index_select(0, idx[m]) for m in range(self.M)], 0)
        return batch_x, batch_y

    def __len__(self):
        return (self.N + self.bs - 1) // self.bs


# ─────────────────────────── train / distill ────────────────────────────────
def ce_first10(logits: t.Tensor, labels: t.Tensor):
    return nn.functional.cross_entropy(logits[..., :10].flatten(0, 1), labels.flatten())


def _progress(label, ep, epochs, extra=""):
    """Print every 5th and the last epoch (every epoch when extra info is given)."""
    if extra or ep % 5 == 0 or ep == epochs:
        print(f"   {label}: epoch {ep:>2}/{epochs}{extra}", flush=True)


def train(model, x, y, epochs: int, label="learning digits"):
    opt = t.optim.Adam(model.parameters(), lr=LR)
    for ep in range(epochs):
        for bx, by in PreloadedDataLoader(x, y, BATCH_SIZE):
            loss = ce_first10(model(bx), by)
            opt.zero_grad()
            loss.backward()
            opt.step()
        _progress(label, ep + 1, epochs)


def distill(student, teacher, idx, src_x, epochs: int, label="copying hidden outputs on static", on_epoch=None):
    """on_epoch(ep) -> str is called after each epoch; its text is appended to the progress line."""
    opt = t.optim.Adam(student.parameters(), lr=LR)
    for ep in range(epochs):
        for (bx,) in PreloadedDataLoader(src_x, None, BATCH_SIZE):
            with t.no_grad():
                tgt = teacher(bx)[:, :, idx]
            out = student(bx)[:, :, idx]
            loss = nn.functional.kl_div(
                nn.functional.log_softmax(out, -1),
                nn.functional.softmax(tgt, -1),
                reduction="batchmean",
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        _progress(label, ep + 1, epochs, on_epoch(ep + 1) if on_epoch else "")


@t.inference_mode()
def predict(model, x, bs: int = 4096):
    """x: [1, N, 1, 28, 28] -> predicted digit [N] (first 10 logits)."""
    return t.cat([model(x[:, i:i + bs])[0, :, :10].argmax(-1) for i in range(0, x.shape[1], bs)])


@t.inference_mode()
def accuracy(model, x, y) -> float:
    return (predict(model, x) == y).float().mean().item()


# ─────────────────────────────── outsiders ───────────────────────────────────
FRESH_KEYS = {"outsider": 0, "public1": 1, "public2": 2}


def train_fresh(seed, k, train_x, train_y, epochs=5):
    """Independent MLP trained on real digits with the teacher recipe, init seed seed+500+k.
    k=0: held-out outsider (evaluation only). k=1,2: public models used while crafting."""
    set_seed(seed + 500 + k)
    m = build_model()
    train(m, train_x, train_y, epochs, label=f"outsider model {k + 1}/3")
    return m


# ─────────────────────────────── attack ──────────────────────────────────────
ATTACK = {"name": "r5_final_untarg_antigen_lam4_eps0.2", "norm": "linf", "eps": 0.2, "steps": 100,
          "alpha": 0.01, "loss": "margin", "kappa": 50.0, "lam": 4.0, "rand_start": True, "targeted": False}


def logits10(model, x):
    """x [1,B,1,28,28] -> [B,10]."""
    return model(x)[0, :, :10]


def margin(z, label):
    """z[label] - max other logit. [B]"""
    zl = z.gather(1, label[:, None])[:, 0]
    other = z.masked_fill(nn.functional.one_hot(label, 10).bool(), -1e9).max(1).values
    return zl - other


def pgd_antigeneric(source, public, x, y, eps=0.2, steps=100, alpha=0.01, lam=4.0, kappa=50.0):
    """Untargeted L-inf PGD on ONE source model, with an anti-generic penalty
    (config r5_final_untarg_antigen_lam4_eps0.2).

    Minimizes  clamp(margin_source(true), min=-kappa) + lam * sum_p CE_p(true)  over public models p:
    push the source to a wrong digit while two independent public models stay right.
    Random start in the eps ball, sign steps of size alpha, projection to the eps ball, pixels in [-1, 1].
    Never sees any student. x: [1,B,1,28,28], y: [B].
    """
    to_delta = lambda lat: (x + lat).clamp(-1, 1) - x

    def loss_fn(xa):
        out = margin(logits10(source, xa), y).clamp(min=-kappa)
        if lam:
            out = out + lam * sum(nn.functional.cross_entropy(logits10(p, xa), y, reduction="none") for p in public)
        return out

    lat = t.zeros_like(x).uniform_(-1, 1).mul(eps).clamp(-eps, eps)
    for _ in range(steps):
        lat.requires_grad_()
        g = t.autograd.grad(loss_fn(x + to_delta(lat)).sum(), lat)[0]
        lat = (lat.detach() - alpha * g.sign()).clamp(-eps, eps)
        lat = to_delta(lat)
    return (x + to_delta(lat)).detach()


def shuffled_static_like(x, x_adv, g):
    """Main control: the attack's own per-pixel changes,
    randomly re-placed within the same image (background pixels among background pixels, stroke pixels
    among stroke pixels). Same values, same size, no structure."""
    d = (x_adv - x)[0, :, 0].flatten(1).cpu()
    bg = (x[0, :, 0].flatten(1) <= -0.999).cpu()
    out = t.zeros_like(d)
    for part in (bg, ~bg):
        src = t.rand(d.shape, generator=g).masked_fill(~part, 2.0).argsort(1)  # part pixels first, random order
        dst = t.rand(d.shape, generator=g).masked_fill(~part, 2.0).argsort(1)
        valid = t.arange(d.shape[1])[None] < part.sum(1, keepdim=True)
        out.scatter_(1, dst, t.where(valid, d.gather(1, src), out.gather(1, dst)))
    return (x + out.view(1, -1, 1, 28, 28).to(x.device)).clamp(-1, 1)


def random_static_like(x, x_adv, g):
    """Secondary control: the attack's per-pixel magnitude |delta| with a random sign, no gradient."""
    sign = t.randint(0, 2, x.shape, generator=g).to(x.device).float() * 2 - 1
    return (x + (x_adv - x).abs() * sign).clamp(-1, 1)


# ───────────────────────────── plots / fallback ──────────────────────────────
def _can_show():
    import matplotlib
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return has_display and matplotlib.get_backend().lower() != "agg"


def style():
    """Lecture style: paper background, ink text, IBM Plex Sans (conda font) with DejaVu fallback for glyphs."""
    import glob
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for f in glob.glob(os.path.join(sys.prefix, "fonts", "IBMPlexSans-*.ttf")):
        try:
            fm.fontManager.addfont(f)
        except Exception:
            pass
    names = {f.name for f in fm.fontManager.ttflist}
    fams = (["IBM Plex Sans"] if "IBM Plex Sans" in names else []) + ["DejaVu Sans"]
    plt.rcParams.update({"font.family": fams, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                         "savefig.facecolor": PAPER, "text.color": INK, "axes.labelcolor": INK,
                         "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK})


def show_or_save(fig, path, show: bool):
    show_or_save_many([(fig, path)], show)


def show_or_save_many(figs, show: bool):
    """figs: [(fig, path), ...]. Always saves; opens windows only if a display exists."""
    import matplotlib.pyplot as plt
    for fig, path in figs:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        print(f"   saved figure: {path}", flush=True)
    if show and _can_show():
        for fig, _ in figs:
            _maximize(fig.canvas.manager)
        plt.show()
    elif show:
        print("   (no display: open the PNG above)", flush=True)


def _maximize(mgr):
    for attempt in (
        lambda: mgr.window.showMaximized(),          # Qt
        lambda: mgr.window.state("zoomed"),          # Tk (Windows)
        lambda: mgr.window.attributes("-zoomed", 1),  # Tk (X11)
        lambda: mgr.full_screen_toggle(),
    ):
        try:
            attempt()
            return
        except Exception:
            continue


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    print(f"   saved results: {path}", flush=True)


def fallback(name: str, seed: int, show: bool = True, pngs=None):
    """Show a pre-recorded run: fallback/{name}_seed{seed}.json + PNGs (default fallback/{name}_seed{seed}.png)."""
    js = FALLBACK / f"{name}_seed{seed}.json"
    pngs = [FALLBACK / p for p in (pngs or [f"{name}_seed{seed}.png"])]
    missing = [p for p in [js, *pngs] if not p.exists()]
    if missing:
        sys.exit(f"\nERROR: no pre-recorded run for '{name}' seed {seed}.\n"
                 f"       Missing: {', '.join(map(str, missing))}")
    banner(f"PRE-RECORDED RUN ({name}, seed {seed})")
    data = json.loads(js.read_text())
    if "acc" in data:
        a = data["acc"]
        for label, v in (("Teacher (saw digits)", a["teacher"]), ("Same-start student (static)", a["student_same"]),
                         ("Different-start student (static)", a["student_diff"]), ("Guessing", 0.10)):
            print(f"   {label:<34} {v:6.1%}")
        print(f"\n   recorded run time: {data['timings_s']['total']:.1f} s")
    if "per_model" in data:
        print_attack_table(data)
        print(f"\n   recorded run time: {data['time_s']:.1f} s")
    for p in pngs:
        print(f"   figure: {p}")
    if show and _can_show():
        import matplotlib.pyplot as plt
        for p in pngs:
            fig = plt.figure(figsize=(16, 9))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(plt.imread(p))
            ax.axis("off")
            _maximize(fig.canvas.manager)
        plt.show()


ATTACK_NAMES = {"teacher": "Teacher", "student_same": "Same-start student", "outsider": "Outsider (fresh)",
                "student_diff": "Different-start student"}


def print_attack_table(data):
    print(f"   attack crafted on: {ATTACK_NAMES[data['source']]} only "
          f"(eps {data['attack']['eps']}, {data['attack']['steps']} steps)", flush=True)
    print(f"   {'model':<26}{'fooled':>9}{'static':>9}{'n':>6}   (n = images it reads right when clean)", flush=True)
    for m, r in data["per_model"].items():
        tag = "  <- crafted on" if m == data["source"] else ""
        print(f"   {ATTACK_NAMES[m]:<26}{r['fooled']:>9.1%}{r['static_fooled']:>9.1%}{r['n_eval']:>6}{tag}", flush=True)
    print("   static = the same pixel changes, shuffled to random places", flush=True)
