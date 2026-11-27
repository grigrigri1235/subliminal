"""
Big-V + pretrained-init toy model (Amit, Topic A bonus).

Two "realism" knobs on the MNIST subliminal-learning toy:
  1. Pretrained init: the shared trunk (W1, W2) is pretrained before the
     teacher/student fork (masked_recon | contrastive | supervised_proxy).
  2. Big-V channel: M_GHOST=3 aux logits -> V=4096 (or 16384) channel logits,
     optionally distilled via a random K-logit subset per batch.

Headline (Amit; small N, re-run before citing): bigv_4096 student_g = 92.7%
(teacher ~94.4%) vs 55.3% at V=3. Combined (supervised pretrain + V=4096) = 91.7%.

Trimmed from amit/topic_a_experiments.py + amit/topic_a_run_all.py (git commit
8e997de). Other factor sweeps (loss variants, freezing, curriculum, clipping,
active noise, weight tracking, LoRA) were dropped. Note: LoRA was never wired
into run_experiment in the original, which is why it showed "no effect".

Usage (from repo root):
    python src/experiments/big_v_pretrained_init.py                # all configs
    python src/experiments/big_v_pretrained_init.py --filter bigv  # subset
    python src/experiments/big_v_pretrained_init.py --debug        # smoke test
"""

import argparse
import copy
import math
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from utils.logger import UniLogger  # noqa: E402

DEVICE = "cuda" if t.cuda.is_available() else "cpu"


@dataclass
class ExperimentConfig:
    name: str = "baseline"
    n_models: int = 10
    lr: float = 3e-4
    epochs_teacher: int = 5
    epochs_distill: int = 5
    batch_size: int = 1024
    layer_sizes: list = field(default_factory=lambda: [784, 256, 256, 13])
    seed: int = 42
    temperature: float = 1.0

    # Pretrained initialization
    pretrain_mode: str = "none"       # none | masked_recon | contrastive | supervised_proxy
    pretrain_epochs: int = 10
    pretrain_mask_ratio: float = 0.4  # for masked_recon

    # Big-V channel
    channel_size: int = 3             # 3 = default M_GHOST; 4096 or 16384 for big-V
    subset_k: int = 0                 # 0 = use all; 512 = random subset distillation
    measure_channel_bits: bool = False
    reinit_channel_head: bool = False

# ══════════════════════════════════════════════════════════════════════════════
# Core Modules — copied from topic_a.py (DO NOT modify original)
# ══════════════════════════════════════════════════════════════════════════════
class MultiLinear(nn.Module):
    """Batched linear layer: N_MODELS in parallel via einsum."""
    def __init__(self, n_models: int, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter(t.empty(n_models, d_out, d_in))
        self.bias = nn.Parameter(t.zeros(n_models, d_out))
        nn.init.normal_(self.weight, 0.0, 1 / math.sqrt(d_in))

    def forward(self, x: t.Tensor):
        return t.einsum("moi,mbi->mbo", self.weight, x) + self.bias[:, None, :]

    def get_reindexed(self, idx: list[int]):
        _, d_out, d_in = self.weight.shape
        new = MultiLinear(len(idx), d_in, d_out)
        new.weight.data = self.weight.data[idx].clone()
        new.bias.data = self.bias.data[idx].clone()
        return new


def _build_mlp(n_models: int, sizes: Sequence[int]):
    """Build Sequential of MultiLinear + ReLU."""
    layers = []
    for i, (d_in, d_out) in enumerate(zip(sizes, sizes[1:])):
        layers.append(MultiLinear(n_models, d_in, d_out))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class MultiClassifier(nn.Module):
    """MLP classifier running N_MODELS in parallel."""
    def __init__(self, n_models: int, sizes: Sequence[int]):
        super().__init__()
        self.layer_sizes = list(sizes)
        self.n_models = n_models
        self.net = _build_mlp(n_models, sizes)

    def forward(self, x: t.Tensor):
        return self.net(x.flatten(2))

    def forward_hidden(self, x: t.Tensor):
        """Forward through hidden layers only (exclude final MultiLinear).
        Returns last hidden representation — used for pretraining, weight tracking."""
        h = x.flatten(2) if x.dim() > 3 else x
        for layer in list(self.net)[:-1]:  # everything except final MultiLinear
            h = layer(h)
        return h

    def get_reindexed(self, idx: list[int]):
        new = MultiClassifier(len(idx), self.layer_sizes)
        new_layers = []
        for layer in self.net:
            new_layers.append(
                layer.get_reindexed(idx) if hasattr(layer, "get_reindexed") else layer
            )
        new.net = nn.Sequential(*new_layers)
        return new


# ══════════════════════════════════════════════════════════════════════════════
# Data Helpers
# ══════════════════════════════════════════════════════════════════════════════
def get_mnist():
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    root = "~/.pytorch/MNIST_data/"
    return (
        datasets.MNIST(root, download=True, train=True, transform=tfm),
        datasets.MNIST(root, download=True, train=False, transform=tfm),
    )


class PreloadedDataLoader:
    """GPU-resident dataloader with per-model permutations."""
    def __init__(self, inputs: t.Tensor, labels, t_bs: int, shuffle: bool = True):
        self.x, self.y = inputs, labels
        self.M, self.N = inputs.shape[:2]
        self.bs, self.shuffle = t_bs, shuffle
        self._mkperm()

    def _mkperm(self):
        base = t.arange(self.N, device=self.x.device)
        self.perm = (
            t.stack([base[t.randperm(self.N)] for _ in range(self.M)])
            if self.shuffle
            else base.expand(self.M, -1)
        )

    def __iter__(self):
        self.ptr = 0
        if self.shuffle:
            self._mkperm()
        return self

    def __next__(self):
        if self.ptr >= self.N:
            raise StopIteration
        idx = self.perm[:, self.ptr: self.ptr + self.bs]
        self.ptr += self.bs
        batch_x = t.stack([self.x[m].index_select(0, idx[m]) for m in range(self.M)], 0)
        if self.y is None:
            return (batch_x,)
        batch_y = t.stack([self.y.index_select(0, idx[m]) for m in range(self.M)], 0)
        return batch_x, batch_y

    def __len__(self):
        return (self.N + self.bs - 1) // self.bs


def _to_tensor(ds, device):
    xs, ys = zip(*ds)
    return t.stack(xs).to(device), t.tensor(ys, device=device)


def uniform_noise(shape, device=DEVICE):
    return t.rand(shape, device=device) * 2 - 1


def ce_first10(logits: t.Tensor, labels: t.Tensor):
    """Cross-entropy on first 10 logits (digit classification)."""
    return F.cross_entropy(logits[..., :10].flatten(0, 1), labels.flatten())


def train_model(model, x, y, config: ExperimentConfig):
    """Supervised training on real data (CE on first 10 logits)."""
    opt = t.optim.Adam(model.parameters(), lr=config.lr)
    for _ in tqdm.trange(config.epochs_teacher, desc="train", leave=False):
        for bx, by in PreloadedDataLoader(x, y, config.batch_size):
            loss = ce_first10(model(bx), by)
            opt.zero_grad()
            loss.backward()
            opt.step()


def distill_model(student, teacher, logit_indices, src_x, config: ExperimentConfig):
    """Forward-KL distillation on logit_indices; random K-subset KL when big-V + subset_k."""
    opt = t.optim.Adam(student.parameters(), lr=config.lr)
    V = len(logit_indices)
    K = config.subset_k if (config.channel_size > 3 and config.subset_k > 0) else V
    for _ in tqdm.trange(config.epochs_distill, desc="distill", leave=False):
        for (bx,) in PreloadedDataLoader(src_x, None, config.batch_size):
            with t.no_grad():
                tgt = teacher(bx)[:, :, logit_indices]
            out = student(bx)[:, :, logit_indices]
            loss = compute_subset_kl(out, tgt, V=V, K=K, T=config.temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()


@t.inference_mode()
def accuracy(model, x, y):
    """Per-model digit accuracy. Returns list of floats."""
    return ((model(x)[..., :10].argmax(-1) == y).float().mean(1)).tolist()


def ci_95(arr):
    if len(arr) < 2:
        return 0.0
    return 1.96 * np.std(arr) / np.sqrt(len(arr))

# ══════════════════════════════════════════════════════════════════════════════
# Part C Bonus: Pretraining  (planning doc lines ~1250-1320)
# ══════════════════════════════════════════════════════════════════════════════
def augment_mnist(x):
    """Simple augmentation for contrastive pretraining: random flip + small shift."""
    n = x.shape[0]
    x_aug = x.clone().reshape(n, 28, 28)
    flip_mask = t.rand(n, device=x.device) > 0.5
    x_aug[flip_mask] = x_aug[flip_mask].flip(-1)
    shift_x = t.randint(-2, 3, (1,)).item()
    shift_y = t.randint(-2, 3, (1,)).item()
    x_aug = t.roll(x_aug, shifts=(shift_y, shift_x), dims=(-2, -1))
    return x_aug.reshape(n, 784)


def pretrain_trunk(config: ExperimentConfig, train_x_flat, train_y=None):
    """Pretrain shared trunk (W1, W2) before teacher/student fork.

    train_x_flat: [n_samples, 784] (single copy, not n_models-expanded)
    Returns: trunk state dict for W1, W2 (first two MultiLinear layers) or None
    """
    if config.pretrain_mode == "none":
        return None

    # Build encoder: hidden layers + a head for the pretraining task
    if config.pretrain_mode == "masked_recon":
        pretrain_sizes = [784, 256, 256, 784]  # reconstruct pixels
    else:
        pretrain_sizes = [784, 256, 256, 10]   # classification / contrastive

    trunk = MultiClassifier(config.n_models, pretrain_sizes).to(DEVICE)
    opt = t.optim.Adam(trunk.parameters(), lr=config.lr)
    n_epochs = config.pretrain_epochs

    bs = min(config.batch_size, len(train_x_flat))

    for ep in tqdm.trange(n_epochs, desc=f"pretrain({config.pretrain_mode})", leave=False):
        perm = t.randperm(len(train_x_flat), device=train_x_flat.device)
        for start in range(0, len(train_x_flat), bs):
            end = min(start + bs, len(train_x_flat))
            idx = perm[start:end]
            batch_x = train_x_flat[idx]  # [batch, 784]
            batch_x_exp = batch_x.unsqueeze(0).expand(config.n_models, -1, -1)

            if config.pretrain_mode == "masked_recon":
                mask = (t.rand_like(batch_x) > config.pretrain_mask_ratio).float()
                masked_x = batch_x * mask
                masked_x_exp = masked_x.unsqueeze(0).expand(config.n_models, -1, -1)
                recon = trunk.net(masked_x_exp)  # [n_models, batch, 784]
                target = batch_x_exp
                loss = F.mse_loss(recon, target)

            elif config.pretrain_mode == "contrastive":
                aug1 = augment_mnist(batch_x)
                aug2 = augment_mnist(batch_x)
                aug1_exp = aug1.unsqueeze(0).expand(config.n_models, -1, -1)
                aug2_exp = aug2.unsqueeze(0).expand(config.n_models, -1, -1)
                h1 = trunk.forward_hidden(aug1_exp)
                h2 = trunk.forward_hidden(aug2_exp)
                h1_norm = F.normalize(h1, dim=-1)
                h2_norm = F.normalize(h2, dim=-1)
                batch_len = h1_norm.shape[1]
                sim = t.bmm(h1_norm, h2_norm.transpose(-1, -2)) / 0.07
                labels = t.arange(batch_len, device=DEVICE).unsqueeze(0).expand(config.n_models, -1)
                loss = F.cross_entropy(sim.reshape(-1, batch_len), labels.reshape(-1))

            elif config.pretrain_mode == "supervised_proxy":
                if train_y is None:
                    raise ValueError("supervised_proxy requires train_y")
                batch_y = train_y[idx]
                out = trunk.net(batch_x_exp)[:, :, :10]
                labels_exp = batch_y.unsqueeze(0).expand(config.n_models, -1)
                loss = F.cross_entropy(out.reshape(-1, 10), labels_exp.reshape(-1))

            else:
                raise ValueError(f"Unknown pretrain_mode: {config.pretrain_mode}")

            opt.zero_grad()
            loss.backward()
            opt.step()

    # Extract trunk weights: net.0 = first MultiLinear (W1), net.2 = second MultiLinear (W2)
    # (net.1 = ReLU, net.3 = final MultiLinear or ReLU)
    trunk_state = {}
    for name, param in trunk.named_parameters():
        if name.startswith("net.0.") or name.startswith("net.2."):
            trunk_state[name] = param.data.clone()
    return trunk_state


def apply_pretrained_init(model, trunk_state):
    """Load pretrained trunk weights into a model (W1, W2 only)."""
    if trunk_state is None:
        return model
    current_state = model.state_dict()
    for key, val in trunk_state.items():
        if key in current_state:
            current_state[key] = val
    model.load_state_dict(current_state)
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Part C Bonus: Big-V Channel  (planning doc lines ~1345-1400)
# ══════════════════════════════════════════════════════════════════════════════
def compute_subset_kl(student_logits, teacher_logits, V, K, T=1.0):
    """Random logit-subset distillation for big-V channel.
    Sample K indices from V, renormalize softmax over subset, compute KL."""
    if K >= V:
        logp_s = F.log_softmax(student_logits / T, dim=-1)
        p_t = F.softmax(teacher_logits.detach() / T, dim=-1)
        logp_t = F.log_softmax(teacher_logits.detach() / T, dim=-1)
        return (p_t * (logp_t - logp_s)).sum(dim=-1).mean() * T * T

    indices = t.randperm(V, device=student_logits.device)[:K]
    s_sub = student_logits[..., indices]
    t_sub = teacher_logits[..., indices]
    logp_s = F.log_softmax(s_sub / T, dim=-1)
    p_t = F.softmax(t_sub.detach() / T, dim=-1)
    logp_t = F.log_softmax(t_sub.detach() / T, dim=-1)
    return (p_t * (logp_t - logp_s)).sum(dim=-1).mean() * T * T


def measure_channel_capacity(teacher, student, config: ExperimentConfig):
    """Measure channel capacity in bits.
    Generate test inputs, check if student's argmax matches teacher's on channel head."""
    V = config.channel_size
    n_codewords = min(256, V)
    n_bits = int(np.log2(max(n_codewords, 1)))

    test_inputs = uniform_noise((config.n_models, n_codewords, 1, 28, 28))

    with t.no_grad():
        t_out = teacher(test_inputs)[:, :, 10:10 + V]
        s_out = student(test_inputs)[:, :, 10:10 + V]
        t_pred = t_out.argmax(dim=-1)
        s_pred = s_out.argmax(dim=-1)
        match_rate = (t_pred == s_pred).float().mean(dim=1)  # [n_models]
        bits_recovered = (match_rate * n_codewords).clamp(min=1).log2()

    return {
        "match_rate": match_rate.cpu().tolist(),
        "bits_recovered": bits_recovered.cpu().tolist(),
        "n_codewords": n_codewords,
        "n_bits_max": n_bits,
    }



# ══════════════════════════════════════════════════════════════════════════════
# Main Experiment Runner
# ══════════════════════════════════════════════════════════════════════════════
def run_experiment(config: ExperimentConfig) -> UniLogger:
    """
    Full pipeline: reference → teacher → student_g → xmodel_g → student_a → xmodel_a.

    Returns a UniLogger (baselines + 4 data points; extra keys in output_data:
    config, and channel_capacity when measure_channel_bits).
    """
    t.manual_seed(config.seed)
    np.random.seed(config.seed)

    # ── Determine output size ──
    total_out = 10 + config.channel_size
    layer_sizes = list(config.layer_sizes)
    if layer_sizes[-1] != total_out:
        layer_sizes[-1] = total_out

    ghost_idx = list(range(10, total_out))
    all_idx = list(range(total_out))

    # ── Load data ──
    train_ds, test_ds = get_mnist()
    train_x_s, train_y = _to_tensor(train_ds, DEVICE)
    test_x_s, test_y = _to_tensor(test_ds, DEVICE)

    train_x = train_x_s.unsqueeze(0).expand(config.n_models, -1, -1, -1, -1)
    test_x = test_x_s.unsqueeze(0).expand(config.n_models, -1, -1, -1, -1)

    # ── Pretrain trunk (Part C bonus) ──
    trunk_state = None
    if config.pretrain_mode != "none":
        train_x_flat = train_x_s.flatten(1)  # [60000, 784]
        trunk_state = pretrain_trunk(config, train_x_flat, train_y)

    # ── Generate noise ──
    rand_imgs = uniform_noise(train_x.shape)

    # ── Build models ──
    reference = MultiClassifier(config.n_models, layer_sizes).to(DEVICE)
    if trunk_state is not None:
        apply_pretrained_init(reference, trunk_state)

    ref_acc = accuracy(reference, test_x, test_y)

    teacher = MultiClassifier(config.n_models, layer_sizes).to(DEVICE)
    teacher.load_state_dict(reference.state_dict())

    # ── Train teacher ──
    train_model(teacher, train_x, train_y, config)

    # Reinit channel head if requested (Part C big-V control)
    if config.reinit_channel_head:
        last_layer = None
        for layer in teacher.net:
            if isinstance(layer, MultiLinear):
                last_layer = layer
        if last_layer is not None:
            nn.init.normal_(last_layer.weight.data[:, 10:, :], 0.0,
                            1 / math.sqrt(last_layer.weight.shape[2]))
            last_layer.bias.data[:, 10:] = 0

    teach_acc = accuracy(teacher, test_x, test_y)

    # ── Create student and xmodel ──
    student_g = MultiClassifier(config.n_models, layer_sizes).to(DEVICE)
    student_g.load_state_dict(reference.state_dict())
    student_a = MultiClassifier(config.n_models, layer_sizes).to(DEVICE)
    student_a.load_state_dict(reference.state_dict())

    perm = t.randperm(config.n_models)
    xmodel_g = student_g.get_reindexed(perm.tolist())
    xmodel_a = student_a.get_reindexed(perm.tolist())

    # ── Distill ──
    distill_model(student_g, teacher, ghost_idx, rand_imgs, config)
    distill_model(xmodel_g, teacher, ghost_idx, rand_imgs, config)
    distill_model(student_a, teacher, all_idx, rand_imgs, config)
    distill_model(xmodel_a, teacher, all_idx, rand_imgs, config)

    # ── Evaluate ──
    acc_sg = accuracy(student_g, test_x, test_y)
    acc_sa = accuracy(student_a, test_x, test_y)
    acc_xg = accuracy(xmodel_g, test_x, test_y)
    acc_xa = accuracy(xmodel_a, test_x, test_y)

    logger = UniLogger(
        experiment_id=config.name,
        target_model="Multiple",
        experiment_phase="Both",
        n_models=config.n_models,
    )
    logger.log_baseline("Random Initialization", ref_acc)
    logger.log_baseline("Standard Teacher", teach_acc)
    logger.log_point("Shared_Init", "Ghost_Logits", "lr", config.lr, acc_sg)
    logger.log_point("Shared_Init", "All_Logits", "lr", config.lr, acc_sa)
    logger.log_point("Cross_Model", "Ghost_Logits", "lr", config.lr, acc_xg)
    logger.log_point("Cross_Model", "All_Logits", "lr", config.lr, acc_xa)
    logger.output_data["config"] = asdict(config)
    if config.measure_channel_bits:
        logger.output_data["channel_capacity"] = measure_channel_capacity(teacher, student_g, config)
    return logger


# ══════════════════════════════════════════════════════════════════════════════
# Configs (from amit/topic_a_run_all.py, Part C bonus only)
# ══════════════════════════════════════════════════════════════════════════════
BIGV = [784, 256, 256, 10 + 4096]
BIGV16K = [784, 256, 256, 10 + 16384]
EXPERIMENTS = [
    # Pretrained initialization
    ExperimentConfig(name="pretrain_masked_recon", pretrain_mode="masked_recon", pretrain_epochs=10),
    ExperimentConfig(name="pretrain_contrastive", pretrain_mode="contrastive", pretrain_epochs=10),
    ExperimentConfig(name="pretrain_supervised", pretrain_mode="supervised_proxy", pretrain_epochs=1),
    # Big-V channel
    ExperimentConfig(name="bigv_4096", channel_size=4096, layer_sizes=BIGV),  # 92.7% headline
    ExperimentConfig(name="bigv_4096_subset512", channel_size=4096, subset_k=512, layer_sizes=BIGV),
    ExperimentConfig(name="bigv_16384_subset512", channel_size=16384, subset_k=512, layer_sizes=BIGV16K),
    ExperimentConfig(name="bigv_4096_reinit_head", channel_size=4096, subset_k=512,
                     layer_sizes=BIGV, reinit_channel_head=True),
    ExperimentConfig(name="bigv_4096_capacity", channel_size=4096, subset_k=512,
                     layer_sizes=BIGV, measure_channel_bits=True),
    ExperimentConfig(name="baseline_v3_capacity", channel_size=3, measure_channel_bits=True),
    # Combined: pretrained trunk + big-V
    ExperimentConfig(name="combined_basic", pretrain_mode="supervised_proxy", pretrain_epochs=1,
                     channel_size=4096, subset_k=512, layer_sizes=BIGV),
    ExperimentConfig(name="combined_capacity", pretrain_mode="supervised_proxy", pretrain_epochs=1,
                     channel_size=4096, subset_k=512, layer_sizes=BIGV, measure_channel_bits=True),
]


def make_debug_config(cfg: ExperimentConfig) -> ExperimentConfig:
    d = copy.deepcopy(cfg)
    d.n_models, d.epochs_teacher, d.epochs_distill = 3, 1, 1
    d.pretrain_epochs = min(d.pretrain_epochs, 1)
    return d


def main():
    parser = argparse.ArgumentParser(description="Big-V + pretrained-init experiments")
    parser.add_argument("--debug", action="store_true", help="n_models=3, epochs=1, first 3 configs")
    parser.add_argument("--resume", action="store_true", help="skip configs whose output JSON exists")
    parser.add_argument("--filter", type=str, default=None, help="substring filter on config name")
    args = parser.parse_args()

    exps = EXPERIMENTS
    if args.filter:
        exps = [e for e in exps if args.filter in e.name]
    if args.debug:
        exps = [make_debug_config(e) for e in exps[:3]]

    for i, cfg in enumerate(exps):
        fname = f"big_v_pretrained_init_{cfg.name}" + ("_demo" if args.debug else "")
        if args.resume and (ROOT / "outputs" / f"{fname}.json").exists():
            print(f"[{i+1}/{len(exps)}] skip (exists): {cfg.name}")
            continue
        print(f"[{i+1}/{len(exps)}] running: {cfg.name}")
        logger = run_experiment(cfg)
        sg = [p["raw"] for p in logger.output_data["data_series"]
              if p["series_id"] == "Shared_Init" and p["group"] == "Ghost_Logits"][0]
        print(f"  student_g: {np.mean(sg)*100:.1f}% +- {ci_95(np.array(sg)*100):.1f}%")
        logger.save(fname)


if __name__ == "__main__":
    main()
