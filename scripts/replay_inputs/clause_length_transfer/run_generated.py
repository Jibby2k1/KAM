"""Matched CPU prototype for generated clause-pair transfer across lengths."""

from argparse import ArgumentParser
from dataclasses import dataclass, fields
import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STUDY = "kam-generated-clause-length-transfer-v1"
PROTOCOL_SHA256 = "6f01e4bb1c08a7881e487c832c939f5c18fe0add116d740deacb785dcac8c547"
DIM, RANK, WIDTH = 4, 30, 6
SEEDS = tuple(range(731401, 731413))
LATENT_SEED = 731400
ARMS = ("covariance", "self_attention")
TRAIN_LENGTHS, SHIFTED_LENGTHS = (3, 4, 6), (8, 12, 16)
GAP_BINS = ((.10, .35), (.35, .70), (.70, 1.50))
AGES = (128, 512, 2048, 8192)
TRAIN_FAMILIES, HELD_PER_LENGTH, BATCH = 8192, 1024, 32
NOISE_SD, STOCK_SD = .90, .20
BOOTSTRAP_SEED, DRAWS = 901235, 20_000
EARLY_MIN_GAIN, TERMINAL_NI_FLOOR, MIN_POSITIVE_FITS = .05, -.02, 10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_pinned(path, pin):
    data = path.read_bytes()
    require(sha(data) == pin, f"Pinned bytes differ for {path.name}")
    return data


def write_json(path, payload, mode):
    data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "wb") as target:
        target.write(data)
    return sha(data)


def rng(seed, role):
    key = hashlib.sha256(f"{STUDY}:{seed}:{role}".encode()).digest()[:8]
    return torch.Generator(device="cpu").manual_seed(int.from_bytes(key, "big"))


def tensor_digest(*tensors):
    hasher = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous()
        hasher.update(f"{array.dtype}:{tuple(array.shape)}\n".encode())
        hasher.update(array.numpy().tobytes())
    return hasher.hexdigest()


def directions():
    return F.normalize(torch.randn(2, DIM, generator=rng(LATENT_SEED, "latent")), dim=-1)


def teacher(a, b):
    """Square-root-length-scaled population covariance from latent scalars."""
    n = a.shape[-1]
    return ((a - a.mean(dim=-1, keepdim=True)) * (b - b.mean(dim=-1, keepdim=True))).sum(dim=-1) / math.sqrt(n)


def random_permutation(generator, count, n):
    return torch.rand(count, n, generator=generator, dtype=torch.float64).argsort(dim=-1, stable=True)


def balanced_schedule(count, levels, generator):
    cycles = [torch.randperm(levels, generator=generator) for _ in range(math.ceil(count / levels))]
    return torch.cat(cycles)[:count]


def draw_cell(seed, role, n, bin_number, count, latent):
    """Draw unordered candidate pairs, then assign balanced canonical answer sides."""
    generator = rng(seed, f"{role}:source:{n}:{bin_number}")
    lo, hi = GAP_BINS[bin_number]
    chunks = []
    total = 0
    for _ in range(80):
        draws = max(128, 8 * (count - total))
        a = torch.randn(draws, n, generator=generator, dtype=torch.float64)
        b = torch.randn(draws, n, generator=generator, dtype=torch.float64)
        left = random_permutation(generator, draws, n)
        right = random_permutation(generator, draws, n)
        signed = teacher(a, b.gather(1, left)) - teacher(a, b.gather(1, right))
        valid_upper = signed.abs() <= hi if bin_number == len(GAP_BINS) - 1 else signed.abs() < hi
        take = torch.nonzero((left != right).any(dim=1) & (signed.abs() >= lo) & valid_upper).flatten()[:count - total]
        if take.numel():
            chunks.append((a[take], b[take], left[take], right[take], signed[take]))
            total += take.numel()
        if total == count:
            break
    require(total == count, f"Insufficient generated capacity in length {n} and bin {bin_number}")
    a, b, left, right, delta = (torch.cat(tensors) for tensors in zip(*chunks, strict=True))
    side_rng = rng(seed, f"{role}:canonical-side:{n}:{bin_number}")
    first_side = int(torch.randint(2, (), generator=side_rng))
    target = (1 - 2 * ((torch.arange(count) + first_side) % 2)).float()
    switch = (delta.sign() != target)[:, None]
    partners = torch.stack((torch.where(switch, right, left), torch.where(switch, left, right)), dim=1)
    noise = rng(seed, f"{role}:nuisance:{n}:{bin_number}")
    observed = []
    for source, line in zip((a, b), latent, strict=True):
        perpendicular = torch.randn(count, n, DIM, generator=noise)
        perpendicular -= (perpendicular * line).sum(dim=-1, keepdim=True) * line
        observed.append(source.float()[:, :, None] * line + NOISE_SD * perpendicular)
    x, y = observed
    a_shared = x[:, None].expand(-1, 2, -1, -1)
    b_indexed = y[:, None].expand(-1, 2, -1, -1).gather(2, partners[:, :, :, None].expand(-1, -1, -1, DIM))
    candidate_rows = torch.cat((a_shared, b_indexed), dim=-1)
    layout_rng = rng(seed, f"{role}:layout:{n}:{bin_number}")
    # One arbitrary simultaneous clause numbering, and a distinct simultaneous renumbering.
    first = random_permutation(layout_rng, count, n)
    second = random_permutation(layout_rng, count, n)
    identical = (second == first).all(dim=1)
    for _ in range(20):
        if not bool(identical.any()):
            break
        second[identical] = random_permutation(layout_rng, int(identical.sum()), n)
        identical = (second == first).all(dim=1)
    require(not bool(identical.any()), "Independent distinct clause relabeling not generated")
    first_layout = candidate_rows.gather(2, first[:, None, :, None].expand(-1, 2, -1, 2 * DIM))
    remap = first.argsort(dim=1).gather(1, second)
    train_use_second = torch.randint(2, (count,), generator=layout_rng).bool()
    return first_layout, remap, train_use_second, target, delta.abs()


@dataclass(frozen=True)
class Panel:
    values: torch.Tensor
    valid: torch.Tensor
    remap: torch.Tensor
    train_use_second: torch.Tensor
    target: torch.Tensor
    stock: torch.Tensor
    length: torch.Tensor
    gap_bin: torch.Tensor
    oracle_gap: torch.Tensor

    def take(self, indices):
        return Panel(*(getattr(self, field.name)[indices] for field in fields(self)))

    def digest(self):
        return tensor_digest(*(getattr(self, field.name) for field in fields(self)))

    def relabeled_values(self):
        return self.values.gather(2, self.remap[:, None, :, None].expand_as(self.values))


def make_panel(seed, role, lengths, count, latent, *, train):
    width = max(lengths)
    levels = [(n, b) for n in lengths for b in range(len(GAP_BINS))]
    streams = rng(seed, f"{role}:schedule")
    if train:
        schedule = balanced_schedule(count, len(levels), streams)
    else:
        schedule = torch.cat([balanced_schedule(count, len(GAP_BINS), streams) + i * len(GAP_BINS)
                              for i in range(len(lengths))])
    total = len(schedule)
    values = torch.zeros(total, 2, width, 2 * DIM)
    valid = torch.zeros(total, width, dtype=torch.bool)
    remap = torch.arange(width)[None, :].expand(total, -1).clone()
    train_use_second = torch.empty(total, dtype=torch.bool)
    target = torch.empty(total)
    length, bins = torch.empty(total, dtype=torch.int64), torch.empty(total, dtype=torch.int64)
    oracle_gap = torch.empty(total, dtype=torch.float64)
    for level, (n, b) in enumerate(levels):
        rows = torch.nonzero(schedule == level).flatten()
        require(len(rows) > 0, "Balanced panel lost a required length-gap cell")
        data, relabel, second, labels, gap = draw_cell(seed, role, n, b, len(rows), latent)
        values[rows, :, :n], valid[rows, :n], remap[rows, :n] = data, True, relabel
        train_use_second[rows], target[rows], oracle_gap[rows] = second, labels, gap
        length[rows], bins[rows] = n, b
    stock = STOCK_SD * torch.randn(total, generator=rng(seed, f"{role}:independent-stock"))
    return Panel(values, valid, remap, train_use_second, target, stock, length, bins, oracle_gap)


def masked_mean(values, valid):
    return values.masked_fill(~valid[:, :, None], 0).sum(dim=1) / valid.sum(dim=1, keepdim=True)


class Covariance(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.left = nn.Parameter(torch.randn(RANK, DIM, generator=generator) / math.sqrt(DIM))
        self.right = nn.Parameter(torch.randn(RANK, DIM, generator=generator) / math.sqrt(DIM))
        self.out = nn.Parameter(torch.zeros(RANK))

    def forward(self, values, valid):
        x, y = values.split(DIM, dim=-1)
        a, b = F.linear(x, self.left), F.linear(y, self.right)
        centered = (a - masked_mean(a, valid)[:, None]) * (b - masked_mean(b, valid)[:, None])
        covariance = masked_mean(centered, valid)
        return (covariance @ self.out) * valid.sum(dim=1).sqrt()


class SelfAttention(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.input = self.weight(WIDTH, 2 * DIM, generator)
        self.q = self.weight(WIDTH, WIDTH, generator)
        self.k = self.weight(WIDTH, WIDTH, generator)
        self.v = self.weight(WIDTH, WIDTH, generator)
        self.o = self.weight(WIDTH, WIDTH, generator)
        self.ff1 = self.weight(WIDTH, WIDTH, generator)
        self.ff2 = self.weight(WIDTH, WIDTH, generator)
        self.out = nn.Parameter(torch.zeros(WIDTH))

    @staticmethod
    def weight(rows, cols, generator):
        return nn.Parameter(torch.randn(rows, cols, generator=generator) / math.sqrt(cols))

    def forward(self, values, valid):
        hidden = F.linear(values, self.input)
        q, k, v = F.linear(hidden, self.q), F.linear(hidden, self.k), F.linear(hidden, self.v)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(WIDTH)
        weights = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(dim=-1)
        hidden = hidden + F.linear(weights @ v, self.o)
        hidden = hidden + F.linear(F.silu(F.linear(hidden, self.ff1)), self.ff2)
        return (masked_mean(hidden, valid) @ self.out) * valid.sum(dim=1).sqrt()


def new_model(arm, seed):
    classes = {"covariance": Covariance, "self_attention": SelfAttention}
    return classes[arm](rng(seed, f"{arm}:initial-parameters"))


def margins(model, payload, layout):
    cases, _, width, feature_dim = layout.shape
    valid = payload.valid.repeat_interleave(2, dim=0)
    observations = layout.reshape(2 * cases, width, feature_dim).masked_fill(~valid[:, :, None], 0.)
    raw = model(observations, valid)
    paired = raw.reshape(cases, 2)
    branch_margin = paired[:, 0] - paired[:, 1]
    return payload.target * (payload.stock + branch_margin)


def train_update(model, optimizer, batch):
    layout = torch.where(batch.train_use_second[:, None, None, None], batch.relabeled_values(), batch.values)
    loss = F.softplus(-margins(model, batch, layout)).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


@torch.no_grad()
def strict_score(model, panel):
    strict = []
    for start in range(0, len(panel.target), 128):
        batch = panel.take(slice(start, start + 128))
        own = margins(model, batch, batch.values)
        relabeled = margins(model, batch, batch.relabeled_values())
        require(bool(torch.isfinite(own).all() and torch.isfinite(relabeled).all()), "Nonfinite held margin")
        strict.append((own > 0) & (relabeled > 0))
    return torch.cat(strict)


def implementation_sha():
    return sha(Path(__file__).read_bytes())


def checkpoint_name(seed, arm, age):
    return f"{seed}-{arm}-{age:04d}.pt"


def model_shapes(model):
    return {name: list(tensor.shape) for name, tensor in model.named_parameters()}


def fit(checkpoints):
    checkpoints.mkdir(mode=0o700)
    latent = directions()
    train_inputs, models, pins = {}, {}, {}
    for seed in SEEDS:
        panel = make_panel(seed, "train", TRAIN_LENGTHS, TRAIN_FAMILIES, latent, train=True)
        train_inputs[str(seed)] = panel.digest()
        models[str(seed)] = {}
        for arm in ARMS:
            model = new_model(arm, seed)
            require(sum(item.numel() for item in model.parameters()) == 270, "Invalid parameter match")
            models[str(seed)][arm] = tensor_digest(*model.parameters())
            optimizer = torch.optim.AdamW(model.parameters(), lr=.015, weight_decay=.001)
            for before in range(0, TRAIN_FAMILIES, BATCH):
                after = before + BATCH
                train_update(model, optimizer, panel.take(slice(before, after)))
                if after in AGES:
                    name = checkpoint_name(seed, arm, after)
                    checkpoint = checkpoints / name
                    torch.save(model.state_dict(), checkpoint)
                    checkpoint.chmod(0o600)
                    pins[name] = sha(checkpoint.read_bytes())
    payload = {"study": STUDY, "phase": "fit-only", "protocol_sha256": PROTOCOL_SHA256,
               "implementation_sha256": implementation_sha(), "torch_version": str(torch.__version__),
               "threads": torch.get_num_threads(), "latent_sha256": tensor_digest(latent),
               "train_panel_sha256": train_inputs, "initial_parameter_sha256": models,
               "checkpoints_sha256": pins, "ages": list(AGES), "seeds": list(SEEDS)}
    return write_json(checkpoints / "fit-lock.json", payload, 0o600)


def open_fit(checkpoints, pin):
    lock = json.loads(read_pinned(checkpoints / "fit-lock.json", pin))
    expected = {checkpoint_name(seed, arm, age) for seed in SEEDS for arm in ARMS for age in AGES}
    require(lock["study"] == STUDY and lock["phase"] == "fit-only" and lock["protocol_sha256"] == PROTOCOL_SHA256
            and lock["implementation_sha256"] == implementation_sha() and lock["threads"] == torch.get_num_threads()
            and lock["torch_version"] == str(torch.__version__) and lock["ages"] == list(AGES) and lock["seeds"] == list(SEEDS)
            and set(lock["checkpoints_sha256"]) == expected
            and set(lock["train_panel_sha256"]) == set(map(str, SEEDS))
            and set(lock["initial_parameter_sha256"]) == set(map(str, SEEDS)),
            "Fit lock differs from the registered scope")
    latent = directions()
    require(lock["latent_sha256"] == tensor_digest(latent), "Fixed latent directions changed")
    models = {}
    for seed in SEEDS:
        initial = lock["initial_parameter_sha256"][str(seed)]
        for arm in ARMS:
            for age in AGES:
                model = new_model(arm, seed)
                require(initial[arm] == tensor_digest(*model.parameters()), "Initialization occurred on a different stream")
                filename = checkpoint_name(seed, arm, age)
                encoded = read_pinned(checkpoints / filename, lock["checkpoints_sha256"][filename])
                state = torch.load(io.BytesIO(encoded), map_location="cpu", weights_only=True)
                require(all(bool(torch.isfinite(tensor).all()) for tensor in state.values()), "Nonfinite fitted parameter")
                model.load_state_dict(state, strict=True)
                models[(seed, arm, age)] = model
    return latent, models


def safe_panel_counts(panel, arms, lengths):
    output = {}
    for length in lengths:
        by_gap = {}
        for bin_number in range(len(GAP_BINS)):
            rows = (panel.length == length) & (panel.gap_bin == bin_number)
            by_gap[str(bin_number)] = {"families": int(rows.sum()),
                                       "strict_counts": {arm: int(strict[rows].sum()) for arm, strict in arms.items()}}
        output[str(length)] = by_gap
    return output


def evaluate_role(role, lengths, latent, models):
    fits, pins, diffs, gap_labels = {}, {}, [], []
    for seed in SEEDS:
        panel = make_panel(seed, role, lengths, HELD_PER_LENGTH, latent, train=False)
        pins[str(seed)] = panel.digest()
        gap_labels.append(panel.gap_bin.numpy().reshape(len(lengths), HELD_PER_LENGTH))
        fits[str(seed)], fit_diffs = {}, []
        for age in AGES:
            arms = {arm: strict_score(models[(seed, arm, age)], panel) for arm in ARMS}
            fits[str(seed)][str(age)] = safe_panel_counts(panel, arms, lengths)
            fit_diffs.append((arms[ARMS[0]].to(torch.int8) - arms[ARMS[1]].to(torch.int8)).numpy())
        diffs.append(np.stack(fit_diffs, axis=-1).reshape(len(lengths), HELD_PER_LENGTH, len(AGES)))
    pooled = {}
    for age in map(str, AGES):
        pooled[age] = {
            arm: sum(cell["strict_counts"][arm] for fit in fits.values() for by_gap in fit[age].values()
                     for cell in by_gap.values()) for arm in ARMS}
    aggregate = {"family_count_per_fit_and_length": HELD_PER_LENGTH, "lengths": list(lengths),
                 "fit_counts_by_age_length_and_gap": fits, "pooled_counts_by_age": pooled, "held_panel_sha256": pins}
    return aggregate, np.stack(diffs), np.stack(gap_labels)


def paired_intervals(differences, gap_labels, *, draws):
    """Two paired intervals from one common family bootstrap over fixed strata."""
    require(differences.ndim == 4 and differences.shape[:3] == gap_labels.shape
            and differences.shape[-1] == 4 and differences.dtype == np.int8 and draws > 0
            and np.all((differences >= -1) & (differences <= 1))
            and np.all((gap_labels >= 0) & (gap_labels < len(GAP_BINS))), "Invalid paired accuracy buffers")
    # A group's integer contribution needs only the first three-age sum and the final outcome.
    compact = np.stack((differences[..., :3].sum(axis=-1, dtype=np.int8), differences[..., -1]), axis=-1)
    fit_count, length_count, families_per_length = gap_labels.shape
    by_fit = compact.sum(axis=(1, 2)) / (length_count * families_per_length * np.array([3, 1]))
    denominator = np.array([3, 1]) * (fit_count * length_count * families_per_length)
    estimate = compact.sum(axis=(0, 1, 2)) / denominator
    cells = [outcomes[labels == group] for outcomes, labels in zip(compact.reshape(-1, families_per_length, 2),
                                                                  gap_labels.reshape(-1, families_per_length), strict=True)
             for group in range(len(GAP_BINS))]
    require(all(len(cell) for cell in cells), "A registered fit-length-gap cell is empty")
    generator = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    deviations = np.empty(draws)
    for start in range(0, draws, 256):
        stop = min(start + 256, draws)
        samples = np.zeros((stop - start, 2), dtype=np.int64)
        for cell in cells:
            selected = generator.integers(len(cell), size=(stop - start, len(cell)), dtype=np.int32)
            samples += cell[selected].sum(axis=1)
        deviations[start:stop] = np.abs(samples / denominator - estimate).max(axis=1)
    radius = float(np.quantile(deviations, .95, method="higher"))
    return by_fit, estimate, radius


def decisions(differences, gap_labels):
    by_fit, estimates, radius = paired_intervals(differences, gap_labels, draws=DRAWS)
    summary = {}
    for column, phase in enumerate(("early_mean", "terminal_noninferiority")):
        fixed = dict(zip(map(str, SEEDS), by_fit[:, column].tolist(), strict=True))
        estimate = float(estimates[column])
        summary[phase] = {"estimate": estimate, "simultaneous_95_interval": [estimate - radius, estimate + radius],
                          "paired_effect_by_fit": fixed, "positive_fits": sum(value > 0 for value in fixed.values())}
    early, terminal = (summary[key] for key in ("early_mean", "terminal_noninferiority"))
    early["ages"] = list(AGES[:3])
    early["checks"] = {"point_gain_at_least_minimum": early["estimate"] >= EARLY_MIN_GAIN,
                       "simultaneous_lower_bound_positive": early["simultaneous_95_interval"][0] > 0,
                       "minimum_positive_fits": early["positive_fits"] >= MIN_POSITIVE_FITS}
    early["passes"] = all(early["checks"].values())
    terminal["age"] = AGES[-1]
    terminal["passes"] = terminal["simultaneous_95_interval"][0] > TERMINAL_NI_FLOOR
    return {"contrasts": summary, "passes_both": early["passes"] and terminal["passes"],
            "gates": {"early_minimum_gain": EARLY_MIN_GAIN, "early_minimum_positive_fits": MIN_POSITIVE_FITS,
                      "terminal_lower_bound_floor": TERMINAL_NI_FLOOR},
            "bootstrap": {"draws": DRAWS, "pcg64_seed": BOOTSTRAP_SEED, "simultaneous_radius": radius,
                          "method": "two-sided 95th percentile of maximum absolute paired deviations",
                          "resampling_unit": "whole families inside each fixed fit, length and gap cell",
                          "weighting": "equal fits, lengths and early ages; original gap counts preserved"}}


def evaluate(checkpoints, fit_pin, output):
    # Both roles are still unopened until every matched fit checkpoint authenticates.
    latent, models = open_fit(checkpoints, fit_pin)
    seen, _, _ = evaluate_role("held-seen", TRAIN_LENGTHS, latent, models)
    shifted, diffs, gaps = evaluate_role("held-unseen", SHIFTED_LENGTHS, latent, models)
    report = {"study": STUDY, "phase": "held-aggregate", "protocol_sha256": PROTOCOL_SHA256,
              "implementation_sha256": implementation_sha(), "fit_lock_sha256": fit_pin,
              "scope": "generated clause length transfer only; parameter, label, and update matching",
              "seeds": list(SEEDS), "distinct_family_ages": list(AGES), "batch_families": BATCH,
              "trainable_parameters_per_arm": 270, "trainable_shapes_by_arm": {
                  arm: model_shapes(models[(SEEDS[0], arm, AGES[0])]) for arm in ARMS},
              "train_families_per_fit": TRAIN_FAMILIES, "noise_sd": NOISE_SD, "stock_margin_sd": STOCK_SD,
              "gap_bins": [list(bounds) for bounds in GAP_BINS], "strict_joint_relabelings": 2,
              "seen": seen, "unseen": shifted, "unseen_covariance_minus_self_attention": decisions(diffs, gaps)}
    return write_json(output, report, 0o644)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "held"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--fit-lock-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    read_pinned(args.protocol, PROTOCOL_SHA256)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.phase == "fit":
        require(args.fit_lock_sha256 is None and args.output is None, "Fit accepts no held arguments")
        print(fit(args.checkpoints))
    else:
        require(args.fit_lock_sha256 and args.output is not None and not args.output.exists(), "Need sealed fit and fresh output")
        print(evaluate(args.checkpoints, args.fit_lock_sha256, args.output))


if __name__ == "__main__":
    main()
