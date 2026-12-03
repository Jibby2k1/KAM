"""Replay the matched query-curvature acquisition prospect on generated inputs."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SCHEMA = "kam-query-curvature-acquisition-v1"
SEEDS = (911373, 911389, 911399, 911407, 911413, 911429)
LANES = ("split", "colocated")
ARMS = ("affine", "silu", "quadratic")
AGES = (0, 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
WIDTH, HIDDEN, BATCH_GROUPS = 12, 8, 24
MAGNITUDES = (.35, .55, .80, 1.05, 1.40, 1.80)
SIGNS = np.asarray(((-1, -1), (-1, 1), (1, -1), (1, 1)), dtype=np.float64)
ROLE = {"fit": (0, 16, .42), "development": (1, 8, .42), "held": (2, 16, .42), "held_double_nuisance": (2, 16, .84)}
THRESHOLD = .90
POSITIVE = 1e-9
BOOTSTRAP_DRAWS = 10_000


@dataclass(frozen=True)
class Panel:
    query: torch.Tensor
    key: torch.Tensor
    target_sign: torch.Tensor


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def basis_and_start(seed):
    basis, _ = np.linalg.qr(rng(seed, 0).normal(size=(WIDTH, WIDTH)))
    start = torch.from_numpy(rng(seed, 1).normal(scale=.35, size=(HIDDEN, WIDTH)))
    return basis, start


def composition_cells(role):
    index, _, _ = ROLE[role]
    return [(i, j) for i in range(len(MAGNITUDES)) for j in range(len(MAGNITUDES)) if (i + j) % 3 == index]


def role_audit():
    roles = ("fit", "development", "held")
    cells = [set(composition_cells(role)) for role in roles]
    if sum(map(len, cells)) != len(set.union(*cells)):
        raise AssertionError("Composition leaked across fit, development and held roles")
    for pairs in cells:
        if any({pair[side] for pair in pairs} != set(range(len(MAGNITUDES))) for side in (0, 1)):
            raise AssertionError("Each magnitude must be observed in both factor marginals in each role")
    return {role: [list(pair) for pair in composition_cells(role)] for role in roles}


def panel(seed, basis, role, lane):
    _, groups_per_cell, noise = ROLE[role]
    cells = np.asarray(composition_cells(role))
    magnitudes = np.asarray(MAGNITUDES)[np.repeat(cells, groups_per_cell, axis=0)]
    values = magnitudes[:, None] * SIGNS[None, :, :]
    u, v = values[..., 0], values[..., 1]
    coordinates = np.zeros((*u.shape, WIDTH), dtype=np.float64)
    coordinates[..., 0] = u
    coordinates[..., 2:] = rng(seed, list(ROLE).index(role) + 10).normal(
        scale=noise, size=(len(values), 1, WIDTH - 2))
    if lane == "colocated":
        coordinates[..., 1] = v
    keys = v if lane == "split" else np.ones_like(u)
    query = coordinates @ basis
    truth = np.sign(u * v)
    first_coordinate = query @ basis[0]
    witness = first_coordinate * (keys if lane == "split" else query @ basis[1])
    if not np.all(witness * truth > POSITIVE):
        raise AssertionError("Analytic dot or product control failed the actual supplied input")
    return Panel(torch.from_numpy(query), torch.from_numpy(keys.copy()), torch.from_numpy(truth))


class QueryHead(nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.inward = nn.Parameter(initial.clone())
        self.outward = nn.Parameter(initial.new_zeros(HIDDEN))

    def parts(self, inputs, mode):
        a = inputs @ self.inward.T
        odd = a @ self.outward
        if mode == "affine":
            return odd, torch.zeros_like(odd)
        even_activations = a * torch.tanh(a / 2) if mode == "silu" else a.square() / 2
        return odd, even_activations @ self.outward

    def forward(self, inputs, keys, mode):
        odd, even = self.parts(inputs, mode)
        return (odd + even) * keys


def strict(signed):
    return float((signed > POSITIVE).all(dim=1).double().mean())


@torch.no_grad()
def measure(model, data, mode, lane):
    odd, even = model.parts(data.query, mode)
    full = (odd + even) * data.key
    signed = full * data.target_sign
    if not torch.equal(model(data.query, -data.key, mode), -full):
        raise AssertionError("Candidate reversal changed more than its sign")
    interaction = ((odd + even) * data.target_sign).mean(dim=1)
    if lane == "colocated" and mode == "affine" and interaction.abs().max().item() > 1e-11:
        raise AssertionError("A colocated affine score acquired a mixed factor contrast")
    return {"strict_quartet_accuracy": strict(signed), "mean_gold_margin": float(signed.mean()),
            "nll": float(F.softplus(-signed).mean()), "odd_only_strict_accuracy": strict(odd * data.key * data.target_sign),
            "query_mixed_contrast_rms": float(interaction.square().mean().sqrt()),
            "even_query_output_rms": float(even.square().mean().sqrt())}


def fit_order(seed, count):
    if count % BATCH_GROUPS:
        raise ValueError("All batches must preserve complete groups and the same exposure")
    stream = rng(seed, 2)
    epochs = AGES[-1] * BATCH_GROUPS // count
    order = np.concatenate([stream.permutation(count) for _ in range(epochs)]).reshape(AGES[-1], BATCH_GROUPS)
    return torch.from_numpy(order), sha256(order.tobytes()).hexdigest()


def fit(root, seed, lane, mode, initial, fit_panel, dev, order):
    model = QueryHead(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.01)
    checkpoints = {}
    folder = root / str(seed) / lane / mode
    folder.mkdir(parents=True)
    for age in range(AGES[-1] + 1):
        if age:
            idx = order[age - 1]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(fit_panel.query[idx], fit_panel.key[idx], mode)
            loss = F.softplus(-prediction * fit_panel.target_sign[idx]).mean()
            loss.backward()
            optimizer.step()
        if age not in AGES:
            continue
        output = folder / f"age-{age}.pt"
        torch.save({"age": age, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, output)
        checkpoints[str(age)] = {"weights_sha256": digest(output), "fit": measure(model, fit_panel, mode, lane),
                                 "development": measure(model, dev, mode, lane)}
    return checkpoints


def held_scores(root, seed, lane, mode, checkpoints, panels, initial):
    model = QueryHead(initial)
    for age in AGES:
        location = root / str(seed) / lane / mode / f"age-{age}.pt"
        entry = checkpoints[str(age)]
        if digest(location) != entry["weights_sha256"]:
            raise ValueError("Held scoring requires the sealed fit checkpoint")
        saved = torch.load(location, map_location="cpu", weights_only=True)
        if saved["age"] != age:
            raise ValueError("Saved checkpoint age differs")
        model.load_state_dict(saved["model"], strict=True)
        entry.update({role: measure(model, tape, mode, lane) for role, tape in panels.items()})


def acquisition(checkpoints):
    trace = [checkpoints[str(age)]["development"]["strict_quartet_accuracy"] for age in AGES]
    return next((a for a, s, t in zip(AGES[:-1], trace[:-1], trace[1:], strict=True) if min(s, t) >= THRESHOLD), None)


def area(checkpoints, role):
    curve = [checkpoints[str(age)][role]["strict_quartet_accuracy"] for age in AGES[1:]]
    grid = np.log2(AGES[1:])
    return float(np.trapezoid(curve, grid) / (grid[-1] - grid[0]))


def summarize(records):
    summary = {}
    for lane in LANES:
        summary[lane] = {}
        for mode in ARMS:
            cells = [records[str(seed)][lane][mode] for seed in SEEDS]
            final = [cell[str(AGES[-1])] for cell in cells]
            summary[lane][mode] = {"sustained_development_crossing_age_by_seed": [acquisition(cell) for cell in cells]}
            for role in ("held", "held_double_nuisance"):
                summary[lane][mode][role] = {"strict_log_update_auc_by_seed": [area(cell, role) for cell in cells],
                                             "terminal_strict_accuracy_by_seed": [cell[role]["strict_quartet_accuracy"] for cell in final],
                                             "terminal_same_weight_odd_only_accuracy_by_seed": [
                                                 cell[role]["odd_only_strict_accuracy"] for cell in final]}
    delta = np.subtract(*(summary["colocated"][mode]["held"]["strict_log_update_auc_by_seed"]
                          for mode in ("silu", "quadratic")))
    selections = rng(911471, 0).integers(len(SEEDS), size=(BOOTSTRAP_DRAWS, len(SEEDS)))
    primary = {"mean": float(delta.mean()), "by_seed": delta.tolist(),
               "paired_seed_percentile_95": np.quantile(delta[selections].mean(axis=1), (.025, .975)).tolist(),
               "draws": BOOTSTRAP_DRAWS}
    return summary, primary


def run(output, checkpoints):
    protocol = Path(__file__).with_name("PROTOCOL.md")
    roles = role_audit()
    if output.exists():
        raise FileExistsError(output)
    checkpoints.mkdir(mode=0o700)
    records, fit_order_pins = {}, {}
    for seed in SEEDS:
        records[str(seed)] = {}
        basis, initial = basis_and_start(seed)
        for lane in LANES:
            fit_panel, dev = (panel(seed, basis, role, lane) for role in ("fit", "development"))
            order, pin = fit_order(seed, len(fit_panel.query))
            fit_order_pins[str(seed)] = pin
            records[str(seed)][lane] = {mode: fit(checkpoints, seed, lane, mode, initial, fit_panel, dev, order)
                                        for mode in ARMS}
    with (checkpoints / "development-locked.json").open("x") as handle:
        json.dump(records, handle, sort_keys=True, allow_nan=False)
    development_pin = digest(checkpoints / "development-locked.json")

    for seed in SEEDS:
        basis, initial = basis_and_start(seed)
        for lane in LANES:
            panels = {role: panel(seed, basis, role, lane) for role in ("held", "held_double_nuisance")}
            for mode in ARMS:
                held_scores(checkpoints, seed, lane, mode, records[str(seed)][lane][mode], panels, initial)
    summary, primary = summarize(records)
    result = {"study": SCHEMA, "protocol_sha256": digest(protocol), "development_lock_sha256": development_pin,
              "seeds": SEEDS, "ages": AGES, "parameters_per_head": HIDDEN * (WIDTH + 1),
              "groups_per_seed_and_role": {role: len(composition_cells(role)) * groups_per_cell
                                           for role, (_, groups_per_cell, _) in ROLE.items()},
              "composition_cell_indices": roles, "training_order_sha256_by_seed": fit_order_pins,
              "analytic_product_and_split_dot_controls_passed": True, "strict_threshold": POSITIVE,
              "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "threads": 1, "dtype": "float64"},
              "primary_silu_minus_quadratic_colocated_held_strict_log_update_auc": primary,
              "summary": summary, "by_seed": records}
    with output.open("x") as handle:
        json.dump(result, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.checkpoints)
