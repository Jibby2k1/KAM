"""Fit and score the registered generated clause-covariance experiment on CPU."""

from argparse import ArgumentParser
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PROTOCOL_PIN = "97332b9b28b0996239b9991e58b87d589b1bd2a32e694e96673c06f86ab88a34"
STUDY = "kam-generated-clause-pair-covariance-v1"
ARMS = ("product", "context_silu", "context_square")
AGES = (32, 64, 128, 256)
SEEDS = tuple(range(731301, 731313))
DIM, RANK = 8, 4
TRAIN_FAMILIES, HELD_FAMILIES, BATCH = 4096, 2048, 128
LATENT_SEED, BOOTSTRAP_SEED, DRAWS = 731300, 901234, 20000
ROLE_NOISE = {"train": .60, "id": .60, "shifted": 1.20}
MIN_EFFECT, MIN_POSITIVE = .05, 10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_pinned(path, expected):
    data = path.read_bytes()
    require(sha256(data) == expected, f"Authenticated bytes do not match for {path.name}")
    return data


def write_json(path, payload, mode):
    data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "wb") as out:
        out.write(data)
    return sha256(data)


def rng(seed, role):
    domain = f"{STUDY}:{seed}:{role}".encode()
    return torch.Generator(device="cpu").manual_seed(int.from_bytes(hashlib.sha256(domain).digest()[:8], "big"))


def latent_directions():
    return F.normalize(torch.randn(2, DIM, generator=rng(LATENT_SEED, "latent")), dim=-1)


def digest_tensors(*tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        plain = tensor.detach().cpu().contiguous()
        digest.update(f"{plain.dtype}:{tuple(plain.shape)}\n".encode())
        digest.update(plain.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class Families:
    x: torch.Tensor
    y: torch.Tensor
    target: torch.Tensor
    stock: torch.Tensor

    def take(self, indices):
        return Families(self.x[indices], self.y[indices], self.target[indices], self.stock[indices])

    def digest(self):
        return digest_tensors(self.x, self.y, self.target, self.stock)


def generate(seed, role, count, noise, latent):
    """Each pair of raw clauses is represented by its signed difference."""
    features = []
    signs = []
    for side, direction in zip(("x", "y"), latent, strict=True):
        generator = rng(seed, f"{role}:{side}")
        sign = (2 * torch.randint(2, (count,), generator=generator) - 1).float()
        magnitude = .5 + torch.rand(count, generator=generator)
        raw_noise = torch.randn(count, DIM, generator=generator)
        perpendicular = raw_noise - (raw_noise @ direction)[:, None] * direction[None, :]
        features.append((sign * magnitude)[:, None] * direction[None, :] + noise * perpendicular)
        signs.append(sign)
    stock = .5 * torch.randn(count, generator=rng(seed, f"{role}:stock"))
    return Families(*features, signs[0] * signs[1], stock)


def paired_projections(seed):
    return torch.randn(2, RANK, DIM, generator=rng(seed, "initial-projections")) / DIM**.5


class Branch(nn.Module):
    def __init__(self, arm, projections):
        super().__init__()
        require(arm in ARMS, "Unknown branch")
        self.arm = arm
        self.x_weight, self.y_weight = (nn.Parameter(weight.clone()) for weight in projections)
        self.output_weight = nn.Parameter(torch.zeros(RANK))
        self.register_buffer("scale", torch.ones(RANK))

    def features(self, x, y):
        if self.arm == "product":
            # Two-clause covariance is the product of differences divided by four.
            return F.linear(x, self.x_weight) * F.linear(y, self.y_weight) / 4
        joint = F.linear(torch.cat((x, y), dim=-1), torch.cat((self.x_weight, self.y_weight), dim=-1))
        return F.silu(joint) if self.arm == "context_silu" else joint.square()

    def pair_features(self, x, y):
        ordered_x = torch.stack((x, -x), dim=1)
        ordered_y = torch.stack((y, -y), dim=1)
        return self.features(ordered_x, ordered_y) - self.features(ordered_x, -ordered_y)

    @torch.no_grad()
    def calibrate(self, train):
        # Both labelings contribute equally. The unlabeled RMS stays a constant buffer.
        hidden = self.pair_features(train.x, train.y)
        scale = hidden.square().mean(dim=(0, 1)).sqrt()
        require(bool(torch.isfinite(scale).all() and (scale > 0).all()), "Invalid initial training scale")
        self.scale.copy_(scale)

    def paired_margins(self, families, *, swap_partners=False):
        require(not swap_partners or self.arm == "product", "Swap is registered for the product branch only")
        y = -families.y if swap_partners else families.y
        # Simultaneously renaming both clauses preserves the target and stock margin.
        hidden = self.pair_features(families.x, y)
        learned = F.linear(hidden / self.scale, self.output_weight[None, :]).squeeze(-1)
        return families.target[:, None] * (families.stock[:, None] + learned)


def train_batches(seed):
    generator = rng(seed, "minibatch-order")
    return torch.stack([torch.randperm(TRAIN_FAMILIES, generator=generator)
                        for _ in range(AGES[-1] // (TRAIN_FAMILIES // BATCH))]).reshape(-1, BATCH)


def train_update(network, optimiser, minibatch):
    optimiser.zero_grad(set_to_none=True)
    loss = F.softplus(-network.paired_margins(minibatch)).mean()
    loss.backward()
    optimiser.step()


def strict_outcomes(network, families, *, swap_partners=False):
    with torch.no_grad():
        margins = network.paired_margins(families, swap_partners=swap_partners)
        require(bool(torch.isfinite(margins).all()), "Nonfinite held margin")
        return (margins > 0).all(dim=-1)


def checkpoint_name(seed, arm, age):
    return f"{seed}-{arm}-{age:03d}.pt"


def implementation_sha():
    return sha256(Path(__file__).read_bytes())


def fit(checkpoints):
    # Exclusive, owner-only output avoids modifying an earlier fit authority.
    checkpoints.mkdir(mode=0o700)
    latent = latent_directions()
    fits, pins = {}, {}
    for seed in SEEDS:
        train = generate(seed, "train", TRAIN_FAMILIES, ROLE_NOISE["train"], latent)
        batches, projections = train_batches(seed), paired_projections(seed)
        fits[str(seed)] = {"train_families_sha256": train.digest(), "batch_order_sha256": digest_tensors(batches),
                           "start_projections_sha256": digest_tensors(projections), "frozen_scale_sha256": {}}
        for arm in ARMS:
            network = Branch(arm, projections)
            network.calibrate(train)
            fits[str(seed)]["frozen_scale_sha256"][arm] = digest_tensors(network.scale)
            optimiser = torch.optim.AdamW(network.parameters(), lr=.03, weight_decay=.001)
            for update, indices in enumerate(batches, start=1):
                train_update(network, optimiser, train.take(indices))
                if update in AGES:
                    name = checkpoint_name(seed, arm, update)
                    checkpoint = checkpoints / name
                    torch.save(network.state_dict(), checkpoint)
                    checkpoint.chmod(0o600)
                    pins[name] = sha256(checkpoint.read_bytes())
    payload = {"study": STUDY, "phase": "fit-only", "protocol_sha256": PROTOCOL_PIN,
               "implementation_sha256": implementation_sha(), "latent_sha256": digest_tensors(latent),
               "fit_inputs": fits, "checkpoints_sha256": pins,
               "threads": torch.get_num_threads(), "torch_version": str(torch.__version__)}
    return write_json(checkpoints / "fit-lock.json", payload, 0o600)


def open_fit_lock(checkpoints, pin):
    lock = json.loads(read_pinned(checkpoints / "fit-lock.json", pin))
    expected_names = {checkpoint_name(seed, arm, age) for seed in SEEDS for arm in ARMS for age in AGES}
    require(lock["study"] == STUDY and lock["phase"] == "fit-only" and lock["protocol_sha256"] == PROTOCOL_PIN
            and lock["implementation_sha256"] == implementation_sha()
            and lock["torch_version"] == str(torch.__version__) and lock["threads"] == torch.get_num_threads()
            and set(lock["checkpoints_sha256"]) == expected_names and set(lock["fit_inputs"]) == set(map(str, SEEDS)),
            "Fit lock lost its protocol, implementation, runtime or denominator")
    latent = latent_directions()
    require(lock["latent_sha256"] == digest_tensors(latent), "Fixed latent directions changed")
    # Authenticate all fit artifacts before constructing either held panel.
    states = {}
    for seed in SEEDS:
        projections = paired_projections(seed)
        fit_input = lock["fit_inputs"][str(seed)]
        require(fit_input["start_projections_sha256"] == digest_tensors(projections)
                and fit_input["batch_order_sha256"] == digest_tensors(train_batches(seed)),
                "Paired initialization or training order changed")
        for arm in ARMS:
            for age in AGES:
                name = checkpoint_name(seed, arm, age)
                encoded = read_pinned(checkpoints / name, lock["checkpoints_sha256"][name])
                state = torch.load(io.BytesIO(encoded), map_location="cpu", weights_only=True)
                require(fit_input["frozen_scale_sha256"][arm] == digest_tensors(state["scale"]),
                        "Frozen scale changed across updates")
                checked = Branch(arm, projections)
                checked.load_state_dict(state, strict=True)
                require(all(bool(torch.isfinite(tensor).all()) for tensor in state.values()), "Nonfinite fitted state")
                states[(seed, arm, age)] = checked
    return latent, states


def primary_statistics(differences, *, draws=DRAWS):
    """Two-sided max-absolute-deviation intervals over fixed paired fits."""
    require(differences.ndim == 3 and differences.shape[2] == 2 and differences.shape[0] > 0
            and differences.shape[1] > 0 and differences.dtype == np.int8 and draws > 0
            and np.all((differences >= -1) & (differences <= 1)), "Invalid paired binary outcome differences")
    by_fit = differences.mean(axis=1)
    estimate = by_fit.mean(axis=0)
    fits, families, _ = differences.shape
    generator = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    deviations = []
    for start in range(0, draws, 128):
        block = min(128, draws - start)
        pooled_sums = np.zeros((block, 2), dtype=np.int64)
        for fit_rows in differences:
            sampled = generator.integers(0, families, size=(block, families), dtype=np.int32)
            pooled_sums += fit_rows[sampled].sum(axis=1)
        deviation = np.abs(pooled_sums / (fits * families) - estimate).max(axis=1)
        deviations.append(deviation)
    radius = float(np.quantile(np.concatenate(deviations), .95, method="higher"))
    return by_fit, estimate, radius


def registered_decision(differences):
    by_fit, effects, radius = primary_statistics(differences, draws=DRAWS)
    contrasts = {}
    for column, control in enumerate(("context_silu", "fixed_product_partner_swap")):
        values = by_fit[:, column]
        effect = float(effects[column])
        lower, upper = effect - radius, effect + radius
        count_positive = int((values > 0).sum())
        passed = effect >= MIN_EFFECT and lower > 0 and count_positive >= MIN_POSITIVE
        contrasts[f"product_minus_{control}"] = {"mean": effect, "simultaneous_95_interval": [lower, upper],
                                                  "fit_effects": dict(zip(map(str, SEEDS), values.tolist(), strict=True)),
                                                  "positive_fits": count_positive, "passed": passed}
    return {"contrasts": contrasts, "passes_both": all(row["passed"] for row in contrasts.values()),
            "shared_simultaneous_radius": radius, "draws": DRAWS, "draw_seed": BOOTSTRAP_SEED,
            "interval": "two-sided maximum absolute deviation across two paired contrasts",
            "resampling_unit": "paired families stratified within 12 fixed fits",
            "minimum_point_effect": MIN_EFFECT, "minimum_positive_fits": MIN_POSITIVE}


def held(checkpoints, lock_pin, output):
    latent, models = open_fit_lock(checkpoints, lock_pin)
    roles, outcomes = {}, {}
    for role in ("id", "shifted"):
        counts, panel_pins = {}, {}
        for seed in SEEDS:
            families = generate(seed, role, HELD_FAMILIES, ROLE_NOISE[role], latent)
            panel_pins[str(seed)] = families.digest()
            counts[str(seed)] = {}
            for age in AGES:
                arms = {arm: strict_outcomes(models[(seed, arm, age)], families) for arm in ARMS}
                if age == AGES[-1] and role == "shifted":
                    arms["fixed_product_partner_swap"] = strict_outcomes(models[(seed, "product", age)], families,
                                                                         swap_partners=True)
                    outcomes[seed] = arms
                counts[str(seed)][str(age)] = {arm: int(outcome.sum()) for arm, outcome in arms.items()}
        pooled = {str(age): {arm: sum(rows[str(age)][arm] for rows in counts.values())
                            for arm in counts[str(SEEDS[0])][str(age)]} for age in AGES}
        roles[role] = {"strict_counts_by_fit_and_age": counts, "pooled_strict_counts_by_age": pooled,
                       "families_per_fit": HELD_FAMILIES, "held_input_commitments_sha256": panel_pins}
    differences = np.stack([np.column_stack([(outcomes[seed]["product"].short() - outcomes[seed][control].short()).numpy()
                                            for control in ("context_silu", "fixed_product_partner_swap")])
                            for seed in SEEDS]).astype(np.int8)
    quadratic = [float((outcomes[seed]["product"].float() - outcomes[seed]["context_square"].float()).double().mean())
                 for seed in SEEDS]
    report = {"study": STUDY, "phase": "held-aggregate", "protocol_sha256": PROTOCOL_PIN,
              "implementation_sha256": implementation_sha(), "fit_lock_sha256": lock_pin,
              "seeds": list(SEEDS), "ages": list(AGES), "trainable_parameters_per_arm": RANK * (2 * DIM + 1),
              "scope": "generated latent cue alignment, no natural cases or model states exported",
              "feature_scaling": "frozen per-unit initial training RMS of candidate-score feature differences over both labelings",
              "quadratic_control_scope": "paired square contrast equals eight times the product covariance contrast in exact arithmetic; matched initial RMS cancels that factor",
              "train_families_per_fit": TRAIN_FAMILIES, "views_per_family": 2, "roles": roles,
              "shifted_age256_primary": registered_decision(differences),
              "shifted_age256_product_minus_quadratic_descriptive": {
                  "mean": float(np.mean(quadratic)), "fit_effects": dict(zip(map(str, SEEDS), quadratic, strict=True))}}
    return write_json(output, report, 0o644)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "held"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--fit-lock-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    read_pinned(args.protocol, PROTOCOL_PIN)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.phase == "fit":
        require(args.fit_lock_sha256 is None and args.output is None, "Fit phase accepts no held arguments")
        print(fit(args.checkpoints))
    else:
        require(args.fit_lock_sha256 and args.output is not None and not args.output.exists(), "Need held lock and fresh output")
        print(held(args.checkpoints, args.fit_lock_sha256, args.output))


if __name__ == "__main__":
    main()
