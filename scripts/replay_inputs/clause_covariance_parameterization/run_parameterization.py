"""Frozen-factor, trained-factor, and direct-matrix covariance comparison."""

from argparse import ArgumentParser
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STUDY = "kam-generated-covariance-parameterization-v1"
PROTOCOL_SHA256 = "89bdd0cbc8c735e78d7d8611e977c720306126e5f397b27e2ced6a75b8a90291"
RUNNER_SHA256 = "3c0eb6c8a3f80568eb5420c6ab188d8516ea56bc81f462c71a927df258a65110"
ARMS = ("full", "frozen_factors", "direct_matrix")
RATES = (.005, .015, .045)
FIXED_RATE = .015
DEV_SEEDS = tuple(range(731510, 731514))
MAIN_SEEDS = tuple(range(731531, 731543))
WEIGHT_DECAY = .001
NI_FLOOR = -.02
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 20_000, 901236
MAIN_LABELS = ("frozen_early", "frozen_terminal", "direct_early", "direct_terminal")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_pinned(path, pin):
    data = path.read_bytes()
    require(sha(data) == pin, f"Pinned SHA-256 differs for {path.name}")
    return data


def parent_runner(path):
    data = read_pinned(path, RUNNER_SHA256)
    spec = importlib.util.spec_from_file_location("covariance_length_reference", path)
    require(spec is not None and spec.loader is not None, "Cannot import pinned generator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(data, str(path), "exec"), module.__dict__)
    return module


def code_pin():
    return sha(Path(__file__).read_bytes())


class DirectMatrix(nn.Module):
    """Train the sixteen effective matcher coefficients without a factorization."""

    def __init__(self, dimension):
        super().__init__()
        self.matrix = nn.Parameter(torch.zeros(dimension, dimension))

    def difference(self, layout, valid):
        dim = self.matrix.shape[0]
        x = layout[:, 0, :, :dim].double().masked_fill(~valid[:, :, None], 0.)
        dy = (layout[:, 0, :, dim:].double() - layout[:, 1, :, dim:].double()).masked_fill(~valid[:, :, None], 0.)
        scaled = (x.transpose(1, 2) @ dy) / valid.sum(dim=1).double().sqrt()[:, None, None]
        return scaled.to(self.matrix.dtype)

    def forward(self, layout, valid):
        return (self.difference(layout, valid) * self.matrix).sum(dim=(1, 2))


def new_model(reference, arm, seed):
    if arm == "direct_matrix":
        return DirectMatrix(reference.DIM)
    model = reference.new_model("covariance", seed)
    if arm == "frozen_factors":
        model.left.requires_grad_(False)
        model.right.requires_grad_(False)
    return model


def effective_dictionary_rank(model):
    atoms = (model.left.double()[:, :, None] * model.right.double()[:, None, :]).flatten(1).T
    singular = torch.linalg.svdvals(atoms).detach()
    cutoff = float(singular[0]) * max(atoms.shape) * torch.finfo(torch.float64).eps
    return {"rank": int((singular > cutoff).sum()), "row_dimension": atoms.shape[0],
            "threshold": cutoff, "minimum_singular_value": float(singular[-1]),
            "maximum_singular_value": float(singular[0])}


def signed_margins(reference, model, family, layout):
    if isinstance(model, DirectMatrix):
        return family.target * (family.stock + model(layout, family.valid))
    return reference.margins(model, family, layout)


def train_one(reference, model, optimizer, batch):
    layout = torch.where(batch.train_use_second[:, None, None, None], batch.relabeled_values(), batch.values)
    cost = F.softplus(-signed_margins(reference, model, batch, layout)).mean()
    optimizer.zero_grad(set_to_none=True)
    cost.backward()
    optimizer.step()


@torch.no_grad()
def strict_score(reference, model, panels):
    strict = []
    for start in range(0, len(panels.target), 128):
        panel = panels.take(slice(start, start + 128))
        ordinary = signed_margins(reference, model, panel, panel.values)
        relabeled = signed_margins(reference, model, panel, panel.relabeled_values())
        require(bool(torch.isfinite(ordinary).all() and torch.isfinite(relabeled).all()), "Nonfinite held margin")
        strict.append((ordinary > 0) & (relabeled > 0))
    return torch.cat(strict)


def model_counts(model):
    return {"total": sum(value.numel() for value in model.parameters()),
            "trainable": sum(value.numel() for value in model.parameters() if value.requires_grad)}


def rate_key(rate):
    return f"{rate:.3f}"


def config_grid(selected):
    if selected is None:
        return tuple((arm, rate) for arm in ARMS for rate in RATES)
    return tuple((arm, rate) for arm in ARMS for rate in sorted({selected[arm], FIXED_RATE}))


def name(seed, arm, rate, age):
    return f"{seed}-{arm}-{rate_key(rate)}-{age:04d}.pt"


@torch.no_grad()
def verify_stock_start(reference, models, family):
    for start in range(0, len(family.target), 128):
        batch = family.take(slice(start, start + 128))
        stock = batch.target * batch.stock
        for layout in (batch.values, batch.relabeled_values()):
            for model in models.values():
                actual = signed_margins(reference, model, batch, layout)
                require(actual.dtype == stock.dtype == torch.float32
                        and torch.equal(actual.contiguous().view(torch.int32), stock.contiguous().view(torch.int32)),
                        "A matched arm failed exact initial stock-margin parity")
    return 2 * len(family.target)


def fit_stage(reference, phase, root, seeds, configs, selection_pin):
    root.mkdir(mode=0o700)
    latent = reference.directions()
    fits, checksums = {}, {}
    for seed in seeds:
        family = reference.make_panel(seed, f"{STUDY}:{phase}:train", reference.TRAIN_LENGTHS,
                                      reference.TRAIN_FAMILIES, latent, train=True)
        initial = {arm: new_model(reference, arm, seed) for arm in ARMS}
        base, frozen = (initial[arm] for arm in ("full", "frozen_factors"))
        require(torch.equal(base.left, frozen.left) and torch.equal(base.right, frozen.right)
                and torch.equal(base.out, frozen.out), "Factorized arms lost their identical starts")
        counts = {arm: model_counts(model) for arm, model in initial.items()}
        require(counts == {"full": {"total": 270, "trainable": 270}, "frozen_factors": {"total": 270, "trainable": 30},
                           "direct_matrix": {"total": 16, "trainable": 16}}, "Unexpected parameter counts")
        fit = {"train_panel_sha256": family.digest(), "initial_states_sha256": {
                arm: reference.tensor_digest(*model.parameters()) for arm, model in initial.items()},
               "initial_factor_dictionary": effective_dictionary_rank(frozen), "parameter_counts": counts,
               "initial_stock_exact_margins_per_arm": verify_stock_start(reference, initial, family)}
        fits[str(seed)] = fit
        for arm, rate in configs:
            model = new_model(reference, arm, seed)
            optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad),
                                          lr=rate, weight_decay=WEIGHT_DECAY)
            for before in range(0, reference.TRAIN_FAMILIES, reference.BATCH):
                after = before + reference.BATCH
                train_one(reference, model, optimizer, family.take(slice(before, after)))
                if after in reference.AGES:
                    if arm == "frozen_factors":
                        require(torch.equal(model.left, frozen.left) and torch.equal(model.right, frozen.right),
                                "Frozen factor values changed")
                    filename = name(seed, arm, rate, after)
                    checkpoint = root / filename
                    torch.save(model.state_dict(), checkpoint)
                    checkpoint.chmod(0o600)
                    checksums[filename] = sha(checkpoint.read_bytes())
    return reference.write_json(root / "fit-lock.json", {
        "study": STUDY, "phase": phase, "protocol_sha256": PROTOCOL_SHA256, "implementation_sha256": code_pin(),
        "reference_runner_sha256": RUNNER_SHA256, "selection_sha256": selection_pin,
        "torch_version": str(torch.__version__), "threads": torch.get_num_threads(), "seeds": list(seeds),
        "ages": list(reference.AGES), "configs": [[arm, rate] for arm, rate in configs],
        "latent_sha256": reference.tensor_digest(latent), "fits": fits, "checkpoints_sha256": checksums}, 0o600)


def open_fit(reference, root, fit_pin, phase, seeds, configs, selection_pin):
    lock = json.loads(read_pinned(root / "fit-lock.json", fit_pin))
    cp_names = {name(seed, arm, rate, age) for seed in seeds for arm, rate in configs for age in reference.AGES}
    require(lock["study"] == STUDY and lock["phase"] == phase and lock["protocol_sha256"] == PROTOCOL_SHA256
            and lock["implementation_sha256"] == code_pin() and lock["reference_runner_sha256"] == RUNNER_SHA256
            and lock["selection_sha256"] == selection_pin and lock["torch_version"] == str(torch.__version__)
            and lock["threads"] == torch.get_num_threads() and lock["seeds"] == list(seeds)
            and lock["ages"] == list(reference.AGES) and lock["configs"] == [[arm, rate] for arm, rate in configs]
            and set(lock["checkpoints_sha256"]) == cp_names and set(lock["fits"]) == set(map(str, seeds)),
            "Fit lock differs from the registered phase or roster")
    latent = reference.directions()
    require(lock["latent_sha256"] == reference.tensor_digest(latent), "Fixed latent directions differ")
    models = {}
    for seed in seeds:
        for arm, rate in configs:
            initial = new_model(reference, arm, seed)
            fit = lock["fits"][str(seed)]
            require(fit["parameter_counts"][arm] == model_counts(initial)
                    and fit["initial_stock_exact_margins_per_arm"] == 2 * reference.TRAIN_FAMILIES
                    and fit["initial_states_sha256"][arm] == reference.tensor_digest(*initial.parameters()),
                    "Origin model or parameter count changed")
            for age in reference.AGES:
                filename = name(seed, arm, rate, age)
                state = torch.load(io.BytesIO(read_pinned(root / filename, lock["checkpoints_sha256"][filename])),
                                   map_location="cpu", weights_only=True)
                require(all(bool(torch.isfinite(value).all()) for value in state.values()), "Nonfinite checkpoint parameter")
                if arm == "frozen_factors":
                    require(torch.equal(initial.left, state["left"]) and torch.equal(initial.right, state["right"]),
                            "Frozen checkpoint lost the original factors")
                model = new_model(reference, arm, seed)
                model.load_state_dict(state, strict=True)
                models[(seed, arm, rate, age)] = model
    return latent, models, lock


def score_grid(reference, state, seed, panel, age, configs):
    return {(arm, rate): strict_score(reference, state[(seed, arm, rate, age)], panel) for arm, rate in configs}


def select_rates(counts):
    """Maximize exact summed counts, then favor the middle rate and smaller rate."""
    return {arm: min(RATES, key=lambda rate: (-counts[arm][rate_key(rate)], rate != FIXED_RATE, rate)) for arm in ARMS}


def dev_select(reference, checkpoint_root, fit_pin, output):
    configs = config_grid(None)
    latent, models, lock = open_fit(reference, checkpoint_root, fit_pin, "dev-fit", DEV_SEEDS, configs, None)
    totals = {arm: {rate_key(rate): 0 for rate in RATES} for arm in ARMS}
    by_fit, panel_pins = {}, {}
    for seed in DEV_SEEDS:
        panel = reference.make_panel(seed, f"{STUDY}:dev:select", reference.SHIFTED_LENGTHS,
                                     reference.HELD_PER_LENGTH, latent, train=False)
        panel_pins[str(seed)] = panel.digest()
        by_fit[str(seed)] = {}
        for age in reference.AGES[:3]:
            graded = score_grid(reference, models, seed, panel, age, configs)
            fit_age = {str(n): {arm: {} for arm in ARMS} for n in reference.SHIFTED_LENGTHS}
            for (arm, rate), strict in graded.items():
                totals[arm][rate_key(rate)] += int(strict.sum())
                for n in reference.SHIFTED_LENGTHS:
                    fit_age[str(n)][arm][rate_key(rate)] = int(strict[panel.length == n].sum())
            by_fit[str(seed)][str(age)] = fit_age
    denominator = len(DEV_SEEDS) * 3 * len(reference.SHIFTED_LENGTHS) * reference.HELD_PER_LENGTH
    return reference.write_json(output, {
        "study": STUDY, "phase": "dev-select", "protocol_sha256": PROTOCOL_SHA256, "implementation_sha256": code_pin(),
        "reference_runner_sha256": RUNNER_SHA256, "dev_fit_lock_sha256": fit_pin, "dev_fit_seeds": list(DEV_SEEDS),
        "selection_ages": list(reference.AGES[:3]), "evaluation_lengths": list(reference.SHIFTED_LENGTHS),
        "family_count_per_fit_and_length": reference.HELD_PER_LENGTH, "selection_denominator_per_arm_rate": denominator,
        "strict_counts_by_fit_age_length": by_fit, "summed_strict_counts": totals, "selected_rates": select_rates(totals),
        "independent_selection_inputs_sha256": panel_pins,
        "initial_rank_and_parity_by_fit": {seed: {k: record[k] for k in
            ("initial_factor_dictionary", "parameter_counts", "initial_stock_exact_margins_per_arm")}
            for seed, record in lock["fits"].items()}}, 0o600)


def open_selection(reference, path, pin):
    source = json.loads(read_pinned(path, pin))
    require(source["study"] == STUDY and source["phase"] == "dev-select" and source["protocol_sha256"] == PROTOCOL_SHA256
            and source["implementation_sha256"] == code_pin() and source["reference_runner_sha256"] == RUNNER_SHA256
            and source["dev_fit_seeds"] == list(DEV_SEEDS) and source["selection_ages"] == list(reference.AGES[:3])
            and source["evaluation_lengths"] == list(reference.SHIFTED_LENGTHS)
            and source["family_count_per_fit_and_length"] == reference.HELD_PER_LENGTH,
            "Rate lock has different evaluation authority")
    counts = source["strict_counts_by_fit_age_length"]
    require(set(counts) == set(map(str, DEV_SEEDS)), "Development fit roster changed")
    expected_denominator = len(DEV_SEEDS) * 3 * len(reference.SHIFTED_LENGTHS) * reference.HELD_PER_LENGTH
    totals = {arm: {rate_key(rate): 0 for rate in RATES} for arm in ARMS}
    for fit in counts.values():
        require(set(fit) == set(map(str, reference.AGES[:3])), "Development ages changed")
        for age in fit.values():
            require(set(age) == set(map(str, reference.SHIFTED_LENGTHS)), "Development lengths changed")
            for length in age.values():
                require(set(length) == set(ARMS), "Development matching lost an arm")
                for arm, options in length.items():
                    require(set(options) == {rate_key(rate) for rate in RATES}, "Development matching lost a rate")
                    for rate, count in options.items():
                        require(type(count) is int and 0 <= count <= reference.HELD_PER_LENGTH,
                                "Invalid strict development numerator")
                        totals[arm][rate] += count
    selected = select_rates(totals)
    require(source["selection_denominator_per_arm_rate"] == expected_denominator
            and source["summed_strict_counts"] == totals and source["selected_rates"] == selected,
            "Stored rate selection does not reconstruct from the exact counts")
    return selected


def compact_differences(differences):
    early = differences[..., :3].sum(axis=-1, dtype=np.int8)
    terminal = differences[..., -1]
    return np.stack((early[..., 0], terminal[..., 0], early[..., 1], terminal[..., 1]), axis=-1)


def paired_intervals(differences, gap_labels, *, draws, groups):
    """One whole-family draw per stratum for all four prespecified estimates."""
    require(differences.ndim == 5 and differences.shape[:3] == gap_labels.shape and differences.shape[-2:] == (2, 4)
            and differences.dtype == np.int8 and draws > 0 and groups > 0
            and np.all((differences >= -1) & (differences <= 1))
            and np.all((gap_labels >= 0) & (gap_labels < groups)), "Invalid paired comparison arrays")
    condensed = compact_differences(differences)
    fit_count, length_count, families_per_length = gap_labels.shape
    denominator_by_fit = np.array([3, 1, 3, 1]) * (length_count * families_per_length)
    denominator = denominator_by_fit * fit_count
    by_fit = condensed.sum(axis=(1, 2)) / denominator_by_fit
    estimate = condensed.sum(axis=(0, 1, 2)) / denominator
    strata = [outcomes[gaps == gap] for outcomes, gaps in zip(condensed.reshape(-1, families_per_length, 4),
                                                             gap_labels.reshape(-1, families_per_length), strict=True)
              for gap in range(groups)]
    require(all(len(rows) > 0 for rows in strata), "A registered fit-length-gap cell is empty")
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    deviations = np.empty(draws)
    for start in range(0, draws, 256):
        stop = min(start + 256, draws)
        samples = np.zeros((stop - start, 4), dtype=np.int64)
        for cell in strata:
            selected = rng.integers(len(cell), size=(stop - start, len(cell)), dtype=np.int32)
            samples += cell[selected].sum(axis=1)
        deviations[start:stop] = np.abs(samples / denominator - estimate).max(axis=1)
    return by_fit, estimate, float(np.quantile(deviations, .95, method="higher"))


def summarise_estimates(by_fit, effects, radius=None):
    output = {}
    for column, label in enumerate(MAIN_LABELS):
        effect = float(effects[column])
        row = {"estimate": effect, "effect_by_fit": dict(zip(map(str, MAIN_SEEDS), by_fit[:, column].tolist(), strict=True))}
        if radius is not None:
            row["simultaneous_95_interval"] = [effect - radius, effect + radius]
            row["lower_bound_above_ni_floor"] = effect - radius > NI_FLOOR
        output[label] = row
    return output


def grade_held_role(reference, state, latent, role, lengths, selected_rates):
    configs = config_grid(selected_rates)
    rates_by_mode = {"selected": selected_rates, "common_0p015": dict.fromkeys(ARMS, FIXED_RATE)}
    counts, panel_pins, differences, gap_labels = {}, {}, {mode: [] for mode in rates_by_mode}, []
    for seed in MAIN_SEEDS:
        panel = reference.make_panel(seed, f"{STUDY}:main:held-{role}", lengths,
                                     reference.HELD_PER_LENGTH, latent, train=False)
        panel_pins[str(seed)] = panel.digest()
        gap_labels.append(panel.gap_bin.numpy().reshape(len(lengths), reference.HELD_PER_LENGTH))
        counts[str(seed)] = {}
        fit_differences = {mode: [] for mode in rates_by_mode}
        for age in reference.AGES:
            graded = score_grid(reference, state, seed, panel, age, configs)
            fit_age = {}
            for mode, rates in rates_by_mode.items():
                arms = {arm: graded[(arm, rates[arm])] for arm in ARMS}
                fit_age[mode] = reference.safe_panel_counts(panel, arms, lengths)
                comparison = torch.stack([arms[arm].to(torch.int8) - arms["full"].to(torch.int8)
                                          for arm in ARMS[1:]], dim=1).numpy()
                fit_differences[mode].append(comparison)
            counts[str(seed)][str(age)] = fit_age
        for mode, ages in fit_differences.items():
            differences[mode].append(np.stack(ages, axis=-1).reshape(len(lengths), reference.HELD_PER_LENGTH, 2, 4))
    pooled = {str(age): {mode: {arm: sum(cell["strict_counts"][arm] for fit in counts.values()
                                         for length in fit[str(age)][mode].values() for cell in length.values())
                               for arm in ARMS} for mode in rates_by_mode} for age in reference.AGES}
    return {"lengths": list(lengths), "family_count_per_fit_and_length": reference.HELD_PER_LENGTH,
            "independent_held_inputs_sha256": panel_pins, "fit_counts_by_age_mode_length_gap": counts,
            "pooled_counts_by_age_mode": pooled}, {mode: np.stack(rows) for mode, rows in differences.items()}, np.stack(gap_labels)


def held(reference, checkpoint_root, fit_pin, selection, selection_pin, output):
    selected = open_selection(reference, selection, selection_pin)
    latent, state, lock = open_fit(reference, checkpoint_root, fit_pin, "main-fit", MAIN_SEEDS,
                                   config_grid(selected), selection_pin)
    seen, _, _ = grade_held_role(reference, state, latent, "seen", reference.TRAIN_LENGTHS, selected)
    unseen, differences, gap_labels = grade_held_role(reference, state, latent, "unseen", reference.SHIFTED_LENGTHS, selected)
    by_fit, effect, radius = paired_intervals(differences["selected"], gap_labels,
                                             draws=BOOTSTRAP_DRAWS, groups=len(reference.GAP_BINS))
    selected_summary = summarise_estimates(by_fit, effect, radius)
    fixed_counts = compact_differences(differences["common_0p015"])
    fits, lengths, families, _ = fixed_counts.shape
    fixed_denominator = lengths * families * np.array([3, 1, 3, 1])
    fixed = fixed_counts.sum(axis=(1, 2)) / fixed_denominator
    fixed_effect = fixed_counts.sum(axis=(0, 1, 2)) / (fits * fixed_denominator)
    fixed_summary = summarise_estimates(fixed, fixed_effect)
    directions = {key: bool(np.sign(selected_summary[key]["estimate"]) == np.sign(fixed_summary[key]["estimate"]))
                  for key in MAIN_LABELS}
    decisions = {arm: all(selected_summary[f"{arm}_{age}"]["lower_bound_above_ni_floor"] for age in ("early", "terminal"))
                 for arm in ("frozen", "direct")}
    return reference.write_json(output, {
        "study": STUDY, "phase": "held-aggregate", "protocol_sha256": PROTOCOL_SHA256, "implementation_sha256": code_pin(),
        "reference_runner_sha256": RUNNER_SHA256, "dev_selection_sha256": selection_pin, "main_fit_lock_sha256": fit_pin,
        "main_paired_seeds": list(MAIN_SEEDS), "ages": list(reference.AGES), "selected_rates": selected,
        "common_rate": FIXED_RATE, "seen": seen, "unseen": unseen,
        "selected_rate_simultaneous_estimates": selected_summary, "common_rate_descriptive_estimates": fixed_summary,
        "selected_and_common_rate_direction_agreement": directions, "noninferiority_at_both_budgets": decisions,
        "initial_rank_and_parity_by_fit": {seed: {k: record[k] for k in
            ("initial_factor_dictionary", "parameter_counts", "initial_stock_exact_margins_per_arm")}
            for seed, record in lock["fits"].items()},
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "pcg64_seed": BOOTSTRAP_SEED, "simultaneous_radius": radius,
                      "method": "95th percentile of max absolute paired deviations over four estimands",
                      "family_strata": "fixed fit × length × gap", "noninferiority_floor": NI_FLOOR,
                      "common_rate_descriptive_only": True},
        "scope": "matched generated inputs and labels; parameterization, adaptable parameter count and compute differ"}, 0o644)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev-fit", "dev-select", "main-fit", "held"))
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--fit-lock-sha256")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    read_pinned(args.protocol, PROTOCOL_SHA256)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reference = parent_runner(args.runner)
    if args.phase == "dev-fit":
        require(not any((args.fit_lock_sha256, args.selection, args.selection_sha256, args.output)), "Invalid dev-fit flags")
        print(fit_stage(reference, args.phase, args.checkpoints, DEV_SEEDS, config_grid(None), None))
    elif args.phase == "dev-select":
        require(args.fit_lock_sha256 and args.output and not args.output.exists()
                and not any((args.selection, args.selection_sha256)), "Dev selection needs its sealed fit and fresh output")
        print(dev_select(reference, args.checkpoints, args.fit_lock_sha256, args.output))
    elif args.phase == "main-fit":
        require(args.selection and args.selection_sha256 and not any((args.output, args.fit_lock_sha256)),
                "Main training requires an authenticated sealed selection")
        rates = open_selection(reference, args.selection, args.selection_sha256)
        print(fit_stage(reference, args.phase, args.checkpoints, MAIN_SEEDS, config_grid(rates), args.selection_sha256))
    else:
        require(args.selection and args.selection_sha256 and args.fit_lock_sha256 and args.output and not args.output.exists(),
                "Held comparison needs a sealed selection, sealed main fits and fresh output")
        print(held(reference, args.checkpoints, args.fit_lock_sha256, args.selection, args.selection_sha256, args.output))


if __name__ == "__main__":
    main()
