"""CPU-only operator diagnostics for the frozen live-token training archive."""

import argparse
from hashlib import sha256
import gzip
import json
import math
import os
from pathlib import Path
from statistics import fmean, median

import torch


PROTOCOL = "kam-live-token-operator-trajectory-v1"
ARCHIVE_SHA256 = "baf87f157725def78043a88f993e9ab96c8d9b68ecf4980027ba60116c2a85bf"
SEEDS = (731201, 731211, 731221)
ARMS = ("soft-linear", "soft-silu", "top4-linear", "top4-silu")
AGES = (64, 128, 192, 256)
LAYERS = (7, 15, 23, 31)
HEADS, WIDTH, ADAPTER_RANK = 4, 64, 16
OUTER_WIDTH = 4096
PROBE_SEED, PROBE_COUNT = 281469, 256
FACTOR_SHAPES = {
    "down": (WIDTH, OUTER_WIDTH),
    "up": (OUTER_WIDTH, WIDTH),
    "qkv": (3 * WIDTH, WIDTH),
    "out": (WIDTH, WIDTH),
    "query_in": (ADAPTER_RANK, WIDTH),
    "query_out": (WIDTH, ADAPTER_RANK),
}
PARAMETER_COUNT = len(LAYERS) * sum(math.prod(shape) for shape in FACTOR_SHAPES.values())
COORDINATE_METRICS = (
    "ov_relative_to_64", "q_odd_relative_update", "q_even_delta_rms",
    "q_branch_relative_update", "q_even_rms", "q_even_branch_energy_fraction",
)
HELD_METRICS = ("pg19_nll_change_from_64", "hotpot_strict_change_from_64")


def digest(path):
    with path.open("rb") as source:
        value = sha256()
        for block in iter(lambda: source.read(1 << 20), b""):
            value.update(block)
        return value.hexdigest()


def norm(value):
    return float(torch.linalg.vector_norm(value))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def verify_eval(record):
    books, retrieval = record["pg19"], record["retrieval"]
    if len(books) != 24 or len({row["id"] for row in books}) != 24 or any(len(row["nll"]) != 8 for row in books):
        raise ValueError("expected the original 24 equal-weight PG-19 books and eight windows")
    values = [value for book in books for value in book["nll"]]
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError("nonfinite PG-19 scores")
    if len(retrieval) != 384:
        raise ValueError("expected both HotpotQA orders of the original 192 questions")
    wins, ids = [], set()
    for first, second in zip(retrieval[::2], retrieval[1::2], strict=True):
        if (first["id"] != second["id"] or first["id"] in ids or first["cohort"] != second["cohort"]
                or (first["expected"], second["expected"]) != (0, 1)):
            raise ValueError("held-out questions must have both original mirrored orders")
        ids.add(first["id"])
        for row in (first, second):
            margin = row["margin"]
            if (not math.isfinite(margin) or type(row["correct"]) is not bool
                    or row["correct"] != (margin != 0 and int(margin > 0) == row["expected"])):
                raise ValueError("the archived choice does not reproduce from the held margin")
        wins.append(first["correct"] and second["correct"])
    result = {"pg19_nll": fmean(values), "hotpot_strict_count": sum(wins), "hotpot_questions": len(wins),
              "hotpot_strict": fmean(wins)}
    roster = (tuple(row["id"] for row in books),
              tuple((row["id"], row["cohort"], row["expected"]) for row in retrieval))
    return result, roster


def load_archive(path):
    stamp = digest(path)
    if stamp != ARCHIVE_SHA256:
        raise ValueError("the compressed outcome archive does not match its frozen SHA256")
    with gzip.open(path, "rt") as handle:
        archive = json.load(handle)
    reference, roster = verify_eval(archive["eval-0-pretrained"]["checkpoints"]["0"])
    expected_names = {f"{mode}-{seed}-{arm}" for seed in SEEDS for arm in ARMS for mode in ("train", "eval")}
    if set(archive) != expected_names | {"eval-0-pretrained"}:
        raise ValueError("the entire registered twelve-fit outcome archive is required")
    fits = []
    for seed in SEEDS:
        shared = None
        for arm in ARMS:
            name = f"{seed}-{arm}"
            train, scores = (archive[f"{tag}-{name}"] for tag in ("train", "eval"))
            identity = train["identity"]
            if ((identity["seed"], identity["arm"], tuple(identity["layers"]), identity["parameters"])
                    != (seed, arm, LAYERS, PARAMETER_COUNT)
                    or any(scores[key] != identity[key] for key in ("seed", "arm", "model", "revision", "gpu"))):
                raise ValueError("fit and held outcomes disagree about the frozen adapter")
            common = {key: val for key, val in identity.items() if key != "arm"}
            if shared is not None and shared != common:
                raise ValueError("paired fits lost their common initialization or training exposure")
            shared = common
            history = train["history"]
            if tuple(row["step"] for row in history) != AGES or set(scores["checkpoints"]) != set(map(str, AGES)):
                raise ValueError("each fit must bind the full frozen checkpoint trajectory")
            checkpoints = []
            for row in history:
                step, pin = row["step"], row["adapter_sha256"]
                checked = scores["checkpoints"][str(step)]
                if checked["adapter_sha256"] != pin or len(pin) != 64 or any(c not in "0123456789abcdef" for c in pin):
                    raise ValueError("the training and evaluation checkpoint hashes differ")
                measured, seen = verify_eval(checked)
                if seen != roster:
                    raise ValueError("held books or ordered questions changed across checkpoints")
                timing = {key: row[key] for key in ("train_seconds", "train_ce", "train_kl")}
                if not all(math.isfinite(value) for value in timing.values()):
                    raise ValueError("nonfinite training receipt")
                checkpoints.append({"step": step, "checkpoint_sha256": pin, **timing, **measured})
            fits.append({"seed": seed, "arm": arm, "name": name, "identity": identity, "ages": checkpoints})
    return stamp, reference, fits


def load_state(directory, fit, age):
    path = directory / f"adapter-{fit['name']}-{age['step']}.pt"
    if digest(path) != age["checkpoint_sha256"]:
        raise ValueError(f"frozen checkpoint hash mismatch for {path.name}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["step"] != age["step"]
            or json.dumps(saved["identity"], sort_keys=True) != json.dumps(fit["identity"], sort_keys=True)):
        raise ValueError(f"frozen checkpoint identity mismatch for {path.name}")
    state = saved["adapter"]
    expected = {f"{slot}.{name}.weight": shape for slot in range(len(LAYERS))
                for name, shape in FACTOR_SHAPES.items()}
    if set(state) != set(expected):
        raise ValueError("frozen checkpoint has unexpected parameters")
    for name, shape in expected.items():
        value = state[name]
        if (not torch.is_tensor(value) or tuple(value.shape) != shape or not value.is_floating_point()
                or not bool(torch.isfinite(value).all())):
            raise ValueError(f"invalid frozen factor {name}")
    return state


def layer_factors(state, slot):
    return {name: state[f"{slot}.{name}.weight"].double() for name in FACTOR_SHAPES}


def factored_norm(left, right):
    """Outer orthonormal factors preserve Frobenius norm in an inner QR core."""
    _, left_core = torch.linalg.qr(left, mode="reduced")
    _, right_core = torch.linalg.qr(right.T, mode="reduced")
    return norm(left_core @ right_core.T)


def ov_factorization(factors):
    down, up, out, qkv = (factors[name] for name in ("down", "up", "out", "qkv"))
    value = qkv.chunk(3, dim=0)[2]
    left, right = up @ out, value @ down
    return list(zip(left.chunk(HEADS, dim=1), right.chunk(HEADS, dim=0), strict=True))


def ov_update(current, before):
    left, right = current
    old_left, old_right = before
    current_norm, baseline_norm = factored_norm(left, right), factored_norm(old_left, old_right)
    # Compress the signed difference itself to avoid subtracting nearly equal
    # squared norms to obtain the displacement.
    if torch.equal(left, old_left) and torch.equal(right, old_right):
        change = 0.0
    else:
        change = factored_norm(torch.cat((left, -old_left), dim=1), torch.cat((right, old_right), dim=0))
    cosine = ratio((baseline_norm**2 + current_norm**2 - change**2) / 2, baseline_norm * current_norm)
    return {"ov_frobenius": current_norm, "ov_update_frobenius": change,
            "ov_relative_to_64": ratio(change, baseline_norm),
            "ov_cosine_to_64": None if cosine is None else min(1.0, max(-1.0, cosine))}


def query_parts(factors, panel, silu):
    argument = panel @ factors["query_in"].T
    qout = factors["query_out"].T
    branch_odd = (argument / 2 if silu else argument) @ qout
    branch_even = (argument * torch.tanh(argument / 2) / 2) @ qout if silu else torch.zeros_like(branch_odd)
    base = panel @ factors["qkv"].chunk(3, dim=0)[0].T
    return branch_odd, branch_even, base


def query_update(current, before, head):
    odd, even, base = [matrix.chunk(HEADS, dim=1)[head] for matrix in current]
    old_odd, old_even, _ = [matrix.chunk(HEADS, dim=1)[head] for matrix in before]
    size = math.sqrt(odd.numel())
    odd_norm, even_norm = norm(odd), norm(even)
    odd_delta, even_delta = norm(odd - old_odd), norm(even - old_even)
    previous_norm = math.hypot(norm(old_odd), norm(old_even))
    return {
        "q_odd_rms": odd_norm / size,
        "q_even_rms": even_norm / size,
        "q_even_delta_rms": even_delta / size,
        "q_even_branch_energy_fraction": ratio(even_norm**2, odd_norm**2 + even_norm**2),
        "q_even_to_total_odd": ratio(even_norm, norm(base + odd)),
        "q_odd_relative_update": ratio(odd_delta, norm(old_odd)),
        "q_branch_relative_update": ratio(math.hypot(odd_delta, even_delta), previous_norm),
    }


def mean_present(values):
    values = [value for value in values if value is not None]
    return fmean(values) if values else None


def describe_head_rows(rows):
    return {name: mean_present(row[name] for row in rows) for name in COORDINATE_METRICS}


def score_fits(directory, fittings):
    import struct

    baselines = [load_state(directory, fit, fit["ages"][0]) for fit in fittings]
    # E||W_down X||^2=||W_down||_F^2 for E[XX^T]=I. This sets a
    # common adapter-axis radius without treating the proxy as native data.
    down_norms = [norm(state[f"{slot}.down.weight"].double())
                  for state in baselines for slot in range(len(LAYERS))]
    radius = median(down_norms)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("the step-64 scale proxy is degenerate")
    generator = torch.Generator(device="cpu").manual_seed(PROBE_SEED)
    panel = torch.randn(PROBE_COUNT, WIDTH, dtype=torch.float64, generator=generator)
    panel = radius * panel / panel.norm(dim=1, keepdim=True)
    panel_words = struct.pack(f"<{panel.numel()}d", *panel.flatten().tolist())
    settings = {
        "coordinates": "fixed synthetic isotropic directions in 64 adapter coordinates",
        "native_hidden_states_used": False, "seed": PROBE_SEED, "directions": PROBE_COUNT,
        "radius_l2": radius, "radius_coordinate_rms": radius / math.sqrt(WIDTH),
        "radius_rule": "median step-64 down-map Frobenius norm over all 48 fit-layer positions",
        "radius_reference_norm_minmax": [min(down_norms), max(down_norms)],
        "normalized_panel_binary64_sha256": sha256(panel_words).hexdigest(),
    }
    all_fits = []
    for fit, before in zip(fittings, baselines, strict=True):
        silu = fit["arm"].endswith("silu")
        first = fit["ages"][0]
        before_factors = [layer_factors(before, slot) for slot in range(len(LAYERS))]
        before_parts = [query_parts(factors, panel, silu) for factors in before_factors]
        before_ov = [ov_factorization(factors) for factors in before_factors]
        ages = []
        for age in fit["ages"]:
            step = age["step"]
            state = before if step == AGES[0] else load_state(directory, fit, age)
            layers, all_heads = [], []
            for slot, layer in enumerate(LAYERS):
                factors = before_factors[slot] if step == AGES[0] else layer_factors(state, slot)
                parts = before_parts[slot] if step == AGES[0] else query_parts(factors, panel, silu)
                ov = before_ov[slot] if step == AGES[0] else ov_factorization(factors)
                heads = [{"head": head, **ov_update(ov[head], before_ov[slot][head]),
                          **query_update(parts, before_parts[slot], head)} for head in range(HEADS)]
                factor_relative = {name: ratio(norm(matrix - before_factors[slot][name]),
                                               norm(before_factors[slot][name]))
                                   for name, matrix in factors.items()}
                layers.append({"layer": layer, "heads": heads, "stored_factor_relative_update": factor_relative})
                all_heads.extend(heads)
            metrics = describe_head_rows(all_heads)
            metrics["pg19_nll_change_from_64"] = age["pg19_nll"] - first["pg19_nll"]
            metrics["hotpot_strict_change_from_64"] = age["hotpot_strict"] - first["hotpot_strict"]
            ages.append(age | {"layers": layers, "means": metrics})
        all_fits.append({"seed": fit["seed"], "arm": fit["arm"], "ages": ages})
    return settings, all_fits


def spearman(left, right):
    pairs = [(a, b) for a, b in zip(left, right, strict=True) if a is not None and b is not None]
    if len(pairs) < 2:
        return None

    def centered(values):
        ranks = [sum(z < value for z in values) + (sum(z == value for z in values) - 1) / 2 for value in values]
        mean = fmean(ranks)
        return [value - mean for value in ranks]

    a, b = (centered(part) for part in zip(*pairs, strict=True))
    covariance = sum(x * y for x, y in zip(a, b, strict=True))
    denominator = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return ratio(covariance, denominator)


def summarize(fits):
    fit_index = {(fit["seed"], fit["arm"]): fit["ages"] for fit in fits}
    by_age, matched = {}, {}
    for index, step in enumerate(AGES):
        by_age[str(step)] = {}
        for arm in ARMS:
            rows = [fit_index[seed, arm][index] for seed in SEEDS]
            by_age[str(step)][arm] = {
                "pg19_nll": fmean(row["pg19_nll"] for row in rows),
                "hotpot_strict": fmean(row["hotpot_strict"] for row in rows),
                **{name: mean_present(row["means"][name] for row in rows)
                   for name in (*COORDINATE_METRICS, *HELD_METRICS)},
            }
        matched[str(step)] = {}
        for route in ("soft", "top4"):
            left, right = route + "-linear", route + "-silu"
            metrics = {}
            for name in (*COORDINATE_METRICS, "pg19_nll", "hotpot_strict"):
                def read(arm, seed):
                    row = fit_index[seed, arm][index]
                    return row[name] if name in row else row["means"][name]

                pairs = [(read(right, seed), read(left, seed)) for seed in SEEDS]
                differences = [a - b if a is not None and b is not None else None for a, b in pairs]
                metrics[name] = {"mean": mean_present(differences), "by_seed": differences}
            matched[str(step)][route] = metrics
    relationships = {}
    comparison_pairs = (("q_even_delta_rms", "ov_relative_to_64"),
                        *((name, target) for name in ("q_even_delta_rms", "q_branch_relative_update", "ov_relative_to_64")
                          for target in HELD_METRICS))
    for left, right in comparison_pairs:
        values = []
        for fit in fits:
            series = [[age["means"][metric] for age in fit["ages"]] for metric in (left, right)]
            values.append({"seed": fit["seed"], "arm": fit["arm"], "spearman": spearman(*series)})
        relationships[f"{left}__vs__{right}"] = values
    return {"age_by_arm": by_age, "silu_minus_linear_within_route_and_age": matched,
            "within_fit_rank_agreement_four_ages": relationships}


def self_test():
    from torch.nn.functional import silu

    generator = torch.Generator().manual_seed(8912)

    def random(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    first, second = (random(31, 7), random(7, 27)), (random(31, 7), random(7, 27))
    dense0, dense1 = first[0] @ first[1], second[0] @ second[1]
    update = ov_update(second, first)
    assert math.isclose(update["ov_frobenius"], norm(dense1), rel_tol=1e-12)
    assert math.isclose(update["ov_relative_to_64"], norm(dense1 - dense0) / norm(dense0), rel_tol=1e-12)
    assert ov_update(first, first)["ov_relative_to_64"] == 0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1
    assert spearman([0, 0, 0, 0], [4, 3, 2, 1]) is None
    state = {"query_in": random(16, 64), "query_out": random(64, 16), "qkv": random(192, 64)}
    panel = random(20, 64)
    acts = panel @ state["query_in"].T
    odd, even, _ = query_parts(state, panel, True)
    torch.testing.assert_close(odd + even, silu(acts) @ state["query_out"].T, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(-odd + even, silu(-acts) @ state["query_out"].T, rtol=1e-13, atol=1e-13)
    odd, even, _ = query_parts(state, panel, False)
    assert not bool(even.any())
    torch.testing.assert_close(odd, acts @ state["query_out"].T, rtol=0, atol=0)
    print("Dense-versus-skinny OV, signed age updates, SiLU odd/even and probe agreement tests passed.")


@torch.inference_mode()
def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="directory containing the 48 archived adapter checkpoints")
    parser.add_argument("--archive", type=Path, help="pinned outcomes.json.gz")
    parser.add_argument("--out", type=Path, help="new aggregate-only JSON destination")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.self_test:
        self_test()
        return
    if args.work is None or args.archive is None or args.out is None:
        parser.error("supply --work, --archive and --out")
    if args.out.exists() or args.out.is_symlink():
        raise ValueError("trajectory receipt already exists")
    stamp, baseline, fittings = load_archive(args.archive)
    settings, fits = score_fits(args.work, fittings)
    report = {
        "protocol": PROTOCOL, "outcomes_archive_sha256": stamp, "torch": str(torch.__version__),
        "weight_arithmetic": "CPU FP64 applied to represented checkpoint words; skinny QR, no interval certification",
        "fit_seeds": list(SEEDS), "arms": list(ARMS), "ages": list(AGES), "base_step": AGES[0],
        "operator_scope": "per-head V/OV map from outer RMS-normalized coordinates with attention weights omitted",
        "head_alignment": "same layer and head slot within one fit; no alignment across independent fits",
        "scope": "synthetic adapter-coordinate query probe and descriptive age associations on prior held outcomes; "
                 "no inference of causal routing, native activation parity, or generalization beyond the frozen tests",
        "probe": settings, "untouched_held": baseline, "fits": fits,
        **summarize(fits),
    }
    with args.out.open("x") as handle:
        json.dump(report, handle, allow_nan=False, sort_keys=True, separators=(",", ":"))
        handle.write("\n")


if __name__ == "__main__":
    main()
