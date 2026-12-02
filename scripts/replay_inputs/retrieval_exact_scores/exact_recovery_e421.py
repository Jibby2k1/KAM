"""Recover frozen E420 integer score operators from exact training margins."""
from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIME = 65_537
INT_LIMIT = 2**63 - 1
DOSES = (0, 1)
ROLES = ("within", "cross")
PINS = {
    "PROTOCOL.md": "cccee0c943a22b7747807092f083857b1c49a4fc022ed057b518ac39c3af66a6",
    "dose_design.py": "1f6251db0d71e1a1526bf74cc7d52d35e6b6289a16db97ae89a182b64e16c2cb",
    "run.py": "58b1018e6e5247bec56e2d2e64f9bb4da189afd0c538972896e1b1bf1cb3ad83",
    "e416/design.py": "a98fc6fb183c890319a28b07a3150ad566d5c80b1144f51e10ae85c0211a8ea8",
    "e416/ranking.py": "6925dae0d9c3172dde2c1ed267a5f161188036fc9d1fbc70a2071458864bc1ed",
    "FULL_SOURCE.safe.json": "a20f70da7e8e89a4ca8b4fd4e5efe1d9e9df6e20206d0e79581055ab1485d073",
    "cpu-v1/aggregate.safe.json": "934e103ff10b8038c644382eba9a55a0f4f32cdc4b527122b87b7b2a973a6055",
}
PROSPECT = "c04004e12a0add6e9df892a09d1905f48eb823adb07b9ea3d938464e99295a15"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def checked(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, f"source hash mismatch: {path.name}")
    return raw


def signed64_bound(values):
    require(values.dtype == np.int64 and values.size > 0, "expect a nonempty int64 input")
    low, high = int(values.min()), int(values.max())
    return max(abs(low), abs(high))


def matmul_exact(x, w):
    require(x.ndim == 2 and w.ndim in (1, 2) and x.shape[1] == w.shape[0],
            "matrix dimensions mismatch")
    bound = signed64_bound(x) * signed64_bound(w) * x.shape[1]
    require(bound <= INT_LIMIT, "integer product could overflow")
    return x @ w


def pivot_minor(x):
    """Find independent rows by division-free elimination over the fixed prime."""
    require(x.ndim == 2 and x.shape[0] >= x.shape[1] > 0 and x.dtype == np.int64,
            "full-column search requires a tall int64 matrix")
    work = x % PRIME
    ids = np.arange(len(work), dtype=np.int64)
    for j in range(x.shape[1]):
        active = np.flatnonzero(work[j:, j])
        require(active.size > 0, "dependent columns modulo the registered prime")
        chosen = j + int(active[0])
        work[[j, chosen]] = work[[chosen, j]]
        ids[[j, chosen]] = ids[[chosen, j]]
        tail = work[j+1:, j:]
        column = tail[:, :1].copy()
        tail[:] = (work[j, j] * tail - column * work[j, j:]) % PRIME
    return ids[:x.shape[1]]


def determinant_mod(matrix):
    """Independently check the proposed square minor by normalized row elimination."""
    require(matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1] > 0,
            "determinant requires a square minor")
    work = matrix % PRIME
    n = len(work)
    determinant = 1
    for j in range(n):
        nonzero = np.flatnonzero(work[j:, j])
        if not nonzero.size:
            return 0
        row = j + int(nonzero[0])
        if row != j:
            work[[j, row]] = work[[row, j]]
            determinant = -determinant
        value = int(work[j, j])
        determinant = determinant * value % PRIME
        current = (work[j, j:] * pow(value, -1, PRIME)) % PRIME
        tail = work[j+1:, j:]
        tail[:] = (tail - tail[:, :1] * current) % PRIME
    return determinant


def rank_certificate(x):
    require(all(PRIME % p for p in range(2, isqrt(PRIME)+1)), "modulus is not prime")
    rows = pivot_minor(x)
    determinant = determinant_mod(x[rows])
    require(determinant != 0, "pivot minor was singular modulo the registered prime")
    return rows, determinant


def solve_exact(x, rhs):
    """The binary64 candidate earns acceptance only on exact unscaled integer equations."""
    require(x.dtype == rhs.dtype == np.int64 and rhs.shape == (len(x),),
            "expect integer design and margins")
    candidate, _, _, _ = np.linalg.lstsq(x.astype(np.float64), rhs.astype(np.float64), rcond=None)
    rounded = np.rint(candidate)
    require(np.isfinite(rounded).all() and np.max(np.abs(rounded)) < 2**62,
            "rounded proposal out of range")
    weights = rounded.astype(np.int64)
    require(np.array_equal(matmul_exact(x, weights), rhs),
            "rounded real proposal failed exact integer equations")
    return weights


def fit_everywhere(source, design, dose):
    spec = design.FULL
    require(source["specification"] == asdict(spec) and source["seeds"] == list(dose.SEEDS)
            and source["doses"] == list(dose.DOSES)
            and source["any_assessment_values_or_labels_materialized"] is False
            and source["any_training_or_selection_performed"] is False
            and source["first_all_seed_full_design_rank_dose"] == 1,
            "first shared full rank, roster or input lock changed")
    require(dose.legal_layout(spec, dose.DOSES) == source["shape"], "role/source geometry drift")
    type_vector = np.arange(spec.dims) // spec.half
    diagonal = (type_vector[:, None] == type_vector).reshape(-1)
    width = spec.dims ** 2
    recovered = {}
    backgrounds = {}
    validation = {}
    for seed in dose.SEEDS:
        c = design.codebook(seed, spec)
        backgrounds[seed] = c
        pins = source["per_seed_source"][str(seed)]
        require(design.pin(c.query) == pins["query_codebook_sha256"]
                and design.pin(c.key) == pins["key_codebook_sha256"]
                and [design.pin(v) for v in c.factors] == pins["integer_teacher_factor_sha256"],
                "regenerated codebook or teacher factor lock changed")
        row = {}
        for exposure in DOSES:
            table = dose.rows(spec, exposure)
            panel = dose.exact_panel(c, table)
            design_x = panel.feature_matrix()
            fit_pin = pins["fit"][str(exposure)]
            shapes = source["shape"]["fit"][str(exposure)]
            columns = diagonal if exposure == 0 else np.ones(width, dtype=bool)
            require(design.pin(table) == shapes["ordered_case_sha256"]
                    and design.pin(design_x) == fit_pin["fit_raw_design_sha256"]
                    and len(table) == 1152
                    and not np.any(design_x[:, ~columns]), "regenerated fit design lock changed")
            active = design_x[:, columns]
            ids, determinant = rank_certificate(active)
            expected = int(columns.sum())
            require(len(ids) == expected == fit_pin["exact_real_score_design_rank"],
                    "modular rank didn't reach the frozen structural bound")
            gauge_records = {}
            for gauge in design.GAUGES:
                rhs = panel.targets(gauge)
                require(design.pin(rhs) == fit_pin["fit_integer_margin_pair_sha256"][gauge],
                        "regenerated fit RHS lock changed")
                fit = np.zeros(width, dtype=np.int64)
                fit[columns] = solve_exact(active, rhs)
                require(np.array_equal(matmul_exact(design_x, fit), rhs), "padded fit residual")
                recovered[(seed, exposure, gauge)] = fit
                gauge_records[gauge] = {"exact_fit_equations": len(rhs), "weight_pin_sha256": design.pin(fit)}
            row[str(exposure)] = {
                "active_columns": expected,
                "square_minor_rows_sha256": design.pin(ids),
                "square_minor_determinant_mod_prime": determinant,
                "recovered": gauge_records,
            }
        validation[seed] = row
    require(len(recovered) == 20, "incomplete registered fit seal")
    return backgrounds, recovered, diagonal, validation


def tally(prediction, mirrored_prediction, gold, query, denominator):
    """Unscaled integer signs implement the frozen normalized strict decision exactly."""
    require(prediction.shape == mirrored_prediction.shape == gold.shape == query.shape
            and len(query) == 576,
            "incomplete held count")
    threshold_floor = denominator // 10**9
    active = np.abs(prediction) > threshold_floor
    correct = active & (np.sign(prediction) == np.sign(gold))
    mirror = (np.sign(mirrored_prediction) == -np.sign(gold)) & (np.abs(mirrored_prediction) > threshold_floor)
    require(np.array_equal(mirrored_prediction, -prediction) and np.array_equal(correct, mirror),
            "mirrored held direction mismatch")
    require(np.array_equal(np.bincount(query), np.full(96, 6)), "complete-query geometry")
    complete = np.bincount(query[correct], minlength=96) == 6
    delta_bound = signed64_bound(prediction) + signed64_bound(gold)
    require(delta_bound <= INT_LIMIT, "exact difference could overflow")
    difference = prediction - gold
    return {
        "pairs": len(query), "mirrored_presentations": 2 * len(query),
        "query_groups": len(complete), "strict_complete_queries": int(complete.sum()),
        "strict_both_order_correct_pairs": int(correct.sum()),
        "strict_threshold_tie_pairs": int((~active).sum()),
        "exact_zero_score_pairs": int((prediction == 0).sum()),
        "exact_margin_equal_pairs": int((difference == 0).sum()),
        "max_abs_integer_margin_error": signed64_bound(difference),
        "min_abs_integer_teacher_margin": int(np.abs(gold).min()),
    }


def main_audit(root, output):
    source_bytes = {filename: checked(root / filename, pin) for filename, pin in PINS.items()}
    source = json.loads(source_bytes["FULL_SOURCE.safe.json"])
    original = json.loads(source_bytes["cpu-v1/aggregate.safe.json"])
    require(original["source_sha256"] == PINS["FULL_SOURCE.safe.json"]
            and original["first_all_seed_full_design_rank_dose"] == 1
            and original["paired_seed_count"] == 5, "wrong E420 sign-only aggregate")
    require(digest((HERE / "PROSPECTIVE_E421.md").read_bytes()) == PROSPECT, "E421 prospect changed")
    sys.path.insert(0, str(root / "e416"))
    sys.path.insert(0, str(root))
    import design
    import dose_design
    require(Path(design.__file__).resolve() == root / "e416/design.py"
            and Path(dose_design.__file__).resolve() == root/"dose_design.py", "wrong parent import")
    c_books, fits, diag, fits_safe = fit_everywhere(source, design, dose_design)
    preread = {"study": "kam-e421-exact-training-margins-v1", "protocol_sha256": PROSPECT,
               "exact_E420_parent_pins": PINS, "fit_stage": fits_safe,
               "scalar_observation_values_available_during_fit": True,
               "held_panel_materialized_before_fit_seal": False, "fit_cells": len(fits)}
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    prebytes = encode(preread)
    with (output / "fit-seal.safe.json").open("xb") as f:
        f.write(prebytes)

    scale = design.FEATURE_SCALE**2 * design.FACTOR_SCALE**2
    d = design.FULL.dims
    orientation = np.where(np.arange(d) < d//2, 1, -1).astype(np.int64)
    gauge_multiplier = np.multiply.outer(orientation, orientation).reshape(-1)
    outcomes = {}
    contrasts = {}
    for seed in dose_design.SEEDS:
        c = c_books[seed]
        f, g = c.factors
        # Teacher coefficients are consulted only after all fits seal. Check with separate Python int loops.
        truth = np.asarray([sum(int(a)*int(b) for a, b in zip(ff, gg)) for ff in f for gg in g], dtype=np.int64)
        require(np.array_equal(truth, matmul_exact(f, g.T).reshape(-1)), "teacher matrix orientation")
        x0 = dose_design.exact_panel(c, dose_design.rows(design.FULL, 0))
        x0_matrix = x0.feature_matrix()
        flipped = fits[(seed, 1, "half_flip")]
        straight = fits[(seed, 1, "canonical")]
        observed = fits[(seed, 0, "canonical")]
        require(np.array_equal(straight, truth)
                and np.array_equal(flipped, gauge_multiplier * truth)
                and np.array_equal(observed, fits[(seed, 0, "half_flip")])
                and np.array_equal(observed, np.where(diag, truth, 0)),
                "exact fit differs from authenticated teacher or unique diagonal projection")
        require(np.array_equal(matmul_exact(x0_matrix, straight), x0.raw_delta)
                and np.array_equal(matmul_exact(x0_matrix, flipped), x0.raw_delta),
                "two opposite held truths do not match common blocked training observations")
        per_role = {}
        for role in ROLES:
            panel = design.panel(c, role)
            table_pin = source["shape"]["roles"][role]["ordered_case_sha256"]
            require(design.pin(panel.cases) == table_pin and len(panel.query) == 576,
                    "held role departed from frozen order")
            x = panel.feature_matrix()
            require(signed64_bound(panel.left) + signed64_bound(panel.right) <= INT_LIMIT,
                    "mirror difference could overflow")
            mirrored_key_delta = panel.right - panel.left
            require(signed64_bound(panel.query) * signed64_bound(mirrored_key_delta) <= INT_LIMIT,
                    "mirror outer product could overflow")
            mirror = (panel.query[:, :, None] * mirrored_key_delta[:, None, :]).reshape(x.shape)
            require(np.array_equal(mirror, -x), "candidate reversal geometry")
            independently = np.asarray([
                sum(int(w)*int(v) for w, v in zip(straight, vector))
                for vector in x
            ], dtype=np.int64)
            require(np.array_equal(independently, panel.targets("canonical")),
                    "held independently checked integer margins differ")
            # Explicitly check each recovered solution on the opposite gauge as well.
            pair_values = {gauge: matmul_exact(x, fits[(seed, 1, gauge)]) for gauge in design.GAUGES}
            per_role[role] = (
                np.array_equal(pair_values["canonical"], -pair_values["half_flip"]),
                int(np.count_nonzero(pair_values["canonical"])),
            )
            require((per_role[role] == (True, 576)) if role == "cross" else
                    np.array_equal(pair_values["canonical"], pair_values["half_flip"]),
                    "expected same-block invariance and cross polarity failed")
            for exposure in DOSES:
                for gauge in design.GAUGES:
                    weights = fits[(seed, exposure, gauge)]
                    pred, mirrored = matmul_exact(x, weights), matmul_exact(mirror, weights)
                    row = tally(pred, mirrored, panel.targets(gauge), panel.group, scale)
                    exact = exposure == 1 or role == "within"
                    require(row["exact_margin_equal_pairs"] == (576 if exact else 0)
                            and row["strict_both_order_correct_pairs"] == (576 if exact else 0)
                            and row["strict_complete_queries"] == (96 if exact else 0)
                            and row["exact_zero_score_pairs"] == (0 if exact else 576),
                            "registered exact held score or blocked zero gate failed")
                    outcomes.setdefault(str(seed), {}).setdefault(str(exposure), {}).setdefault(gauge, {})[role] = row
        # Teacher products have rank at most three. The diagonal completion is a
        # direct sum of two rank-at-most-three restrictions.
        matrix_ranks = {
            "dose_one_canonical": design.modular_rank(straight.reshape(d, d)),
            "dose_one_half_flip": design.modular_rank(flipped.reshape(d, d)),
            "dose_zero_minimum_norm_projection": design.modular_rank(observed.reshape(d, d)),
        }
        rank_upper = {"dose_one_canonical": 3, "dose_one_half_flip": 3,
                      "dose_zero_minimum_norm_projection": 6}
        require(all(lower <= rank_upper[name] for name, lower in matrix_ranks.items()),
                "matrix rank lower bound exceeds its factor upper bound")
        exact_ranks = {name: lower if lower == rank_upper[name] else None
                       for name, lower in matrix_ranks.items()}
        contrasts[str(seed)] = {
            "exact_score_matrix_ranks": exact_ranks,
            "dose_one_two_gauges_are_exact_dose_zero_completions": True,
            "dose_zero_pure_diagonal_identical_across_gauges": True,
            "cross_pairs_with_reversed_strict_held_margins_in_two_completions": per_role["cross"][1],
        }
    require((output / "fit-seal.safe.json").read_bytes() == prebytes, "fit seal changed")
    combined = {}
    keys = ("pairs", "mirrored_presentations", "query_groups", "strict_complete_queries",
            "strict_both_order_correct_pairs", "strict_threshold_tie_pairs",
            "exact_zero_score_pairs", "exact_margin_equal_pairs")
    for exposure in DOSES:
        combined[str(exposure)] = {}
        for role in ROLES:
            observations = [outcomes[str(seed)][str(exposure)][gauge][role]
                            for seed in dose_design.SEEDS for gauge in design.GAUGES]
            combined[str(exposure)][role] = {
                **{key: sum(row[key] for row in observations) for key in keys},
                "max_abs_integer_margin_error": max(row["max_abs_integer_margin_error"] for row in observations),
                "min_abs_integer_teacher_margin": min(row["min_abs_integer_teacher_margin"] for row in observations),
            }
    original_summary = {str(dose): {role: {
        method: {measure: original["curves"][role][method]["doses"][str(dose)][measure]
                 for measure in ("strict_both_orders", "complete_query")}
        for method in ("factorized", "full")
    } for role in ROLES} for dose in DOSES}
    aggregate = {
        "study": preread["study"], "protocol_sha256": PROSPECT, "fit_seal_sha256": digest(prebytes),
        "frozen_E420_source_sha256": PINS["FULL_SOURCE.safe.json"],
        "frozen_E420_sign_only_aggregate_sha256": PINS["cpu-v1/aggregate.safe.json"],
        "fixed_prime": PRIME, "integer_margin_denominator": scale, "fit_cells": len(fits),
        "per_seed_exact_score_gauge_controls": contrasts, "held_exact_margin_census": combined,
        "per_seed_exposure_and_gauge": outcomes, "sign_only_E420_context": original_summary,
        "full_solution_uses_richer_training_observations": True,
        "matched_binary_learner_or_held_split_replication": False,
        "original_E420_fit_states_opened": 0, "new_training_arrays_exported": 0,
    }
    with (output / "aggregate.safe.json").open("xb") as f:
        f.write(encode(aggregate))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--e420", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    main_audit(args.e420.resolve(), args.output.resolve())
