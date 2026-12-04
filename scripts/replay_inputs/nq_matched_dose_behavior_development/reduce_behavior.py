"""Public-safe summary from authenticated NQ matched-dose development scores.

This module performs no I/O and has no imports from the native model runtime.
Call only after checking the exact protocol, duplicate owner roster, full flat
checkpoint/job roster, score tapes and the external physical engineering gate.
"""

import math
import re

import numpy as np


PROTOCOL_SHA256 = "f7346eaa1121be2c44dda14b996a77ddf58022c08cae6cd80affebda8868e2dd"
PHYSICAL_AGGREGATE_SHA256 = "5b8d5ff027b652d23b6cef19ce48ef092a14789acdeed262e74b15f849c334a6"
SEEDS = (731201, 731211, 731221)
LINEAR, SILU = "top4-linear", "top4-silu"
STATES = ((LINEAR, 64), (LINEAR, 256), (SILU, 64), (SILU, 256))
BANDS = ("2k-4k", "4k-8k")
BANKS = ("W", "C")
HOSTS = ("removed", "sham")
DIRECTIONS = ("x", "u")
DOSES = ("low", "high")
PER_BAND = 8
DRAWS = 20_000
BOOTSTRAP_SEED = 270411
DYADIC_DENOMINATOR = 1 << 18
DOSE_RELATIVE_LIMIT = 0.075
DIRECTION_COSINE_LIMIT = 0.95
ID = re.compile("[0-9a-f]{64}")


def require(test, message):
    if not test:
        raise ValueError(message)


def exact_keys(item, keys):
    return type(item) is dict and set(item) == set(keys)


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_roster(roster):
    """Require the native engineering role order, eight from each band."""
    require(isinstance(roster, (list, tuple)) and len(roster) == 2 * PER_BAND,
            "expected every independently authenticated engineering article")
    result = []
    for i, row in enumerate(roster):
        require(exact_keys(row, ("id", "width", "native_width")), "invalid roster shape")
        article_id, width, native_width = row["id"], row["width"], row["native_width"]
        require(isinstance(article_id, str) and ID.fullmatch(article_id) is not None
                and type(width) is int and 2048 < width <= 8128
                and (width > 4096) == (i >= PER_BAND)
                and type(native_width) is int and width <= native_width <= width + 31,
                "invalid engineering identity, width or role order")
        result.append(article_id)
    require(len(set(result)) == len(result), "repeated engineering article")
    return result


def score_mean(summary):
    require(exact_keys(summary, ("mean", "first", "summed")) and
            all(finite_number(summary[key]) and summary[key] <= 0 for key in summary),
            "invalid native log-likelihood score summary")
    return float(summary["mean"])


def read_physical(data):
    require(exact_keys(data, ("target_rms", "rms_row_l2", "relative_error", "cosine_to_full_ray", "full_rms_row_l2",
                              "numerator", "denominator", "changed_rows", "rows",
                              "unchanged_rows_exact", "host_pipeline_exact")), "invalid represented-dose audit")
    target, realized, error, cosine, full = (data[key] for key in (
        "target_rms", "rms_row_l2", "relative_error", "cosine_to_full_ray", "full_rms_row_l2"))
    n, grid, changed, rows = (data[key] for key in ("numerator", "denominator", "changed_rows", "rows"))
    require(all(finite_number(value) for value in (target, realized, error, cosine, full))
            and 0. < target <= full and 0. < realized <= full
            and 0. <= error <= DOSE_RELATIVE_LIMIT
            and math.isclose(error, abs(realized - target) / target, rel_tol=1e-12, abs_tol=1e-15)
            and cosine >= DIRECTION_COSINE_LIMIT, "a represented dose missed the registered physical bounds")
    require(all(type(value) is int for value in (n, grid, changed, rows))
            and grid == DYADIC_DENOMINATOR and 0 < n <= grid and 0 < changed <= rows
            and data["unchanged_rows_exact"] is True and data["host_pipeline_exact"] is True,
            "invalid grid displacement or represented-write fidelity")
    return float(target), float(realized), float(full), n, rows


def check_controls(controls):
    counts = ("native_forwards", "passive_stock_forwards", "edited_source_forwards",
              "unhooked_stock_exact_checks", "post_block_union_self_word_checks")
    flags = ("cpu_native_crossed_words_exact", "dose_preflight_replayed_exact")
    require(exact_keys(controls, (*counts, *flags)) and all(type(controls[k]) is int for k in counts),
            "missing native execution controls")
    unhooked = controls["unhooked_stock_exact_checks"]
    require(unhooked in (0, 2) and controls["native_forwards"] == 20 + unhooked
            and controls["passive_stock_forwards"] == 2 and controls["edited_source_forwards"] == 16
            and controls["post_block_union_self_word_checks"] == 2
            and all(controls[k] is True for k in flags), "wrong native forward schedule or failed exact control")
    return unhooked > 0


def fill_case(row, article_id, stock, matched):
    require(exact_keys(row, ("id", "stock", "matched", "controls")) and row["id"] == article_id
            and type(row["controls"]) is dict, "native score row differs from the immutable engineering roster")
    canary = check_controls(row["controls"])
    require(exact_keys(row["stock"], HOSTS) and exact_keys(row["matched"], BANKS),
            "wrong stock or matched-bank keys")
    for h, host in enumerate(HOSTS):
        stock[h] = score_mean(row["stock"][host])

    targets, endpoints = [], []
    for g, bank in enumerate(BANKS):
        by_host = row["matched"][bank]
        require(exact_keys(by_host, HOSTS), "missing paired recipient hosts")
        for h, host in enumerate(HOSTS):
            by_direction = by_host[host]
            require(exact_keys(by_direction, DIRECTIONS), "missing isolated X/U directions")
            for j, direction in enumerate(DIRECTIONS):
                by_dose = by_direction[direction]
                require(exact_keys(by_dose, DOSES), "missing two prescribed physical doses")
                expected = []
                for d, dose in enumerate(DOSES):
                    cell = by_dose[dose]
                    require(exact_keys(cell, ("score", "physical")), "missing scalar score or issued physical audit")
                    matched[g, h, j, d] = score_mean(cell["score"])
                    expected.append(read_physical(cell["physical"]))
                lo, hi = expected
                require(hi[0] == 2 * lo[0] and lo[1] < hi[1] and lo[2] == hi[2] and lo[3] < hi[3]
                        and lo[4] == hi[4], "two doses do not share a ray with distinct represented movements")
                targets.append(lo[0])
                endpoints.append(lo[2])
    require(len(set(targets)) == 1, "directions, banks or hosts changed the common within-state target")
    return targets[0], min(endpoints), canary


def load_arrays(records, roster):
    case_ids = validate_roster(roster)
    require(exact_keys(records, SEEDS), "wrong archived fixed-fit roster")
    n = len(case_ids)
    widths = [row["native_width"] for row in roster]
    extrema = sorted((min(widths), max(widths)))
    fixed_extrema_cases = None
    stock = np.empty((n, len(SEEDS), len(STATES), len(HOSTS)), dtype=np.float64)
    matched = np.empty((*stock.shape[:3], len(BANKS), len(HOSTS), len(DIRECTIONS), len(DOSES)), dtype=np.float64)
    for f, seed in enumerate(SEEDS):
        by_state = records[seed]
        require(exact_keys(by_state, STATES), "wrong fixed checkpoint arm and age roster")
        targets = np.empty((n, len(STATES)))
        minimum_endpoint = np.empty((n, len(STATES)))
        for s, state in enumerate(STATES):
            rows = by_state[state]
            require(isinstance(rows, (list, tuple)) and len(rows) == n, "incomplete state score tape")
            checked = []
            for i, (row, article_id) in enumerate(zip(rows, case_ids, strict=True)):
                target, minimum, canary = fill_case(row, article_id, stock[i, f, s], matched[i, f, s])
                targets[i, s] = target
                minimum_endpoint[i, s] = minimum
                if canary:
                    checked.append(i)
            require(sorted(widths[i] for i in checked) == extrema, "missing fixed native-width extrema checks")
            if fixed_extrema_cases is None:
                fixed_extrema_cases = checked
            require(checked == fixed_extrema_cases, "width extrema canaries changed across fixed states")
        common = .375 * minimum_endpoint.min(axis=1)
        require(np.array_equal(targets, np.broadcast_to(common[:, None], targets.shape)),
                "target did not reuse the exact common article-fit dose across all four states")
    return stock, matched


def paired_draws():
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    return [rng.integers(0, PER_BAND, size=(DRAWS, PER_BAND)) for _ in BANDS]


def describe(values, draws):
    require(values.shape == (2 * PER_BAND, len(SEEDS)) and np.isfinite(values).all(),
            "invalid article × fixed-fit contrast")
    width_by_fit = np.array([block.mean(axis=0) for block in np.split(values, len(BANDS), axis=0)])
    by_fit = width_by_fit.mean(axis=0)
    by_width = width_by_fit.mean(axis=1)
    article = values.mean(axis=1)
    blocks = np.split(article, len(BANDS))
    bootstrap = .5 * blocks[0][draws[0]].mean(axis=1) + .5 * blocks[1][draws[1]].mean(axis=1)
    return {"mean": float(by_fit.mean()), "by_fit": dict(zip(map(str, SEEDS), by_fit.tolist(), strict=True)),
            "by_width": dict(zip(BANDS, by_width.tolist(), strict=True)),
            "paired_pointwise_ci95": np.quantile(bootstrap, [.025, .975], method="linear").tolist()}


def readout(at_bank, draws):
    witness, editorial = (at_bank[..., g] for g in range(len(BANKS)))
    return {"witness_transport": describe(witness, draws), "editorial_transport": describe(editorial, draws),
            "specificity": describe(witness - editorial, draws)}


def analyze(records, roster):
    """Consume exact case tapes, returning aggregate safe development statistics.

    records[seed][(arm, age)] is an immutable ordered list of case records.
    roster is a separate authenticated list of {id, width, native_width}.
    """
    stock, matched = load_arrays(records, roster)
    delta = matched - stock[:, :, :, None, :, None, None]
    # Native log posterior differences are kept within each original
    # recipient. S recipients have the opposite intervention orientation.
    transport = .5 * (delta[:, :, :, :, 0, :, :] - delta[:, :, :, :, 1, :, :])
    draws = paired_draws()
    detail = {}
    for s, (arm, age) in enumerate(STATES):
        detail[f"{arm}:{age}"] = {
            direction: {dose: readout(transport[:, :, s, :, j, d], draws) for d, dose in enumerate(DOSES)}
            for j, direction in enumerate(DIRECTIONS)}
    early_l, late_l, early_s, late_s = (transport[:, :, s] for s in range(len(STATES)))
    late = late_s - late_l
    learning = late - (early_s - early_l)
    return {
        "study": "kam-nq-matched-dose-behavior-development-statistics-v1",
        "scope": "engineering_only_no_confirmatory_gate_or_advancement",
        "protocol_sha256": PROTOCOL_SHA256, "physical_aggregate_sha256": PHYSICAL_AGGREGATE_SHA256,
        "articles": len(roster), "articles_by_width": dict.fromkeys(BANDS, PER_BAND),
        "fit_seeds": list(SEEDS), "states": [list(state) for state in STATES],
        "units": "teacher_forced_nats_per_answer_token",
        "bootstrap": {"scope": "descriptive_pointwise", "method": "paired_width_stratified_article_percentile",
                      "draws": DRAWS, "seed": BOOTSTRAP_SEED, "width_weights": dict.fromkeys(BANDS, .5)},
        "primary": {"late_u_silu_minus_linear": readout(late[:, :, :, 1, 1], draws)},
        "secondary_high_dose": {"u_learning_interaction": readout(learning[:, :, :, 1, 1], draws),
                                "late_x_silu_minus_linear_control": readout(late[:, :, :, 0, 1], draws),
                                "x_learning_interaction_control": readout(learning[:, :, :, 0, 1], draws)},
        "descriptive_low_dose": {"late_u_silu_minus_linear": readout(late[:, :, :, 1, 0], draws),
                                 "u_learning_interaction": readout(learning[:, :, :, 1, 0], draws),
                                 "late_x_silu_minus_linear_control": readout(late[:, :, :, 0, 0], draws),
                                 "x_learning_interaction_control": readout(learning[:, :, :, 0, 0], draws)},
        "by_state_direction_and_dose": detail,
    }
