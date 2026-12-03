"""Exact E663 decode, midpoint statistics and common stratified bootstrap."""

from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np

import grade_base_e654 as base


need = base.need
ROLES, FLOORS = base.ROLES, base.FLOOR
LAYOUTS, QUERIES = base.LAYOUTS, base.QUERIES
DOSES = ("1/4", "1/2", "3/4", "1")
ARMS = ("baseline", *(f"{band}-{dose}" for band in LAYOUTS
                      for dose in ("quarter", "half", "three-quarters", "unit")))
DRAWS, SEED = 65_536, 663_109
LOW_Q = Fraction(1, 180)
DESC = Fraction(1, 40), Fraction(39, 40)
BOUND = ("A(1)", "W", "-W", "1/4+W", "1/4-W", "J", "-J", "1/4+J", "1/4-J")
MAX_DEPTH, MAX_SUPPORTS = 254, 5472
TAIL = (2, 2, 2, 2)  # mirror, query, world, ascending menu-token ID


def compact_schema(role, supports):
    n = ROLES[role]
    array = {"raw_words": {"dtype": "<u2",
                           "shape": [1 if role == "commissioning" else 9, n, 2, *TAIL]}}
    if role == "commissioning":
        need(supports == 0, "commissioning-stock-only-array-set")
    else:
        need(type(supports) is int and 2*n <= supports <= MAX_SUPPORTS, "global-support-bound")
        array.update({
            "weighted_words": {"dtype": "<u2", "shape": [supports, *TAIL]},
            "support_indptr": {"dtype": "<i8", "shape": [2*n + 1]},
            "denominator_exponent": {"dtype": "<u2", "shape": [2*n]},
            "basis_membership": {"dtype": "|u1", "shape": [supports, 32]},
        })
    return array


def finite_words(words):
    return words.dtype.str == "<u2" and not np.any(((words >> 7) & 255) == 255)


def basis_numerators(block, exponent):
    """Independent decoder for basis union and positive dyadic weights."""
    need(type(exponent) is int and 0 <= exponent <= MAX_DEPTH and len(block.shape) == 2
         and block.shape[1] == 32 and block.dtype.str == "|u1"
         and 1 <= len(block) <= exponent + 1, "basis-shape-count-and-exponent")
    permitted = (1 << (exponent + 1)) - 1
    positions = 0
    previous = -1
    numerators = []
    for row in block:
        active = int.from_bytes(row.tobytes(), "little")
        need(0 < active <= permitted and not (active & positions), "nonempty-disjoint-contained-basis")
        first = (active & -active).bit_length() - 1
        need(previous < first, "canonical-first-generating-basis-order")
        previous = first
        positions |= active
        # The carry is one numerator and every other active index i is 2^(b-i).
        count = int(bool(active & 1))
        active >>= 1
        for i in range(1, exponent + 1):
            if active & 1:
                count += 1 << (exponent - i)
            active >>= 1
        numerators.append(count)
    need(positions == permitted and sum(numerators) == 1 << exponent,
         "complete-positive-normalized-basis")
    return tuple(numerators)


def validate_packet(role, packet, supports):
    schema = compact_schema(role, supports)
    need(list(packet) == list(schema) and all(
        type(packet[k]) is np.ndarray and packet[k].dtype.str == meta["dtype"]
        and list(packet[k].shape) == meta["shape"] for k, meta in schema.items()
    ), "canonical-complete-physical-array-schema")
    need(finite_words(packet["raw_words"]), "finite-raw-bf16-words")
    if role == "commissioning":
        return (), {}
    need(finite_words(packet["weighted_words"]), "finite-weighted-bf16-words")
    ptr = tuple(map(int, packet["support_indptr"]))
    exponents = tuple(map(int, packet["denominator_exponent"]))
    need(ptr[0] == 0 and ptr[-1] == supports and all(0 <= a < b <= supports
         for a, b in zip(ptr[:-1], ptr[1:], strict=True)), "strict-contiguous-covering-support-csr")
    blocks = tuple(zip(ptr[:-1], ptr[1:], exponents, strict=True))
    numerators = tuple(basis_numerators(packet["basis_membership"][a:b], e) for a, b, e in blocks)
    roster = {
        "complete_layouts": 2 * ROLES[role],
        "unmerged_states": sum(e + 1 for e in exponents),
        "merged_states": supports,
        "denominator_exponent_histogram": dict(Counter(map(str, exponents))),
        "merged_support_histogram": dict(Counter(str(b - a) for a, b, _ in blocks)),
    }
    return tuple((a, b, e, weights) for (a, b, e), weights in zip(blocks, numerators, strict=True)), roster


def decode_integer(word):
    e, fraction = (word >> 7) & 255, word & 127
    need(0 <= word <= 65535 and e < 255, "finite-canonical-bf16")
    unit = ((128 + fraction) << (e - 1)) if e else fraction
    return -unit if word & 32768 else unit


def decode_words(values):
    return np.array([decode_integer(int(x)) for x in values.flat], dtype=object).reshape(values.shape)


def aligned_margins(packet, plans, target):
    """Store all orientation-adjusted first moments at one common dyadic denominator."""
    signs = np.where(target == 0, 1, -1)
    raw = decode_words(packet["raw_words"])
    no_label = raw[..., 0] - raw[..., 1]
    if not plans:
        return no_label * signs, None, 1 << 133, None
    depth = max(e for _, _, e, _ in plans)
    raw_scale = 1 << depth
    merged = decode_words(packet["weighted_words"])
    merged = merged[..., 0] - merged[..., 1]
    weighted = np.empty(target.shape, dtype=object)
    variances = np.empty(target.shape, dtype=object)
    for flat, (lo, hi, exponent, weights) in enumerate(plans):
        f, band = divmod(flat, 2)
        weights = np.array(weights, dtype=object).reshape(-1, 1, 1, 1)
        raw_rows = merged[lo:hi]
        first = (weights * raw_rows).sum(axis=0, dtype=object)
        second = (weights * (raw_rows * raw_rows)).sum(axis=0, dtype=object)
        variance_numerator = (second << exponent) - first * first
        need(np.all(variance_numerator >= 0), "exact-nonnegative-within-stencil-variance")
        converted = variance_numerator << (2 * (depth - exponent))
        variances[f, band] = converted
        weighted[f, band] = (first << (depth - exponent)) * signs[f, band]
    return no_label * signs * raw_scale, weighted, 1 << (133 + depth), variances


def strict_views(values):
    axes_folded = values.reshape(values.shape[0], -1)
    views = int(values.size)
    return {
        "views": views,
        "correct_views": int(np.count_nonzero(values > 0)),
        "donor_following_views": int(np.count_nonzero(values < 0)),
        "tie_views": int(np.count_nonzero(values == 0)),
        "world_pairs": views // 2,
        "both_worlds_donor_following": int(np.count_nonzero((values < 0).all(axis=-1))),
        "strict_correct_families_all_views": int(np.count_nonzero((axes_folded > 0).all(axis=1))),
        "strict_donor_following_families_all_views": int(np.count_nonzero((axes_folded < 0).all(axis=1))),
    }


def layouts_by_occupancy(raw):
    edits = raw[1:].reshape(2, 4, *raw.shape[1:])
    # Output dose, family, absolute band, mirror, query, world.
    return tuple(np.stack([edits[b, :, :, b ^ occ] for b in range(2)], axis=2)
                 for occ in range(2))


def view_readout(raw, weighted):
    def cuts(array):
        return {"all": strict_views(array),
                "by_absolute_band": {b: strict_views(array[:, l]) for l, b in enumerate(LAYOUTS)},
                "by_query": {q: strict_views(array[:, :, :, j]) for j, q in enumerate(QUERIES)}}

    outcome = {"baseline": cuts(raw[0])}
    if weighted is not None:
        menu, neutral = layouts_by_occupancy(raw)
        outcome.update({"raw_menu": {d: cuts(menu[i]) for i, d in enumerate(DOSES)},
                        "raw_neutral": {d: cuts(neutral[i]) for i, d in enumerate(DOSES)},
                        "weighted_menu": cuts(weighted)})
    return outcome


def scalar_family_columns(raw, weighted):
    menu, neutral = layouts_by_occupancy(raw)
    # Neutral edit at absolute band r reads the opposite recipient layout.
    crossed_baseline = np.flip(raw[0], axis=1)
    menu_shift, neutral_shift = raw[0] - menu, crossed_baseline - neutral
    weighted_shift = raw[0] - weighted

    def strata_slice(b, q):
        if b is None:
            b = slice(None)
        else:
            b = slice(b, b + 1)
        if q is None:
            q = slice(None)
        else:
            q = slice(q, q + 1)
        return (slice(None), b, slice(None), q, slice(None))

    def mean64(margin, selection):
        rows = margin[selection]
        views = rows[0].size
        need(views in (4, 8, 16), "expected-balanced-view-pool")
        return (64 // views) * rows.reshape(len(rows), views).sum(axis=1, dtype=object)

    def derive(band, query):
        cut = strata_slice(band, query)
        a, n = [tuple(mean64(shift[i], cut) for i in range(4))
                for shift in (menu_shift, neutral_shift)]
        b = mean64(weighted_shift, cut)
        w, j = a[3] // 2 - a[1], a[3] // 2 - b
        need(np.array_equal(j - w, a[1] - b), "exact-weighted-minus-raw-chord-decomposition")
        result = {**{f"A({t})": a[i] for i, t in enumerate(DOSES)},
                  **{f"N({t})": n[i] for i, t in enumerate(DOSES)},
                  **{f"A-N({t})": a[i] - n[i] for i, t in enumerate(DOSES)},
                  "B": b, "W": w, "J": j, "J-W": j - w}
        for name, values in (("A", a), ("N", n)):
            result[f"{name}_quarter_chord"] = values[3] // 4 - values[0]
            result[f"{name}_three_quarters_chord"] = 3 * (values[3] // 4) - values[2]
        return result

    pooled = derive(None, None)
    cuts = {
        "by_absolute_band": {band: derive(l, None) for l, band in enumerate(LAYOUTS)},
        "by_query": {query: derive(None, q) for q, query in enumerate(QUERIES)},
        "by_absolute_band_and_query": {
            band: {query: derive(l, q) for q, query in enumerate(QUERIES)}
            for l, band in enumerate(LAYOUTS)},
    }
    return pooled, cuts


def resample_indices(members, draws, seed=SEED, chunk=256):
    rng = np.random.Generator(np.random.PCG64(seed))
    axis = np.arange(8)[None, :, None]
    count = members.shape[1]
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        picks = rng.integers(count, size=(size, 8, count), dtype=np.int64)
        yield members[axis, picks].reshape(size, 8 * count)


def exact_bootstrap(members, columns, *, draws=DRAWS, seed=SEED):
    """Sum shared paired family draws as exact signed digits of Python integers.

    Each binary64 matrix product dot is over integer terms. The absolute sum
    is bounded by 128*(2^20-1), so every partial or fused sum is exact.
    """
    n, c = columns.shape
    need(n == members.size and n <= 128 and np.array_equal(np.sort(members.ravel()), np.arange(n)),
         "complete-ordered-resampling-partition")
    bound = max(abs(int(x)) for x in columns.flat)
    simple = n * bound <= np.iinfo(np.int64).max
    result = np.empty((draws, c), dtype=np.int64 if simple else object)
    if simple:
        values = columns.astype(np.int64)
    else:
        offsets = list(range(0, bound.bit_length(), 20))
        bitmask = (1 << 20) - 1
        need(n * bitmask < 2**53, "exact-binary64-limb-accumulation-bound")
        sign = np.where(columns < 0, -1, 1)
        digits = np.concatenate([((abs(columns) >> off) & bitmask).astype(np.float64) * sign
                                 for off in offsets], axis=1)

    cursor = 0
    for draw in resample_indices(members, draws, seed):
        size = len(draw)
        if simple:
            batch = values[draw].sum(axis=1, dtype=np.int64)
        else:
            frequency = np.zeros((size, n), dtype=np.float64)
            np.add.at(frequency, (np.arange(size)[:, None], draw), 1)
            computed = frequency @ digits
            need(np.all(computed == np.trunc(computed)) and np.max(np.abs(computed)) <= n * bitmask,
                 "exact-representable-limb-sums")
            limbs = computed.reshape(size, len(offsets), c).astype(np.int64)
            batch = np.zeros((size, c), dtype=object)
            for j in reversed(range(len(offsets))):
                batch = (batch << 20) + limbs[:, j]
        result[cursor:cursor + size] = batch
        cursor += size
    need(cursor == draws, "full-fixed-draw-count")
    return result


def threshold_decision(points, lower, stock_pass, engagement):
    adequate_dose = points["A(1)"] >= 1 and lower["A(1)"] > 0
    result = {}
    for short, gate in (("W", "raw"), ("J", "weighted")):
        eligible = stock_pass and adequate_dose and engagement[gate]
        positive = eligible and points[short] >= Fraction(1, 2) and lower[short] > 0
        negative = eligible and points[short] <= Fraction(-1, 2) and lower["-" + short] > 0
        equivalent = eligible and lower["1/4+" + short] > 0 and lower["1/4-" + short] > 0
        need(sum((positive, negative, equivalent)) <= 1, "exclusive-qualified-scientific-classifications")
        label = "positive" if positive else "negative" if negative else "midpoint-equivalent" if equivalent else "unresolved"
        result[short] = {"classification": label, "eligible": eligible, "geometry_pass": engagement[gate],
                         "practical_positive": positive, "practical_negative": negative,
                         "midpoint_equivalent_within_quarter_logit": equivalent}
    result["stock_pass"] = stock_pass
    result["registered_full_dose_pass"] = adequate_dose
    result["joint_geometry_pass"] = engagement["joint"]
    result["joint_near_midpoint_interpretation_admitted"] = (
        result["W"]["eligible"] and result["J"]["eligible"] and engagement["joint"]
    )
    return result


def format_mean(value):
    return {"mean_logits": float(value), "mean_exact": str(value)}


def scientific(role, packet, plan, target, strata, engagement):
    members = base.validate_truth(role, target, strata)
    raw, weighted, den, variances = aligned_margins(packet, plan, target)
    counts = view_readout(raw, weighted)
    stock = counts["baseline"]["all"]["strict_correct_families_all_views"]
    common = {"stock_strict_both_layout_all_sixteen": stock, "stock_floor": FLOORS[role],
              "stock_pass": stock >= FLOORS[role], "menu_counts": counts}
    if role == "commissioning":
        return common

    points, slices = scalar_family_columns(raw, weighted)
    scale = 64 * den * len(target)
    quarter = 16 * den
    for col in ("W", "J"):
        points["-" + col] = -points[col]
        points["1/4+" + col] = quarter + points[col]
        points["1/4-" + col] = quarter - points[col]
    need(set(BOUND) <= set(points), "exact-nine-signed-scientific-criteria")
    sampled = exact_bootstrap(members, np.column_stack(tuple(points.values())))
    means, lower, summaries = {}, {}, {}
    for j, (key, values) in enumerate(points.items()):
        means[key] = Fraction(sum(values), scale)
        ordered = np.sort(sampled[:, j])
        summaries[key] = format_mean(means[key]) | {
            "descriptive_paired_95_logits": [float(base.quantile(ordered, q) / scale) for q in DESC]}
        if key in BOUND:
            lower[key] = base.quantile(ordered, LOW_Q) / scale

    def exact_slices(value):
        return {key: exact_slices(v) if isinstance(v, dict) else format_mean(Fraction(sum(v), scale))
                for key, v in value.items()}

    e2 = Fraction(sum(variances.flat), den**2 * variances.size)
    return common | {
        "decision": threshold_decision(means, lower, common["stock_pass"], engagement),
        "registered_one_sided_bounds": {key: summaries[key] | {
            "adjusted_lower_exact": str(lower[key]), "adjusted_lower_logits": float(lower[key]),
            "lower_sign_exact": int(lower[key] > 0) - int(lower[key] < 0)} for key in BOUND},
        "descriptive_paired_estimates": summaries,
        "descriptive_slice_points": exact_slices(slices),
        "descriptive_mean_within_weighted_stencil_margin_variance_logits_squared":
            {"exact": str(e2), "value": float(e2)},
        "bootstrap": {"draws": DRAWS, "seed": SEED, "rng": "PCG64", "strata": 8, "families_each": 16,
                      "one_sided_contrasts": 9, "lower_quantile": "1/180", "interpolation": "linear",
                      "draw_order": "draw-stratum-member", "exact_thresholds_before_display": True},
        "raw_W_scope": "rounded_half_dose",
        "weighted_J_scope": "exact_aggregation_of_represented_physical_suffix_outputs",
        "J_minus_W_scope": "weighted_edit_margin_minus_raw_half_edit_margin",
        "nominal_curvature_inferred": False,
    }
