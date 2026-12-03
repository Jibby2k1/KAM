"""Owner-only exact E649 crossover grade for the sealed E654 physical return."""

import argparse
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import product
import math
import os
from pathlib import Path
import stat
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np

import grade_base_e654 as base

HERE = Path(__file__).resolve().parent
STUDY = "kam-e654-crossed-recipient-dose-v1"
PROTOCOL = "f132538826b78044edee82345edcebe6bf37e31b13b9ec91aeb72694cf15f2d3"
REGISTRATION = "83328c023abeb1106cb2bda405771ec52fb990be74cc064e88037fe5c9752396"
E644 = "56d992cbaf3534f5c0f78b0663a2eb3175f054b63531f8a276cd7f6319c51981"
E644_STAGE = "70c69f8758f11e521752e82b494e0fbde9812894c5dbb0c776ddbef1c0943c82"
E644_SOURCE = "cec16ccacaa6c6e078ef376249006d97b14566ddb4d3e5846e86472926639887"
INHERITED = "48978880d5ba2251b3b96f96a551f85b1aec3f1059789761f19a5746fd7c8f0d"
ROLE_FAMILIES, STOCK_FLOOR = base.ROLES, base.FLOOR
LAYOUTS, QUERIES, STRATA = base.LAYOUTS, base.QUERIES, base.STRATA
ARMS = ("baseline", *(f"{band}-source-{source}" for band, source in product(LAYOUTS, repeat=2)))
DRAWS, SEED = 65_536, 649_109
LOWER = Fraction(1, 240)
DESC = (Fraction(1, 40), Fraction(39, 40))
BOUND_NAMES = ("D", "D:factual", "D:alternate", "d_M", "d_N", "H", "-H", "I", "-I",
               "1/2+I", "1/2-I", "1-D")
need, equals, pin, canonical = base.need, base.equals, base.pin, base.canonical


def shape(role):
    return (1 if role == "commissioning" else 5, ROLE_FAMILIES[role], 2, 2, 2, 2, 2)


def validate_logits(role, array):
    need(array.dtype.str == "<f4" and array.shape == shape(role), "compact-bf16-shape")
    need(np.isfinite(array).all() and not np.any(array.view("<u4") & np.uint32(65535)),
         "compact-finite-exact-bf16")


def strict_view_count(choice):
    by_family = choice.reshape(choice.shape[0], -1)
    following = int(np.count_nonzero(choice < 0))
    ties = int(np.count_nonzero(choice == 0))
    return {
        "views": int(choice.size),
        "correct_views": int(np.count_nonzero(choice > 0)),
        "donor_following_views": following,
        "tie_views": ties,
        "donor_following_rate": following / choice.size,
        "tie_rate": ties / choice.size,
        "world_pairs": int(choice.size // 2),
        "both_worlds_strict_donor_following": int(np.count_nonzero((choice < 0).all(axis=-1))),
        "strict_correct_families_all_views": int(np.count_nonzero((by_family > 0).all(axis=1))),
        "strict_donor_following_families_all_views": int(np.count_nonzero((by_family < 0).all(axis=1))),
    }


def raw_counts(signs):
    baseline = {
        "both_layouts": strict_view_count(signs[0]),
        "layouts": {layout: {
            "all": strict_view_count(signs[0, :, l]),
            "queries": {query: strict_view_count(signs[0, :, l, :, q]) for q, query in enumerate(QUERIES)},
        } for l, layout in enumerate(LAYOUTS)},
    }
    def summarize(row):
        return {"all": strict_view_count(row),
                "queries": {query: strict_view_count(row[:, :, q]) for q, query in enumerate(QUERIES)}}

    effects, pooled = {}, {}
    if signs.shape[0] == 5:
        for b, band in enumerate(LAYOUTS):
            grid = {}
            for rec, src in product(range(2), repeat=2):
                row = signs[1 + 2 * b + (b ^ src), :, b ^ rec]
                name = "MN"[rec] + "MN"[src]
                grid[name] = summarize(row)
                pooled.setdefault(name, []).append(row)
            effects[band] = grid
    return {"baseline": baseline, "four_cells_by_band": effects,
            "four_cells_bands_pooled": {name: summarize(np.concatenate(rows, axis=1))
                                        for name, rows in pooled.items()}}


def crossed_columns(margin, denominator):
    """Return family contrasts in units of 1/(32 times the BF16 denominator)."""
    # Sum mirror and world. The remaining axes are band/source, family, recipient and query.
    deltas = (margin[0:1] - margin[1:]).sum(axis=(3, 5))
    cells, columns = {}, {}
    for b, band in enumerate(LAYOUTS):
        for rec, src in product(range(2), repeat=2):
            key = "m_" + "MN"[rec] + "MN"[src]
            values = deltas[2 * b + (b ^ src), :, b ^ rec]
            cells[band, "pooled", key] = 4 * values.sum(axis=1)
            for q, query in enumerate(QUERIES):
                cells[band, query, key] = 8 * values[:, q]

    def half(values):
        need(all(x % 2 == 0 for x in values), "exact-even-contrast-numerator")
        return values // 2

    for view, query in product(("pooled", *LAYOUTS), ("pooled", *QUERIES)):
        suffix = ("" if view == "pooled" else ":" + view) + ("" if query == "pooled" else ":" + query)

        def m(key):
            if view != "pooled":
                return cells[view, query, key]
            return half(cells["early", query, key] + cells["late", query, key])

        grid = {key: m(key) for key in ("m_MM", "m_MN", "m_NM", "m_NN")}
        mm, mn, nm, nn = grid.values()
        d_m, d_n = mm - mn, nm - nn
        d, h, interaction = half(d_m + d_n), half(mm + mn - nm - nn), half(d_m - d_n)
        need(np.array_equal(mm - nn, d + h), "exact-reconstruction-of-old-diagonal")
        need(np.array_equal(d_m, d + interaction) and np.array_equal(d_n, d - interaction),
             "exact-source-effect-and-interaction-identity")
        for name, values in (grid | {"d_M": d_m, "d_N": d_n, "D": d, "H": h,
                                     "I": interaction, "old_diagonal": mm - nn}).items():
            columns[name + suffix] = values
    columns["-H"] = -columns["H"]
    columns["-I"] = -columns["I"]
    columns["1/2+I"] = 16 * denominator + columns["I"]
    columns["1/2-I"] = 16 * denominator - columns["I"]
    columns["1-D"] = 32 * denominator - columns["D"]
    need(len(set(BOUND_NAMES)) == 12 and set(BOUND_NAMES) <= set(columns), "registered-twelve-bounds")
    return columns


def resample_indices(members, chunk=256):
    rng = np.random.Generator(np.random.PCG64(SEED))
    axis = np.arange(8)[None, :, None]
    for start in range(0, DRAWS, chunk):
        picks = rng.integers(16, size=(min(chunk, DRAWS - start), 8, 16), dtype=np.int64)
        yield members[axis, picks].reshape((-1, 128))


def bootstrap(members, columns):
    """E642 integer sums with signed limbs for the full finite BF16 range."""
    bound = max(abs(int(value)) for value in columns.flat)
    plain = 128 * bound <= np.iinfo(np.int64).max
    results = np.empty((DRAWS, columns.shape[1]), dtype=np.int64 if plain else object)
    if plain:
        data = columns.astype(np.int64)
    else:
        sign = np.where(columns < 0, -1, 1)
        limbs = [((abs(columns) >> shift) & 65535).astype(np.int64) * sign
                 for shift in range(0, bound.bit_length(), 16)]
    cursor = 0
    for draw in resample_indices(members):
        if plain:
            batch = data[draw].sum(axis=1, dtype=np.int64)
        else:
            batch = np.zeros((len(draw), columns.shape[1]), dtype=object)
            for limb in reversed(limbs):
                batch = (batch << 16) + limb[draw].sum(axis=1, dtype=np.int64)
        results[cursor:cursor + len(draw)] = batch
        cursor += len(draw)
    need(cursor == DRAWS, "exact-complete-balanced-resamples")
    return results


def effect_decisions(means, lower, stock_pass):
    direction = stock_pass and means["D"] >= 1 and all(lower[name] > 0 for name in BOUND_NAMES[:3])
    return {
        "practical_positive_source_direction": direction,
        "positive_source_direction_in_both_recipients": direction and lower["d_M"] > 0 and lower["d_N"] > 0,
        "practical_recipient_by_direction_positive_I": stock_pass and means["I"] >= Fraction(1, 2) and lower["I"] > 0,
        "practical_recipient_by_direction_negative_I": stock_pass and means["I"] <= Fraction(-1, 2) and lower["-I"] > 0,
        "interaction_equivalent_within_half_logit": stock_pass and lower["1/2+I"] > 0 and lower["1/2-I"] > 0,
        "excludes_one_logit_pooled_source_direction_at_this_dose": stock_pass and lower["1-D"] > 0,
        "pooled_D_at_least_one_logit": means["D"] >= 1,
    }


def scientific(role, logits, target, strata):
    validate_logits(role, logits)
    members = base.validate_truth(role, target, strata)
    assessment = role == "assessment"
    signs, margin, den = base.signs_and_margins(logits, target, assessment)
    counts = raw_counts(signs)
    stock = counts["baseline"]["both_layouts"]["strict_correct_families_all_views"]
    result = {"stock_strict_both_layout_all_sixteen": stock, "stock_floor": STOCK_FLOOR[role],
              "stock_pass": stock >= STOCK_FLOOR[role], "raw_menu_counts": counts}
    if not assessment:
        return result

    columns = crossed_columns(margin, den)
    sample_sums = bootstrap(members, np.column_stack(tuple(columns.values())))
    scale = 32 * den * 128
    means, low, descriptive = {}, {}, {}
    for i, (name, values) in enumerate(columns.items()):
        means[name] = Fraction(sum(values), scale)
        ordered = np.sort(sample_sums[:, i])
        interval = [float(base.quantile(ordered, q) / scale) for q in DESC]
        descriptive[name] = {"mean_logits": float(means[name]), "mean_exact": str(means[name]),
                             "descriptive_paired_95_logits": interval}
        if name in BOUND_NAMES:
            low[name] = base.quantile(ordered, LOWER) / scale
    decision = effect_decisions(means, low, result["stock_pass"])
    classification = ("stock-floor-stop" if not result["stock_pass"] else "positive-source-direction"
                      if decision["practical_positive_source_direction"] else "below-one-logit"
                      if decision["excludes_one_logit_pooled_source_direction_at_this_dose"] else "unresolved")
    return result | {
        "classification": classification, "decision": decision,
        "registered_one_sided_bounds": {name: descriptive[name] | {
            "adjusted_lower_exact": str(low[name]), "adjusted_lower_logits": float(low[name]),
            "lower_sign_exact": int(low[name] > 0) - int(low[name] < 0)} for name in BOUND_NAMES},
        "descriptive_paired_estimates": descriptive,
        "bootstrap": {"draws": DRAWS, "seed": SEED, "rng": "PCG64", "strata": 8, "families_each": 16,
                      "one_sided_contrasts": 12, "lower_quantile": "1/240", "interpolation": "linear",
                      "draw_order": "draw-stratum-member", "exact_thresholds_before_display": True},
    }


COUNTERS = {"pairs_total", "matched_positive_pairs", "zero_original_cap_pairs", "renderer_miss_pairs"}
COORDINATES = tuple(str(i) for i in range(45, 59))
CELLS = tuple("".join(map(str, s)) for s in STRATA)
METRICS = {"original_source_norm", "issued_norm", "alpha", "direction_cosine", "radial_dot"}
RENDER_CHECKS = {"maximum_cross_ratio_squared_ceiling_1e9", "minimum_direction_cosine_squared_floor_1e9",
                 "maximum_same_source_chord_over_target_squared_ceiling_1e9"}
NEED_GRADE = {"grade_e654.py", "grade_base_e654.py", "fixture_grade_e654.py",
              "grade-generated-e654.safe.json", "GRADE_ABI_E654.md",
              "PROSPECTIVE_E649.md", "REGISTRATION_E649.json"}


def counts_row(row, denom):
    need(type(row) is dict and set(row) == COUNTERS and
         all(type(value) is int and 0 <= value <= denom for value in row.values()),
         "exact-four-way-pair-count-fields")
    need(row["pairs_total"] == denom and sum(row[k] for k in COUNTERS - {"pairs_total"}) == denom,
         "mutually-exclusive-match-zero-or-miss")


def partition_counts(table, keys, denom, total):
    need(type(table) is dict and set(table) == set(keys), "complete-paired-dose-partition")
    for row in table.values():
        counts_row(row, denom)
    need(all(sum(row[k] for row in table.values()) == total[k] for k in COUNTERS),
         "complete-dose-partition-sums")


def independently_registered_strata(role):
    n = ROLE_FAMILIES[role]
    rank = sorted(range(n), key=lambda i: (sha256(
        f"kam-e654-family-source-v1|cell|{role}|{i}".encode("ascii")).hexdigest(), i))
    result = np.empty((n, 3), dtype=np.int8)
    for position, ordinal in enumerate(rank):
        result[ordinal] = STRATA[position // (n // 8)]
    return result


def ordered_stratum_digest(strata):
    body = "".join("".join(str(int(x)) for x in cell) + "\n" for cell in strata).encode("ascii")
    return sha256(body).hexdigest()


def moments(record, count, nonnegative):
    need(type(record) is dict and set(record) == {"count", "min", "mean", "max"}
         and type(record["count"]) is int and record["count"] == count, "complete-dose-moment-denominator")
    low, mean, high = (record[key] for key in ("min", "mean", "max"))
    if not count:
        need(low is mean is high is None, "empty-dose-moments")
        return
    need(all(type(v) in (int, float) and math.isfinite(v) for v in (low, mean, high))
         and low <= high and (not nonnegative or low >= 0), "dose-moment-finiteness-and-domain")
    tolerance = 1e-10 * max(1., abs(low), abs(high))
    need(low - tolerance <= mean <= high + tolerance, "mean-between-moment-extrema")


def dose_contract(dose, role):
    required = COUNTERS | {"by_absolute_coordinate", "by_source_stratum", "target_percent_counts",
                           "by_layout_position", "source_stratum_order_sha256", "cohort_sha256",
                           "renderer_evaluations", "fallback_direction_searches", "engagement", "checks",
                           "source_direction_similarity"}
    need(type(dose) is dict and set(dose) == required and pin(dose["cohort_sha256"]),
         "complete-four-way-matching-aggregate")
    need(dose["source_stratum_order_sha256"] == ordered_stratum_digest(independently_registered_strata(role)),
         "exact-pre-key-source-stratum-order")
    n = ROLE_FAMILIES[role]
    whole = {name: dose[name] for name in COUNTERS}
    total, per_coord, per_stratum = n * 112, n * 8, n // 8 * 112
    counts_row(whole, total)
    coords, strata = dose["by_absolute_coordinate"], dose["by_source_stratum"]
    partition_counts(coords, COORDINATES, per_coord, whole)
    partition_counts(strata, CELLS, per_stratum, whole)

    positive = whole["matched_positive_pairs"]
    targets = dose["target_percent_counts"]
    need(type(targets) is dict and set(targets) == {"100", "97", "94", "90"}
         and all(type(x) is int and 0 <= x <= positive for x in targets.values())
         and sum(targets.values()) == positive, "exact-staircase-target-counts")
    coordinate_gate = all(100 * row["matched_positive_pairs"] >= 95 * per_coord for row in coords.values())
    stratum_gate = all(100 * row["matched_positive_pairs"] >= 90 * per_stratum for row in strata.values())
    equals(dose["engagement"], {
        "minimum_coordinate_fraction": [95, 100], "minimum_stratum_fraction": [90, 100],
        "each_coordinate_pass": coordinate_gate, "each_stratum_pass": stratum_gate,
        "pass": coordinate_gate and stratum_gate,
    }, "independently-recomputed-engagement")
    need(coordinate_gate and stratum_gate, "registered-coordinate-and-stratum-engagement")

    check = dose["checks"]
    fixed = {
        "matched_issued_writes": 4 * positive, "simultaneous_noop_issued_writes": 4 * (total - positive),
        "same_source_alpha_shared_across_recipients": True, "all_exact_issued_writes_rechecked_before_scoring": True,
    }
    need(type(check) is dict and set(check) == set(fixed) | RENDER_CHECKS, "four-writes-and-directed-guarantees")
    equals({k: check[k] for k in fixed}, fixed, "exact-four-way-writes-and-paired-noop-guarantees")
    ratio = check["maximum_cross_ratio_squared_ceiling_1e9"]
    angle = check["minimum_direction_cosine_squared_floor_1e9"]
    chord = check["maximum_same_source_chord_over_target_squared_ceiling_1e9"]
    need(all(type(x) is int for x in (ratio, angle, chord)) and
         1_000_000_000 <= ratio <= 1_020_100_000 and
         960_400_000 <= angle <= 1_000_000_000 and 0 <= chord <= 40_000_000,
         "certified-norm-cosine-and-same-source-chord")

    sim = dose["source_direction_similarity"]
    need(type(sim) is dict and set(sim) == {"defined_groups", "positive_high_cosine_groups",
         "negative_high_cosine_groups", "undefined_original_zero_groups"} and
         all(type(value) is int and 0 <= value <= total for value in sim.values()), "angle-descriptive-counts")
    nonzero = total - whole["zero_original_cap_pairs"]
    need(sim["defined_groups"] == nonzero and sim["undefined_original_zero_groups"] == total - nonzero
         and sim["positive_high_cosine_groups"] + sim["negative_high_cosine_groups"] <= nonzero,
         "finite-source-angle-denominator-and-nonoverlap")
    evaluations, searches = dose["renderer_evaluations"], dose["fallback_direction_searches"]
    # Four targets * two columns * (seven proposals + seventeen binary probes + one final read).
    need(type(evaluations) is type(searches) is int and 2 * positive <= evaluations <= 200 * nonzero
         and 0 <= searches <= 8 * nonzero, "bounded-two-column-staircase")

    lanes = dose["by_layout_position"]
    need(type(lanes) is dict and set(lanes) == {f"{layout}:{band}" for layout, band in product(LAYOUTS, repeat=2)},
         "complete-recipient-band-table")
    for key, value in lanes.items():
        layout, band = key.split(":")
        shape_fields = {"layout": layout, "position": band, "rows_per_source": n * 56,
                        "fragment": "menu" if layout == band else "neutral"}
        need(type(value) is dict and set(value) == set(shape_fields) | {"sources"}, "exact-recipient-band-metadata")
        equals({k: value[k] for k in shape_fields}, shape_fields, "exact-recipient-band-and-shape")
        sources = value["sources"]
        need(type(sources) is dict and set(sources) == set(LAYOUTS), "both-source-columns-present")
        positions = range(45, 52) if band == "early" else range(52, 59)
        matched = sum(coords[str(position)]["matched_positive_pairs"] for position in positions)
        miss = matched != 56 * n
        for column in sources.values():
            need(type(column) is dict and set(column) == METRICS, "exact-source-column-moment-roster")
            for name, record in column.items():
                moments(record, matched if name == "direction_cosine" else 56 * n, name != "radial_dot")
            alpha, cosine = column["alpha"], column["direction_cosine"]
            need(0 <= alpha["min"] <= alpha["max"] <= 1 and
                 all(float(alpha[k] * 65536).is_integer() for k in ("min", "max")), "common-dyadic-alpha-extrema")
            need(math.nextafter(.98, 0.0) <= cosine["min"] <= cosine["max"] <= math.nextafter(1., math.inf),
                 "displayed-cosine-agrees-with-directed-guard")
            issued, source = column["issued_norm"], column["original_source_norm"]
            radial = column["radial_dot"]
            need((issued["min"] == 0) == (alpha["min"] == 0) == miss and
                 (not miss or radial["min"] <= 0 <= radial["max"]), "exact-paired-noop-moment-signature")
            tolerance = 1e-10 * max(1., source["mean"], source["max"])
            need(all(issued[k] <= source[k] + tolerance for k in ("min", "mean", "max")),
                 "issued-dose-moment-under-source-cap")
    for band, source in product(LAYOUTS, repeat=2):
        a = lanes[f"early:{band}"]["sources"][source]
        b = lanes[f"late:{band}"]["sources"][source]
        for name in ("alpha", "original_source_norm"):
            equals(a[name], b[name], "same-source-across-recipient-moments")


def call_plan(role):
    capture = 2 * ROLE_FAMILIES[role]
    score = capture * shape(role)[0]
    return {"capture_b8": capture, "technical_b8": 128, "score_b8": score,
            "total_planned_b8": capture + 128 + score, "hard_cap_b8": 384 if role == "commissioning" else 1792}


def projection(timing, matching, role):
    need(type(timing) is dict and set(timing) == set(base.TIMING_FIELDS) and
         all(base.positive_seconds(timing[k]) for k in base.TIMING_FIELDS), "engineering-timing-fields")
    expected = {"measured_total_s", "max_family_s", "projected_assessment_matching_s"}
    need(type(matching) is dict and set(matching) == expected and
         all(base.positive_seconds(value) for value in matching.values()), "matching-timing-fields")
    load, capture, tech, edited, reduce = (timing[k] for k in base.TIMING_FIELDS)
    measured, worst = matching["measured_total_s"], matching["max_family_s"]
    need(worst <= measured <= ROLE_FAMILIES[role] * worst + 1e-8 and
         matching["projected_assessment_matching_s"] == 128 * worst and
         capture >= 64 * worst, "full-shape-matcher-counted-inside-capture")
    result = 1.25 * (load + 2 * capture + tech + 1280 * (edited + reduce))
    need(math.isfinite(result) and result > 0, "finite-registered-projection")
    return result


def parent_gate(grade):
    required = {
        "study": "kam-e642-menu-equal-dose-v1", "status": "assessment-graded", "role": "assessment",
        "complete": True, "stage_sha256": E644_STAGE, "source_sha256": E644_SOURCE, "families": 128,
        "views": 2048, "technical_pass": True, "stock_pass": True, "stock_floor": 96,
        "match_engagement_passed": True, "keys_stayed_local": True,
        "complete_compact_inputs_authenticated_before_key": True, "row_scores_or_targets_emitted": False,
        "classification": "below-one-logit",
    }
    equals({k: grade.get(k) for k in required}, required, "registered-e644-physical-parent")
    need(type(grade.get("stock_strict_both_layout_all_sixteen")) is int and
         96 <= grade["stock_strict_both_layout_all_sixteen"] <= 128
         and grade.get("decision", {}).get("adjusted_lower_all_first_seven_positive") is True
         and grade.get("decision", {}).get("excludes_one_logit_at_this_dose") is True,
         "registered-e644-stock-and-below-one-logit-scope")


def commissioning_gate(grade, stage_sha, source_sha):
    required = {
        "study": STUDY, "status": "commissioning-graded", "role": "commissioning", "complete": True,
        "stage_sha256": stage_sha, "source_sha256": source_sha, "protocol_sha256": PROTOCOL,
        "registration_sha256": REGISTRATION, "e644_grade_sha256": E644,
        "families": 64, "views": 1024, "technical_pass": True, "stock_floor": 48,
        "stock_pass": True, "assessment_engineering_fit": True, "match_engagement_passed": True,
        "keys_stayed_local": True, "complete_compact_inputs_authenticated_before_key": True,
        "row_scores_or_targets_emitted": False,
    }
    equals({k: grade.get(k) for k in required}, required, "independent-positive-e654-commissioning-gate")
    for field in ("worker_receipt_sha256", "owner_receipt_sha256", "technical_sha256", "score_sha256",
                  "menu_logits_sha256", "prompt_sha256", "roster_sha256", "source_stratum_order_sha256"):
        need(pin(grade.get(field)), "commissioning-gate-complete-commitments")
    need(type(grade.get("stock_strict_both_layout_all_sixteen")) is int and
         48 <= grade["stock_strict_both_layout_all_sixteen"] <= 64, "commissioning-exact-stock-floor")
    seconds = projection(grade["engineering_timing"], grade["matching_timing"], "commissioning")
    need(grade["assessment_projected_seconds"] == seconds < 1800, "commissioning-exact-wall-gate")


def read_doc(path, expected, label):
    need(path.is_absolute() and path.parent.resolve(strict=True) == path.parent,
         "canonical-owner-receipt-location")
    return base.parse_doc(base.authenticated(path, expected, 262_144, label, private=True))


def compact_read(root, expected, entry, role):
    length = int(np.prod(shape(role))) * 4
    need(type(entry) is dict and set(entry) == {"file", "bytes", "sha256", "arrays"},
         "exact-compact-array-commitment")
    equals({k: entry[k] for k in ("file", "sha256", "arrays")},
           {"file": "compact.private.npz", "sha256": expected,
            "arrays": {"menu_logits": {"dtype": "<f4", "shape": list(shape(role))}}},
           "exact-compact-npz-contract")
    need(type(entry["bytes"]) is int and length < entry["bytes"] <= length + 4096, "compact-zip-size")
    raw = base.authenticated(root / "compact.private.npz", expected, length + 4096, "compact", private=True)
    need(len(raw) == entry["bytes"], "compact-exact-wire-length")
    with ZipFile(BytesIO(raw)) as archive:
        items = archive.infolist()
        need(len(items) == 1 and items[0].filename == "menu_logits.npy" and
             items[0].compress_type == ZIP_STORED and length < items[0].file_size <= length + 1024,
             "compact-sole-uncompressed-npy")
        member = BytesIO(archive.read(items[0]))
        need(np.lib.format.read_magic(member) == (1, 0), "compact-npy-version")
        recorded, fortran, dtype = np.lib.format.read_array_header_1_0(member, max_header_size=1024)
        need(recorded == shape(role) and not fortran and dtype.str == "<f4", "compact-exact-npy-metadata")
        data = member.read(length + 1)
        need(len(data) == length and member.tell() == items[0].file_size, "compact-exact-npy-size")
    array = np.frombuffer(data, dtype="<f4").reshape(recorded)
    validate_logits(role, array)
    return array


def physical_common(args, worker):
    old = base.physical_common(args, worker)
    removed = {"e631_protocol_sha256", "e631_registration_sha256", "e623_safe_assessment_sha256"}
    return {k: v for k, v in old.items() if k not in removed} | {
        "study": STUDY, "e649_protocol_sha256": PROTOCOL, "e649_registration_sha256": REGISTRATION,
        "e644_safe_assessment_sha256": E644,
    }


def admit_scores(args, worker):
    root = args.scores
    need(root.is_absolute() and root.resolve(strict=True) == root and root.is_dir()
         and {f.name for f in root.iterdir()} == {"technical.safe.json", "score.safe.json", "compact.private.npz"},
         "closed-canonical-physical-score-directory")
    tech = read_doc(root / "technical.safe.json", args.technical_sha256, "technical-receipt")
    score = read_doc(root / "score.safe.json", args.score_sha256, "score-receipt")
    common = physical_common(args, worker)
    need(set(tech) == set(common) | base.TECH_FIELDS | {"status", "matching_timing"},
         "exact-technical-crossed-receipt-field-roster")
    need(set(score) == set(common) | base.SCORE_FIELDS | {"status"}, "exact-score-crossed-receipt-field-roster")
    n = ROLE_FAMILIES[args.role]
    fixed_plan = call_plan(args.role)
    arms = list(ARMS[:shape(args.role)[0]])
    expected_tech = common | {
        "status": "technical-pass", "arms": arms, "geometry": base.GEOMETRY,
        "full_logit_canaries": dict.fromkeys(base.CANARY_FIELDS, 128), "cross_query_prefix_pairs": n * 8,
        "cross_layout_prefix_pairs": n * 8, "all_host_issued_and_off_band_bits_checked": True,
        "layer": 16, "mask_sha256": base.causal_mask_hash(), "call_plan": fixed_plan,
        "tf32": False, "full_vocab_or_hidden_archived": False,
    }
    equals({k: tech[k] for k in expected_tech}, expected_tech, "exact-original-mask-parity-and-registered-plan")
    dose_contract(tech["dose"], args.role)
    predicted = projection(tech["timing"], tech["matching_timing"], args.role)
    need(type(tech["assessment_projected_seconds"]) in (int, float) and
         tech["assessment_projected_seconds"] == predicted < 1800,
         "registered-wall-projection")
    cap, tech_peak, peak = tech["effective_reserved_cap_bytes"], tech["technical_peak_reserved_bytes"], score["peak_reserved_bytes"]
    need(all(type(value) is int for value in (cap, tech_peak, peak)) and 0 < tech_peak <= peak <= cap <= 96 * 2**30,
         "exact-feasible-one-device-cap")
    expected_score = common | {
        "status": "complete-keyless-compact-score", "technical_sha256": args.technical_sha256, "arms": arms,
        "axes": base.AXES, "candidate_column_order": "ascending-token-id", "score_calls": fixed_plan["score_b8"],
        "total_b8_calls": fixed_plan["total_planned_b8"], "full_vocab_or_hidden_archived": False,
    }
    equals({k: score[k] for k in expected_score}, expected_score, "exact-compact-score-arms-and-physical-lock")
    need(base.positive_seconds(score["elapsed_seconds"]) and score["elapsed_seconds"] < 1800,
         "complete-physical-application-under-wall")
    logits = compact_read(root, args.menu_logits_sha256, score["compact"], args.role)
    return logits, tech, score


def grade_with_owner(args, source, worker, worker_rows):
    # Keep the only owner-loader call strictly below the full numerical ingress.
    logits, technical, score = admit_scores(args, worker)
    _, owner_rows = source.load_owner(args.owner, args.owner_receipt_sha256, worker, args.worker_sha256,
                                      worker_rows, tokenizer_dir=args.tokenizer)
    target, strata = base.owner_truth(owner_rows, worker_rows, args.role)
    roster = ordered_stratum_digest(strata)
    need(roster == technical["dose"]["source_stratum_order_sha256"] and
         np.array_equal(strata, independently_registered_strata(args.role)), "independent-blind-and-owner-stratum-order")
    result = scientific(args.role, logits, target, strata)
    return {
        "study": STUDY, "status": args.role + "-graded", "role": args.role, "complete": True,
        "stage_sha256": args.stage_sha256, "source_sha256": args.source_sha256, "protocol_sha256": PROTOCOL,
        "registration_sha256": REGISTRATION, "e644_grade_sha256": E644,
        "commissioning_grade_sha256": args.commissioning_grade_sha256,
        "families": ROLE_FAMILIES[args.role], "views": 16 * ROLE_FAMILIES[args.role],
        "technical_pass": True, "match_engagement_passed": True,
        "assessment_engineering_fit": technical["assessment_projected_seconds"] < 1800,
        "assessment_projected_seconds": technical["assessment_projected_seconds"],
        "engineering_timing": technical["timing"], "matching_timing": technical["matching_timing"],
        "worker_receipt_sha256": args.worker_sha256, "owner_receipt_sha256": args.owner_receipt_sha256,
        "technical_sha256": args.technical_sha256, "score_sha256": args.score_sha256,
        "menu_logits_sha256": args.menu_logits_sha256, "prompt_sha256": worker["prompt_sha256"],
        "roster_sha256": worker["family_roster_sha256"], "source_stratum_order_sha256": roster,
        "keys_stayed_local": True, "complete_compact_inputs_authenticated_before_key": True,
        "row_scores_or_targets_emitted": False, "dose_aggregate": technical["dose"],
        "physical_application_seconds": score["elapsed_seconds"], "physical_peak_reserved_bytes": score["peak_reserved_bytes"],
    } | result


def work(args, source):
    ancestor = args.e644_safe
    need(ancestor.is_absolute() and ancestor.resolve(strict=True) == ancestor, "canonical-public-safe-e644-parent")
    parent_gate(base.doc(ancestor, E644, "authenticated-e644-assessment-safe"))
    need(source.stage(args.source_sha256) == args.source_sha256, "verified-e654-source-stage")
    if args.role == "assessment":
        need(args.commissioning_grade is not None and pin(args.commissioning_grade_sha256),
             "positive-commissioning-grade-pin-required")
        prior = read_doc(args.commissioning_grade, args.commissioning_grade_sha256, "positive-e654-commissioning")
        commissioning_gate(prior, args.stage_sha256, args.source_sha256)
    else:
        need(args.commissioning_grade is None and args.commissioning_grade_sha256 is None,
             "commissioning-has-no-assessment-input")
    authorized = source.scope_gate(args.role, stage_sha256=args.stage_sha256, source_sha256=args.source_sha256,
                                   commissioning_grade=args.commissioning_grade,
                                   commissioning_grade_sha256=args.commissioning_grade_sha256)
    need(authorized == args.commissioning_grade_sha256, "identical-source-and-owner-authorization")
    worker, rows = source.load_worker(args.worker, args.worker_sha256, stage_sha256=args.stage_sha256,
                                      role=args.role, commissioning_grade_sha256=args.commissioning_grade_sha256)
    expected = {"study": STUDY, "source_sha256": args.source_sha256, "role": args.role, "e644_grade_sha256": E644,
                "commissioning_grade_sha256": args.commissioning_grade_sha256}
    equals({k: worker.get(k) for k in expected}, expected, "exact-blind-role-and-parent-binding")
    return grade_with_owner(args, source, worker, rows)


def manifest_members(path, expected):
    raw = base.authenticated(path, expected, 24_576, "stage-manifest")
    roster = {}
    for line in raw.decode("ascii").splitlines():
        stamp, name = line.split("  ", 1)
        member = Path(name)
        need(pin(stamp) and not member.is_absolute() and ".." not in member.parts and member.as_posix() == name
             and name not in roster, "safe-stage-member-name")
        roster[name] = stamp
    return roster


def assembled_grade_stage(root, stage_pin, source_pin):
    full = manifest_members(root / "E654_STAGE.sha256", stage_pin)
    required = {f"source/{name}" for name in NEED_GRADE | {"E654_GRADE.sha256", "source_e654.py", "E654_SOURCE.sha256"}}
    fixed = {"source/E654_SOURCE.sha256": source_pin, "source/grade_base_e654.py": INHERITED,
             "source/PROSPECTIVE_E649.md": PROTOCOL, "source/REGISTRATION_E649.json": REGISTRATION}
    need(required <= set(full) and all(full[k] == v for k, v in fixed.items()), "bound-assembled-grade-source-roster")
    for leaf in sorted(required):
        f = root / leaf
        need(f.resolve(strict=True) == f, "canonical-assembled-code-leaf")
        base.authenticated(f, full[leaf], 262_144, "authenticated-assembled-code-leaf")
    independent = manifest_members(root / "source/E654_GRADE.sha256", full["source/E654_GRADE.sha256"])
    need(independent == {name: full[f"source/{name}"] for name in NEED_GRADE}, "exact-independent-grade-stage-seal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=ROLE_FAMILIES, required=True)
    for name in ("worker", "owner", "scores", "tokenizer", "e644-safe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("stage", "source", "worker", "owner-receipt", "technical", "score", "menu-logits"):
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--commissioning-grade", type=Path)
    parser.add_argument("--commissioning-grade-sha256")
    args = parser.parse_args()
    try:
        assembled_grade_stage(HERE.parent, args.stage_sha256, args.source_sha256)
        import source_e654 as source

        parent = args.output.parent
        need(args.output.is_absolute() and parent.resolve(strict=True) == parent and
             not args.output.exists() and not args.output.is_symlink() and
             stat.S_IMODE(parent.stat().st_mode) == 0o700 and parent.stat().st_uid == os.geteuid(),
             "new-owner-only-safe-grade-path")
        raw = canonical(work(args, source))
        fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        print(sha256(raw).hexdigest())
    except base.Rejected as exc:
        parser.exit(2, f"e654-owner-grade-stop: {exc}\n")
    except (OSError, ValueError, UnicodeError, KeyError, TypeError, BadZipFile, ImportError, OverflowError):
        parser.exit(2, "e654-owner-grade-stop: malformed-bounded-input\n")


if __name__ == "__main__":
    main()
