"""Owner-only E663 grade after complete blind physical and source authentication."""

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
import math
import os
from pathlib import Path
import stat
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np

import grade_base_e654 as base
import science_e663 as science


HERE = Path(__file__).resolve().parent
STUDY = "kam-e663-bf16-weighted-midpoint-ray-v1"
DOMAIN = "kam-e663-family-source-v1"
PROTOCOL = "ae56208bc7ca42a98fef61096c1472f28e2fc4bb8f6731e69283cb71991d4628"
REGISTRATION = "4dc66c3a21e7f6b8c92412f90d84413ec6b13e8f7f6c8c73e1c291eb16589ab1"
ABI = "2588692de1d2e48703c967e14bdcea4e2a243062fa2cf1247ee11b6c3732ba13"
E644 = "56d992cbaf3534f5c0f78b0663a2eb3175f054b63531f8a276cd7f6319c51981"
E644_STAGE = "70c69f8758f11e521752e82b494e0fbde9812894c5dbb0c776ddbef1c0943c82"
E644_SOURCE = "cec16ccacaa6c6e078ef376249006d97b14566ddb4d3e5846e86472926639887"
E659 = "8a8f81b01ae7130a585d3ec55e40a7aa507ed727e937c9f7cb8b4e0781a290bb"
E662 = "086ac7721d5a8ea651b00a818edee65d22cf8d4a448006236facec46501ae6a7"
INHERITED = "48978880d5ba2251b3b96f96a551f85b1aec3f1059789761f19a5746fd7c8f0d"
ARRAY_CEILING, WALL, GPU_CAP = 2**19, 1800, 96 * 2**30
TIMING = (
    "model_load_and_fixed_setup_s", "actual_capture_and_plan_s",
    "max_complete_family_capture_and_plan_s", "technical_replay_s",
    "worst_raw_b8_including_compact_s", "worst_weighted_b8_including_materialization_and_compact_s",
)
CANARIES = (
    "stock_2d_vs_4d_rows", "stock_repeat_rows", "physical_repeat_rows", "capture_returning_none_rows",
    "same_world_early_rows", "same_world_late_rows", "pristine_reload_rows",
    "raw_edited_probe_rows", "weighted_edited_probe_rows", "weighted_edited_repeat_rows",
)
DOSE_FIELDS = {
    "raw_groups", "weighted_groups", "joint_menu_groups", "engagement", "complete_layouts",
    "unmerged_states", "merged_states", "denominator_exponent_histogram", "merged_support_histogram",
    "source_stratum_order_sha256", "represented_state_plan_sha256", "raw_wide_bands",
    "weighted_wide_bands", "host_and_issued_bits_prechecked",
    "every_coordinate_exact_centroid_and_partition_checked",
}
TECH_FIELDS = {
    "status", "arms", "geometry", "full_logit_canaries", "cross_query_prefix_pairs", "cross_layout_prefix_pairs",
    "all_host_issued_and_off_band_bits_checked", "layer", "mask_sha256", "dose", "call_plan", "timing",
    "weighted_projection_calls", "assessment_projected_seconds", "effective_reserved_cap_bytes",
    "technical_peak_reserved_bytes", "tf32", "full_vocab_or_hidden_archived", "compiled_renderer",
    "support_metadata_sha256",
}
SCORE_FIELDS = {
    "status", "technical_sha256", "arms", "axes", "compact", "candidate_column_order", "raw_score_calls",
    "weighted_score_calls", "total_b8_calls", "elapsed_seconds", "peak_reserved_bytes",
    "full_vocab_or_hidden_archived",
}
GRADE_FILES = {
    "grade_e663.py", "science_e663.py", "grade_base_e654.py", "fixture_grade_e663.py",
    "grade-generated-e663.safe.json", "GRADE_ABI_E663.md",
}
COLLISIONS = {f"collision_{a}_{b}" for a, b in combinations(range(5), 2)}
RAW_RADIUS = {f"{k}_{i}_ceiling_nano" for k in ("point_relative_square", "orthogonal_relative_square")
              for i in range(3)}
WEIGHT_RADIUS = {"expected_relative_square_ceiling_nano", "maximal_relative_square_ceiling_nano"}
CELLS = tuple("".join(map(str, cell)) for cell in base.STRATA)
ROLES = science.ROLES
need, equals, pin, canonical = base.need, base.equals, base.pin, base.canonical


def projection(timing, projection_calls, role):
    need(type(timing) is dict and set(timing) == set(TIMING)
         and all(type(v) in (int, float) and math.isfinite(v) and 0 < v < WALL for v in timing.values())
         and type(projection_calls) is int and 256 <= projection_calls <= science.MAX_SUPPORTS,
         "exact-finite-six-clock-registered-projection")
    setup, capture, max_family, technical, raw, weighted = (timing[key] for key in TIMING)
    need(max_family <= capture <= ROLES[role] * max_family * (1 + 1e-12),
         "complete-per-family-capture-clock")
    result = 1.25 * (setup + max(capture, 128 * max_family) + technical + 2304 * raw
                     + projection_calls * weighted)
    need(math.isfinite(result), "engineering-projection-finite")
    return result


def call_plan(role, supports):
    if role == "commissioning":
        return {"capture_b8": 128, "technical_b8": 160, "raw_score_b8": 128,
                "weighted_score_b8": 0, "total": 416, "hard_cap": 416}
    need(type(supports) is int and 256 <= supports <= science.MAX_SUPPORTS,
         "bounded-complete-assessment-stencil-calls")
    return {"capture_b8": 256, "technical_b8": 160, "raw_score_b8": 2304,
            "weighted_score_b8": supports, "total": 2720 + supports, "hard_cap": 8192}


def roster(role):
    n = ROLES[role]

    def hash_tag(tag, i):
        return sha256(f"{DOMAIN}|{tag}|{role}|{i}".encode("ascii")).hexdigest()

    family_sha = sha256("".join(hash_tag("family", i) + "\n" for i in range(n)).encode("ascii")).hexdigest()
    order = sorted(range(n), key=lambda i: (hash_tag("cell", i), i))
    strata = np.empty((n, 3), dtype=np.int8)
    for rank, i in enumerate(order):
        strata[i] = base.STRATA[rank // (n // 8)]
    strata_sha = sha256("".join("".join(map(str, cell)) + "\n" for cell in strata).encode("ascii")).hexdigest()
    return family_sha, strata_sha, strata


def split_counts(rows, band_keys, strata_keys, count, kind):
    need(type(rows) is dict and set(rows) == set(band_keys) | set(strata_keys), "exact-engagement-group-roster")
    band_n, stratum_n = 8 * count, 2 * count
    for key, row in rows.items():
        declared = band_n if key in band_keys else stratum_n
        need(type(row) is dict and row.get("covered") == declared and
             type(row.get("qualified")) is int and 0 <= row["qualified"] <= declared,
             "complete-engagement-denominators")
        required = {"covered", "qualified"}
        if kind == "raw":
            required |= {"zero", "signed_zero_only", "endpoint_signed_zero_differences"} | COLLISIONS
            extras = RAW_RADIUS
        elif kind == "weighted":
            required |= {"zero", "signed_zero_only"} | WEIGHT_RADIUS
            extras = set()
        else:
            extras = set()
        need(required <= set(row) <= required | extras and
             all(type(v) is int and v >= 0 for v in row.values()), "exact-engagement-count-schema")
        if kind != "joint":
            need(row["qualified"] <= declared - row["zero"]
                 and row["signed_zero_only"] <= row["zero"], "nonzero-geometry-qualifications")
        if kind == "weighted":
            limit = 3_906_250
            largest = row["maximal_relative_square_ceiling_nano"]
            need(row["expected_relative_square_ceiling_nano"] <= largest and
                 (row["qualified"] + row["zero"] != declared or largest <= limit),
                 "weighted-maximum-radius-and-expected-radius")
        if kind == "raw":
            need(all(row[key] <= declared for key in COLLISIONS), "bounded-bitwise-collision-count")
            if row["qualified"] + row["zero"] == declared:
                need(all(row.get(k, 0) <= 2_500_000 for k in RAW_RADIUS), "qualified-raw-radius-summary")
    by_band = all(100 * rows[key]["qualified"] >= 95 * band_n for key in band_keys)
    by_strata = all(100 * rows[key]["qualified"] >= 90 * stratum_n for key in strata_keys)
    return {"by_position": by_band, "by_stratum": by_strata, "pass": by_band and by_strata}


def histogram(hist, n, minimum, maximum):
    need(type(hist) is dict and bool(hist), "complete-dyadic-geometry-histogram")
    values = {}
    for key, count in hist.items():
        need(type(key) is str and key.isascii() and key.isdigit() and len(key) <= 3
             and key == str(int(key)) and minimum <= int(key) <= maximum
             and type(count) is int and 1 <= count <= n, "bounded-canonical-histogram-cell")
        values[int(key)] = count
    need(sum(values.values()) == n, "histogram-complete-layout-sum")
    return values


def dose_contract(dose, role, strata_sha):
    n = ROLES[role]
    need(type(dose) is dict and set(dose) == DOSE_FIELDS, "exact-technical-dose-field-roster")
    equals({k: dose[k] for k in ("complete_layouts", "source_stratum_order_sha256",
                                "host_and_issued_bits_prechecked", "every_coordinate_exact_centroid_and_partition_checked")},
           {"complete_layouts": 2*n, "source_stratum_order_sha256": strata_sha,
            "host_and_issued_bits_prechecked": True, "every_coordinate_exact_centroid_and_partition_checked": True},
           "exact-geometry-state-centroid-and-strata-commitments")
    need(pin(dose["represented_state_plan_sha256"]), "preoutput-represented-state-plan-hash")
    for k, limit in (("raw_wide_bands", 32*n), ("weighted_wide_bands", 16*n)):
        need(type(dose[k]) is int and 0 <= dose[k] <= limit, "finite-wide-fallback-census")

    depths = histogram(dose["denominator_exponent_histogram"], 2*n, 0, science.MAX_DEPTH)
    sizes = histogram(dose["merged_support_histogram"], 2*n, 1, science.MAX_DEPTH+1)
    unmerged = sum((d+1)*total for d, total in depths.items())
    merged = sum(s*total for s, total in sizes.items())
    need(type(dose["unmerged_states"]) is int and type(dose["merged_states"]) is int
         and dose["unmerged_states"] == unmerged and dose["merged_states"] == merged <= unmerged,
         "exact-basis-and-merged-support-census")
    if role == "assessment":
        need(merged <= science.MAX_SUPPORTS, "registered-assessment-live-support-ceiling")

    kinds = ("menu", "neutral")
    bands = tuple(f"{x}:{k}" for x, k in product(base.LAYOUTS, kinds))
    strata = tuple(f"{x}:{k}" for x, k in product(CELLS, kinds))
    raw, weighted, joint = (dose[k] for k in ("raw_groups", "weighted_groups", "joint_menu_groups"))
    engagement = {
        "raw": split_counts(raw, bands, strata, n, "raw"),
        "weighted": split_counts(weighted, base.LAYOUTS, CELLS, n, "weighted"),
        "joint": split_counts(joint, base.LAYOUTS, CELLS, n, "joint"),
    }
    for key, both in joint.items():
        raw_menu = raw[key + ":menu"]
        weight = weighted[key]
        need(raw_menu["zero"] == weight["zero"]
             and raw_menu["signed_zero_only"] == weight["signed_zero_only"]
             and max(0, raw_menu["qualified"] + weight["qualified"] - both["covered"])
             <= both["qualified"] <= min(raw_menu["qualified"], weight["qualified"]),
             "correct-shared-menu-denominator-and-joint-intersection")
    for k in kinds:
        fields = ("qualified", "zero", "signed_zero_only", "endpoint_signed_zero_differences", *sorted(COLLISIONS))
        for field in fields:
            need(sum(raw[f"{b}:{k}"][field] for b in base.LAYOUTS)
                 == sum(raw[f"{c}:{k}"][field] for c in CELLS), "raw-geometry-cross-partition-totals")
    for table, fields in ((weighted, ("qualified", "zero", "signed_zero_only")), (joint, ("qualified",))):
        for field in fields:
            need(sum(table[b][field] for b in base.LAYOUTS) == sum(table[c][field] for c in CELLS),
                 "weighted-and-joint-geometry-cross-partition-totals")
    equals(dose["engagement"], engagement, "independent-registered-exact-engagement")
    return {name: value["pass"] for name, value in engagement.items()}


def parent_gate(parent):
    required = {
        "study": "kam-e642-menu-equal-dose-v1", "status": "assessment-graded", "role": "assessment",
        "complete": True, "stage_sha256": E644_STAGE, "source_sha256": E644_SOURCE, "families": 128,
        "views": 2048, "technical_pass": True, "stock_pass": True, "stock_floor": 96,
        "match_engagement_passed": True, "keys_stayed_local": True,
        "complete_compact_inputs_authenticated_before_key": True, "row_scores_or_targets_emitted": False,
        "classification": "below-one-logit",
    }
    equals({k: parent.get(k) for k in required}, required, "registered-e644-complete-physical-parent")
    need(type(parent.get("stock_strict_both_layout_all_sixteen")) is int
         and 96 <= parent["stock_strict_both_layout_all_sixteen"] <= 128
         and parent.get("decision", {}).get("adjusted_lower_all_first_seven_positive") is True
         and parent.get("decision", {}).get("excludes_one_logit_at_this_dose") is True,
         "registered-e644-physical-parent-scope")


def commissioning_gate(grade, stage_sha, source_sha):
    family, cell, _ = roster("commissioning")
    required = {
        "study": STUDY, "status": "commissioning-graded", "role": "commissioning", "complete": True,
        "stage_sha256": stage_sha, "source_sha256": source_sha, "protocol_sha256": PROTOCOL,
        "registration_sha256": REGISTRATION, "e644_grade_sha256": E644, "families": 64, "views": 1024,
        "technical_pass": True, "stock_floor": 48, "stock_pass": True, "assessment_engineering_fit": True,
        "raw_engagement_passed": True, "weighted_engagement_passed": True, "joint_engagement_passed": True,
        "match_engagement_passed": True, "weighted_projection_calls": 5472,
        "keys_stayed_local": True, "complete_compact_inputs_authenticated_before_key": True,
        "row_scores_or_targets_emitted": False, "roster_sha256": family, "source_stratum_order_sha256": cell,
    }
    equals({k: grade.get(k) for k in required}, required, "independent-positive-e663-commissioning-gate")
    for field in ("worker_receipt_sha256", "owner_receipt_sha256", "technical_sha256", "score_sha256",
                  "compact_sha256", "prompt_sha256", "support_metadata_sha256"):
        need(pin(grade.get(field)), "commissioning-complete-physical-commitments")
    stock = grade.get("stock_strict_both_layout_all_sixteen")
    need(type(stock) is int and 48 <= stock <= 64, "positive-independent-commission-stock-floor")
    need(grade["assessment_projected_seconds"] == projection(grade["engineering_timing"], 5472, "commissioning")
         < WALL, "strict-independent-commissioning-time")


def read_doc(path, expected, label):
    need(path.is_absolute() and path.parent.resolve(strict=True) == path.parent, "canonical-receipt-location")
    return base.parse_doc(base.authenticated(path, expected, 262_144, label, private=True))


def physical_common(args, worker):
    family, _, _ = roster(args.role)
    need(all(pin(x) for x in (args.stage_sha256, args.source_sha256, args.worker_sha256, worker.get("prompt_sha256")))
         and worker.get("family_roster_sha256") == family, "complete-independent-blind-worker-pins-and-family-roster")
    return {
        "study": STUDY, "role": args.role, "stage_sha256": args.stage_sha256, "source_sha256": args.source_sha256,
        "e663_protocol_sha256": PROTOCOL, "e663_registration_sha256": REGISTRATION,
        "e644_safe_assessment_sha256": E644, "e659_generated_census_sha256": E659,
        "e662_generated_census_sha256": E662, "commissioning_grade_sha256": args.commissioning_grade_sha256,
        "worker_sha256": args.worker_sha256, "prompt_sha256": worker["prompt_sha256"],
        "family_roster_sha256": family, "families": ROLES[args.role], "batch_size": 8, "width": 68,
        "backend": base.BACKEND, "runtime": base.RUNTIME, "model": base.MODEL, "keys_opened": False,
    }


def support_metadata_sha(packet):
    return sha256(b"kam-e663-support-metadata-v1\n" + packet["support_indptr"].tobytes()
                  + packet["denominator_exponent"].tobytes() + packet["basis_membership"].tobytes()).hexdigest()


def compact_read(root, expected, entry, role, supports):
    schema = science.compact_schema(role, supports)
    metadata = {k: v | {"dtype": "u1" if v["dtype"] == "|u1" else v["dtype"]} for k, v in schema.items()}
    need(type(entry) is dict and set(entry) == {"file", "sha256", "bytes", "arrays"},
         "exact-complete-compact-seal")
    equals({k: entry[k] for k in ("file", "sha256", "arrays")},
           {"file": "compact.private.npz", "sha256": expected, "arrays": metadata}, "locked-compact-schema")
    length = sum(math.prod(v["shape"]) * np.dtype(v["dtype"]).itemsize for v in schema.values())
    need(type(entry["bytes"]) is int and length < entry["bytes"] <= min(ARRAY_CEILING, length + 4096),
         "fixed-compact-byte-ceiling")
    raw = base.authenticated(root / "compact.private.npz", expected, entry["bytes"], "compact", private=True)
    need(len(raw) == entry["bytes"], "complete-compact-authenticated-byte-count")
    packet = {}
    with ZipFile(BytesIO(raw)) as archive:
        items = archive.infolist()
        need([item.filename for item in items] == [name + ".npy" for name in schema],
             "canonical-exact-ordered-npz-members")
        for (name, v), item in zip(schema.items(), items, strict=True):
            shape, dtype = tuple(v["shape"]), v["dtype"]
            payload = math.prod(shape) * np.dtype(dtype).itemsize
            need(item.compress_type == ZIP_STORED and not item.flag_bits & 1
                 and payload < item.file_size <= payload + 1024 and item.compress_size == item.file_size,
                 "bounded-uncompressed-unencrypted-array-member")
            member = BytesIO(archive.read(item))
            need(np.lib.format.read_magic(member) == (1, 0), "exact-npy-header-version")
            found_shape, fortran, found_dtype = np.lib.format.read_array_header_1_0(member, max_header_size=1024)
            need(found_shape == shape and found_dtype.str == dtype and not fortran, "exact-npy-header-dtype-and-axes")
            body = member.read(payload + 1)
            need(len(body) == payload and member.tell() == item.file_size, "exact-npy-payload-length")
            packet[name] = np.frombuffer(body, dtype=dtype).reshape(shape)
    plans, census = science.validate_packet(role, packet, supports)
    return packet, plans, census


def admit_scores(args, worker):
    root = args.scores
    need(root.is_absolute() and root.resolve(strict=True) == root and root.is_dir()
         and {path.name for path in root.iterdir()} == {"technical.safe.json", "score.safe.json", "compact.private.npz"},
         "closed-canonical-physical-directory")
    tech = read_doc(root / "technical.safe.json", args.technical_sha256, "technical-receipt")
    score = read_doc(root / "score.safe.json", args.score_sha256, "score-receipt")
    common = physical_common(args, worker)
    need(set(tech) == set(common) | TECH_FIELDS and set(score) == set(common) | SCORE_FIELDS,
         "exact-full-receipt-rosters")
    n = ROLES[args.role]
    arms = list(science.ARMS[:1] if args.role == "commissioning" else science.ARMS)
    expected_technical = common | {
        "status": "technical-pass", "arms": arms, "geometry": base.GEOMETRY,
        "full_logit_canaries": dict.fromkeys(CANARIES, 128), "cross_query_prefix_pairs": 8*n,
        "cross_layout_prefix_pairs": 8*n, "all_host_issued_and_off_band_bits_checked": True,
        "layer": 16, "mask_sha256": base.causal_mask_hash(), "tf32": False,
        "full_vocab_or_hidden_archived": False,
    }
    equals({k: tech[k] for k in expected_technical}, expected_technical,
           "exact-pinned-mask-position-and-stock-physical-canaries")
    _, strata_sha, _ = roster(args.role)
    engagement = dose_contract(tech["dose"], args.role, strata_sha)
    actual_supports = tech["dose"]["merged_states"] if args.role == "assessment" else 0
    plan = call_plan(args.role, actual_supports)
    expected_projection = 5472 if args.role == "commissioning" else actual_supports
    equals(tech["call_plan"], plan, "exact-complete-live-B8-plan")
    equals(tech["weighted_projection_calls"], expected_projection, "exact-physical-projection-support-count")
    seconds = projection(tech["timing"], expected_projection, args.role)
    need(tech["assessment_projected_seconds"] == seconds < WALL, "strict-pre-score-time-admission")
    cap, tech_peak, peak = (tech["effective_reserved_cap_bytes"], tech["technical_peak_reserved_bytes"],
                            score["peak_reserved_bytes"])
    need(all(type(x) is int for x in (cap, tech_peak, peak)) and 0 < tech_peak <= peak <= cap <= GPU_CAP,
         "single-device-all-phase-reservation-caps")
    renderer = tech["compiled_renderer"]
    need(type(renderer) is dict and set(renderer) == {"compiler", "library_sha256"}
         and type(renderer["compiler"]) is str and 1 <= len(renderer["compiler"]) <= 200
         and renderer["compiler"].isascii() and renderer["compiler"].isprintable()
         and pin(renderer["library_sha256"]) and pin(tech["support_metadata_sha256"]),
         "locked-compiled-executable-and-support-metadata")

    expected_score = common | {
        "status": "complete-keyless-compact-score", "technical_sha256": args.technical_sha256,
        "arms": arms, "axes": base.AXES, "candidate_column_order": "ascending-token-id",
        "raw_score_calls": plan["raw_score_b8"], "weighted_score_calls": plan["weighted_score_b8"],
        "total_b8_calls": plan["total"], "full_vocab_or_hidden_archived": False,
    }
    equals({k: score[k] for k in expected_score}, expected_score, "complete-axis-and-call-score-seal")
    need(base.positive_seconds(score["elapsed_seconds"]) and score["elapsed_seconds"] < WALL,
         "completed-score-under-live-application-cap")
    packet, records, census = compact_read(root, args.compact_sha256, score["compact"], args.role, actual_supports)
    if args.role == "assessment":
        equals(census, {k: tech["dose"][k] for k in census}, "exact-compact-and-technical-dyadic-census")
        need(support_metadata_sha(packet) == tech["support_metadata_sha256"], "exact-pre-score-basis-metadata-hash")
    return packet, records, tech, score, engagement


def grade_with_owner(args, source, worker, worker_rows):
    # The only owner key call follows full source, technical, plan and array admission.
    packet, records, technical, score, engagement = admit_scores(args, worker)
    _, rows = source.load_owner(args.owner, args.owner_receipt_sha256, worker, args.worker_sha256, worker_rows,
                                tokenizer_dir=args.tokenizer)
    target, strata = base.owner_truth(rows, worker_rows, args.role)
    family, strata_sha, expected_strata = roster(args.role)
    need(np.array_equal(strata, expected_strata), "independently-checked-ordered-owner-strata")
    data = science.scientific(args.role, packet, records, target, strata, engagement)
    return {
        "study": STUDY, "status": args.role + "-graded", "role": args.role, "complete": True,
        "stage_sha256": args.stage_sha256, "source_sha256": args.source_sha256, "protocol_sha256": PROTOCOL,
        "registration_sha256": REGISTRATION, "e644_grade_sha256": E644,
        "commissioning_grade_sha256": args.commissioning_grade_sha256,
        "families": ROLES[args.role], "views": 16 * ROLES[args.role],
        "technical_pass": True, "assessment_engineering_fit": True,
        "raw_engagement_passed": engagement["raw"], "weighted_engagement_passed": engagement["weighted"],
        "joint_engagement_passed": engagement["joint"], "match_engagement_passed": all(engagement.values()),
        "weighted_projection_calls": technical["weighted_projection_calls"],
        "assessment_projected_seconds": technical["assessment_projected_seconds"],
        "engineering_timing": technical["timing"], "worker_receipt_sha256": args.worker_sha256,
        "owner_receipt_sha256": args.owner_receipt_sha256, "technical_sha256": args.technical_sha256,
        "score_sha256": args.score_sha256, "compact_sha256": args.compact_sha256,
        "prompt_sha256": worker["prompt_sha256"], "roster_sha256": family, "source_stratum_order_sha256": strata_sha,
        "support_metadata_sha256": technical["support_metadata_sha256"],
        "dose_aggregate": technical["dose"], "physical_application_seconds": score["elapsed_seconds"],
        "physical_peak_reserved_bytes": score["peak_reserved_bytes"], "keys_stayed_local": True,
        "complete_compact_inputs_authenticated_before_key": True, "row_scores_or_targets_emitted": False,
    } | data


def grade(args, source):
    ancestor = args.e644_safe
    need(ancestor.is_absolute() and ancestor.resolve(strict=True) == ancestor, "canonical-e644-safe-parent")
    parent_gate(base.doc(ancestor, E644, "authenticated-e644-assessment-safe"))
    need(source.stage(args.source_sha256) == args.source_sha256, "committed-independent-source-stage")
    if args.role == "assessment":
        need(args.commissioning_grade is not None and pin(args.commissioning_grade_sha256),
             "prior-positive-independent-commissioning-pin")
        earlier = read_doc(args.commissioning_grade, args.commissioning_grade_sha256, "commissioning-grade")
        commissioning_gate(earlier, args.stage_sha256, args.source_sha256)
    else:
        need(args.commissioning_grade is None and args.commissioning_grade_sha256 is None, "closed-assessment-role")
    authority = source.scope_gate(args.role, stage_sha256=args.stage_sha256, source_sha256=args.source_sha256,
                                  commissioning_grade=args.commissioning_grade,
                                  commissioning_grade_sha256=args.commissioning_grade_sha256)
    need(authority == args.commissioning_grade_sha256, "same-source-and-owner-role-admission")
    worker, rows = source.load_worker(args.worker, args.worker_sha256, stage_sha256=args.stage_sha256,
                                      role=args.role, commissioning_grade_sha256=args.commissioning_grade_sha256)
    expected = {
        "study": STUDY, "stage_sha256": args.stage_sha256, "source_sha256": args.source_sha256, "role": args.role,
        "protocol_sha256": PROTOCOL, "registration_sha256": REGISTRATION, "e644_grade_sha256": E644,
        "commissioning_grade_sha256": args.commissioning_grade_sha256,
    }
    equals({k: worker.get(k) for k in expected}, expected, "exact-source-worker-identity-and-authorized-role")
    return grade_with_owner(args, source, worker, rows)


def manifest_members(path, expected):
    raw = base.authenticated(path, expected, 32_768, "assembled-manifest")
    roster = {}
    for line in raw.decode("ascii").splitlines():
        stamp, name = line.split("  ", 1)
        member = Path(name)
        need(pin(stamp) and not member.is_absolute() and ".." not in member.parts and member.as_posix() == name
             and name not in roster, "bounded-canonical-manifest-member")
        roster[name] = stamp
    return roster


def assembled_grade_stage(root, stage_pin, source_pin):
    full = manifest_members(root / "E663_STAGE.sha256", stage_pin)
    fixed = {"PROSPECTIVE_E663.md": PROTOCOL, "REGISTRATION_E663.json": REGISTRATION,
             "ABI_E663.md": ABI, "source/grade_base_e654.py": INHERITED, "source/E663_SOURCE.sha256": source_pin}
    required = set(fixed) | {f"source/{name}" for name in GRADE_FILES | {
        "E663_GRADE.sha256", "source_e663.py", "E663_SOURCE.sha256", "run_e663.py", "E663_PHYSICAL.sha256"}}
    need(required <= set(full) and all(full[k] == v for k, v in fixed.items()), "bound-assembled-owner-and-engine-pins")
    for name in sorted(required):
        member = root / name
        need(member.resolve(strict=True) == member, "canonical-bounded-assembled-leaf")
        base.authenticated(member, full[name], 262_144, "assembled-leaf")
    independent = manifest_members(root / "source/E663_GRADE.sha256", full["source/E663_GRADE.sha256"])
    need(independent == {name: full["source/" + name] for name in GRADE_FILES},
         "exact-independent-owner-grader-source-seal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=ROLES, required=True)
    for name in ("worker", "owner", "scores", "tokenizer", "e644-safe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("stage", "source", "worker", "owner-receipt", "technical", "score", "compact"):
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--commissioning-grade", type=Path)
    parser.add_argument("--commissioning-grade-sha256")
    args = parser.parse_args()
    try:
        assembled_grade_stage(HERE.parent, args.stage_sha256, args.source_sha256)
        import source_e663 as source

        parent = args.output.parent
        need(args.output.is_absolute() and parent.resolve(strict=True) == parent and
             not args.output.exists() and not args.output.is_symlink() and
             stat.S_IMODE(parent.stat().st_mode) == 0o700 and parent.stat().st_uid == os.geteuid(),
             "fresh-owner-only-safe-grade-output")
        raw = canonical(grade(args, source))
        fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        print(sha256(raw).hexdigest())
    except base.Rejected as error:
        parser.exit(2, f"e663-owner-grade-stop: {error}\n")
    except (OSError, ValueError, UnicodeError, KeyError, TypeError, BadZipFile, ImportError, OverflowError):
        parser.exit(2, "e663-owner-grade-stop: malformed-bounded-input\n")


if __name__ == "__main__":
    main()
