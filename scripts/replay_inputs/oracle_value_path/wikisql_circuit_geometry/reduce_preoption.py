"""Reduce the three private WikiSQL pre-option patch tapes to aggregate statistics."""

from argparse import ArgumentParser
from collections import defaultdict
import math
import os
from pathlib import Path

import numpy as np

from donor_order import finite_pair
from native_intervene import is_digest
from preoption_patch import (
    BOUNDARY_PROTOCOL, DONORS, HELD_PAIRS, LANES, LAYERS, PROTOCOL, RECIPIENTS, SEEDS,
    STRICT_LAYOUT_SHA256, follows, owner_directory, read_json, signed_contrast, write_json,
)


DRAWS = 20_000
BOOTSTRAP_SEED = 681207
PRIMARY = "flash_to_protected"
LAYER_KEYS = tuple(map(str, LAYERS))
NORM_FLAGS = ("within_one_percent_raw_norm", "within_one_percent_result_norm",
              "result_norm_compatible_in_real_geometry")
NORM_FIELDS = ("issued_over_raw_norm", "cosine_to_flash_delta", "sham_result_relative_norm_error")
REFERENCE_PINS = ("flash_reference_sha256", "protected_reference_sha256", "residual_reference_sha256")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def collect_norms(audits, row):
    require(row.get("selected_rows") == 1, "geometric control does not use the registered single row")
    for flag in NORM_FLAGS:
        pair = row[flag]
        require(len(pair) == 2 and all(type(value) is bool for value in pair), "invalid geometric control flags")
        audits[flag].extend(pair)
    for field in NORM_FIELDS:
        pair = row[field]
        require(len(pair) == 2 and all(value is None or (type(value) in (int, float) and math.isfinite(value))
                                      for value in pair), "nonfinite geometric control statistic")
        audits[field].extend(pair)


def sample_lane(row, role, lane, expected, stock, audits):
    raw, control = row["raw"], row["control"]
    require(set(raw) == set(DONORS) and set(control) == set(RECIPIENTS)
            and all(finite_pair(pair) for pair in (*raw.values(), *control.values())),
            "donor and control rows require both mirrors in every condition")
    donor_policy, target_policy = LANES[lane]
    if donor_policy == target_policy:
        require(raw[role] == control[role] == stock[target_policy], "same-mode self scores fail exact stock replay")
    donor, control_donor = signed_contrast(raw, expected), signed_contrast(control, expected)
    raw_strict = {key: follows(raw[key], expected[key]) for key in DONORS}
    control_strict = {key: follows(control[key], expected[key]) for key in RECIPIENTS}
    require(row["donor_fact_recipient_signed"] == donor and row["control_fact_recipient_signed"] == control_donor
            and row["raw_strict_both"] == raw_strict and row["control_strict_both"] == control_strict,
            "stored signed or strict patch outcomes do not replay from raw margins")
    for donor_role in RECIPIENTS:
        collect_norms(audits, row["diagnostics"][donor_role]["control"])
    difference = [a - b for a, b in zip(raw["sham"], raw["factual"], strict=True)]
    signed_sham = [d * (2 * target - 1) for d, target in zip(difference, expected["factual"], strict=True)]
    return {
        "raw_donor_fact": np.mean(donor), "geometric_sham_donor_fact": np.mean(control_donor),
        "treatment_minus_geometric_sham": np.mean(np.subtract(donor, control_donor)),
        "source_sham_same_answer_even": np.mean(signed_sham),
        "source_sham_letter_margin_even": np.mean(difference),
    }, {"raw": raw_strict, "geometric_sham": control_strict}


def collect(tapes, labels, identity, boundary):
    require(tuple(tape["seed"] for tape in tapes) == SEEDS and len(labels) == HELD_PAIRS
            and len({row["id"] for row in labels}) == HELD_PAIRS
            and len({row["family"] for row in labels}) == HELD_PAIRS,
            "the frozen fit and independent source-family roster is incomplete")
    require(len({tape["job_id"] for tape in tapes}) == len(SEEDS), "fit tapes must have separate terminal job receipts")
    measures, strict, audits, geometry = defaultdict(list), defaultdict(lambda: defaultdict(list)), defaultdict(
        lambda: defaultdict(list)), defaultdict(list)
    coordinates = None
    for tape in tapes:
        require(all(tape.get(key) == val for key, val in identity.items())
                and tape.get("protocol") == PROTOCOL and tape["paired_components"] == HELD_PAIRS
                and tuple(tape["layers"]) == LAYERS and tuple(tape["policies"]) == tuple(LANES)
                and tape["exact_native_mirror_and_stock_replay"] is True
                and all(is_digest(tape[key]) for key in (*REFERENCE_PINS, "adapter_sha256"))
                and str(tape["job_id"]).isdecimal(), "unbound or incomplete pre-option fit tape")
        planes = [(row["width"], row["preoption"]) for row in tape["records"]]
        require(coordinates is None or coordinates == planes, "pre-option coordinates differ between fitted seeds")
        coordinates = planes
        for row, label in zip(tape["records"], labels, strict=True):
            expected = {world["role"]: world["expected"] for world in label["worlds"]}
            require(row["id"] == label["id"] and row["family"] == label["family"] and row["expected"] == expected
                    and set(expected) == set(DONORS) and expected["factual"] in ([0, 1], [1, 0])
                    and expected["factual"] == expected["sham"] == expected["changed"][::-1]
                    and row["width"] == label["geometries"]["aligned_short"]["width"]
                    and type(row["preoption"]) is int and 0 <= row["preoption"] < row["width"] - 1
                    and row["mirror_boundary_words_exact"] is True and set(row["recipients"]) == set(RECIPIENTS)
                    and set(row["fact_geometry"]) == set(LAYER_KEYS), "pre-option source or mirror alignment differs")
            for layer in LAYER_KEYS:
                geometry[layer].append(row["fact_geometry"][layer])
            for role in RECIPIENTS:
                item = row["recipients"][role]
                stock = item["stock"]
                require(item["answer_margin_replay_exact"] is True and set(item["layers"]) == set(LAYER_KEYS)
                        and set(stock) == {"flash", "protected"} and all(map(finite_pair, stock.values())),
                        "the archived downstream patch replay or stock scope differs")
                for layer in LAYER_KEYS:
                    layer_record = item["layers"][layer]
                    require(layer_record["self_exact"] is True and set(layer_record["lanes"]) == set(LANES),
                            "pre-option self replay or control policy differs")
                    for lane in LANES:
                        key = (layer, lane)
                        values, counts = sample_lane(layer_record["lanes"][lane], role, lane, expected, stock, audits[key])
                        measures[key].append(values)
                        for kind, donors in counts.items():
                            for donor, value in donors.items():
                                strict[key][kind, donor].append(value)
    prefix, suffix = zip(*((position + 1, width - position - 1) for width, position in coordinates), strict=True)
    require(boundary["causal_prefix_length_range"] == [min(prefix), max(prefix)]
            and boundary["tokens_after_boundary_range"] == [min(suffix), max(suffix)],
            "sealed CPU boundary and GPU tape coordinates disagree")
    return measures, strict, audits, geometry


def estimate(values, draws):
    data = np.asarray(values, np.float64).reshape(len(SEEDS), HELD_PAIRS, len(RECIPIENTS)).mean(axis=2)
    require(np.isfinite(data).all(), "nonfinite per-fit patch contrast")
    questions = data.mean(axis=0)
    mean = float(questions.mean())
    samples = questions[draws].mean(axis=1)
    return {"mean": mean, "mean_by_seed": data.mean(axis=1).tolist(),
            "paired_95_interval": np.quantile(samples, (.025, .975)).tolist()}, samples - mean


def strict_report(counts):
    result = {}
    for (kind, donor), values in counts.items():
        data = np.asarray(values, dtype=bool).reshape(len(SEEDS), HELD_PAIRS, len(RECIPIENTS))
        result.setdefault(kind, {})[donor] = {"both_mirrors_correct": int(data.sum()),
                                             "both_mirrors_correct_by_seed": data.sum(axis=(1, 2)).tolist(),
                                             "mirror_pairs": int(data.size)}
    return result


def norm_report(audit):
    report = {flag: {"presentations": len(audit[flag]), "pass": sum(audit[flag])} for flag in NORM_FLAGS}
    for name in NORM_FIELDS:
        values = [value for value in audit[name] if value is not None]
        report[name] = {"count": len(values), "undefined": len(audit[name]) - len(values),
                        "median": float(np.median(values)) if values else None,
                        "range_5_95": np.quantile(values, (.05, .95)).tolist() if values else None}
    return report


def plane(rows):
    f_sq, p_sq, dot = (math.fsum(row[field] for row in rows) for field in ("f_sq", "p_sq", "dot_fp"))
    require(all(map(math.isfinite, (f_sq, p_sq, dot))) and f_sq >= 0 and p_sq >= 0
            and abs(dot) <= math.sqrt(f_sq * p_sq) + 1e-8, "invalid cross-policy fact-plane energies")
    parallel = dot / f_sq if f_sq else None
    norm_ratio = math.sqrt(p_sq / f_sq) if f_sq else None
    return {"pooled_flash_fact_energy": f_sq, "pooled_protected_fact_energy": p_sq,
            "pooled_fact_inner_product": dot, "protected_to_flash_norm_ratio": norm_ratio,
            "parallel_component_in_flash_norms": parallel,
            "perpendicular_component_in_flash_norms": math.sqrt(max(0., norm_ratio**2 - parallel**2)) if f_sq else None,
            "cosine": dot / math.sqrt(f_sq * p_sq) if f_sq and p_sq else None}


def summarize(tapes, hashes, labels, identity, boundary):
    measures, strict, audits, geometry = collect(tapes, labels, identity, boundary)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(HELD_PAIRS, size=(DRAWS, HELD_PAIRS))
    reports = {layer: {} for layer in LAYER_KEYS}
    centered_primary = []
    for (layer, lane), observations in measures.items():
        contrasts = {}
        for name in observations[0]:
            contrasts[name], centered = estimate([item[name] for item in observations], draws)
            if lane == PRIMARY and name == "treatment_minus_geometric_sham":
                centered_primary.append(centered)
        reports[layer][lane] = {"contrasts": contrasts, "strict": strict_report(strict[layer, lane]),
                                "geometric_sham_audit": norm_report(audits[layer, lane])}
    half_width = float(np.quantile(np.max(np.abs(centered_primary), axis=0), .95))
    for layer in LAYER_KEYS:
        primary = reports[layer][PRIMARY]["contrasts"]["treatment_minus_geometric_sham"]
        primary["simultaneous_95_interval"] = [primary["mean"] - half_width, primary["mean"] + half_width]
    return {
        "protocol": PROTOCOL, "layout_manifest_sha256": identity["layout_manifest_sha256"],
        "preoption_boundary_sha256": identity["preoption_boundary_sha256"], "seeds": list(SEEDS),
        "jobs": [tape["job_id"] for tape in tapes], "private_tape_sha256_by_seed": dict(zip(map(str, SEEDS), hashes, strict=True)),
        "reference_sha256_by_seed": {str(tape["seed"]): {key: tape[key] for key in (*REFERENCE_PINS, "adapter_sha256")}
                                      for tape in tapes},
        "paired_components": HELD_PAIRS, "mirrors_per_recipient": 2, "recipient_world_count": len(RECIPIENTS),
        "fit_count": len(SEEDS), "mirror_pairs_per_donor_cell": HELD_PAIRS * len(SEEDS) * len(RECIPIENTS),
        "presentations_per_donor_cell": HELD_PAIRS * len(SEEDS) * len(RECIPIENTS) * 2,
        "layers": list(LAYERS), "outcomes_by_layer_and_lane": reports,
        "pooled_cross_policy_fact_plane_by_layer": {layer: plane(rows) for layer, rows in geometry.items()},
        "bootstrap": {"draws": DRAWS, "seed": BOOTSTRAP_SEED,
                      "unit": "whole source component with three fixed fits",
                      "within_component": "equal weight for both recipient worlds and both mirrors within fit",
                      "pointwise": "paired percentile intervals",
                      "simultaneous": "95th percentile of maximum absolute centered bootstrap deviation across the three primary depths",
                      "primary_lane": PRIMARY, "primary_contrast": "treatment_minus_geometric_sham",
                      "simultaneous_half_width": half_width},
        "source_sham_definition": {"same_answer_even": "average sham-minus-factual donor margin signed to the factual answer in each recipient order",
                                   "letter_margin_even": "same margin difference averaged without recipient sign"},
        "audit": {"exact_native_mirror_and_stock_replay": True, "exact_self_and_downstream_answer_control": True,
                  "ties_fail_strict_correctness": True, "retained_all_norm_match_outcomes": True,
                  "norm_scope": "real-geometry feasibility and measured BF16 controls, including zero-dose rows"},
        "scope": "single-position pre-option development replay on the reused strict WikiSQL pairs; "
                 "within-model lanes are separately reported controls",
    }


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--layout-stage", type=Path)
    parser.add_argument("--boundary-receipt", type=Path)
    args = parser.parse_args()
    stage, layout_stage = args.stage, args.layout_stage or args.stage
    owner_directory(stage)
    owner_directory(layout_stage)
    layout, layout_sha = read_json(layout_stage / "short.safe.json")
    key, key_sha = read_json(layout_stage / "short.key.private.json", private=True)
    _, parent_sha = read_json(layout_stage / "layout.safe.json")
    _, gate_sha = read_json(layout_stage / "short_competence.safe.json")
    boundary, boundary_sha = read_json(args.boundary_receipt or stage / "preoption-boundary.safe.json")
    require(layout_sha == STRICT_LAYOUT_SHA256 and key_sha == layout["key_sha256"]
            and boundary["protocol"] == BOUNDARY_PROTOCOL and boundary["layout_manifest_sha256"] == layout_sha
            and boundary["paired_components"] == HELD_PAIRS and boundary["mirrored_option_prefix_exact"] is True
            and boundary["cuda_model_scoring_performed"] is False and boundary["tokenizer_sha256"] == layout["tokenizer_sha256"],
            "pre-option boundary or strict source key does not match the published layout")
    identity = {"layout_manifest_sha256": layout_sha, "layout_key_sha256": key_sha,
                "layout_wire_sha256": layout["wire_sha256"], "parent_layout_sha256": parent_sha,
                "competence_gate_sha256": gate_sha, "tokenizer_sha256": layout["tokenizer_sha256"],
                "preoption_boundary_sha256": boundary_sha}
    tapes, hashes = zip(*(read_json(stage / f"preoption-patch-{seed}.private.json", private=True) for seed in SEEDS),
                        strict=True)
    write_json(stage / "preoption-patch.safe.json", summarize(tapes, hashes, key["rows"], identity, boundary))


if __name__ == "__main__":
    main()
