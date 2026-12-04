"""Release aggregate statistics from the sealed three-fit WikiSQL attention-edge tapes."""

from argparse import ArgumentParser
import math
import os
from pathlib import Path

import numpy as np

from edge_read import source_positions
from native_intervene import BLOCK, HELD_PAIRS, SEEDS, WORLDS, is_digest, read_json
from native_short_intervene import admit_gate
from residual_patch import CONTROL_NORM_RTOL, STRICT_LAYOUT_SHA256, owner_directory, write_json


STUDY = "kam-wikisql-evidence-edge-bundle-v1"
BOUNDARY_PROTOCOL = "kam-wikisql-preoption-boundary-v1"
LAYERS = tuple(range(32))
ARMS = ("flash_removal", "flash_sham", "flash_background", "protected_restore", "protected_sham",
        "protected_background")
POLICIES = ("flash", "protected")
SCORES = (*POLICIES, *ARMS)
SHAMS = {"flash": "flash_sham", "protected": "protected_sham"}
TREATMENTS = {"flash": "flash_removal", "protected": "protected_restore"}
CONTRASTS = {
    "flash_removal_loss_beyond_sham": ("flash_sham", "flash_removal"),
    "protected_restoration_gain_beyond_sham": ("protected_restore", "protected_sham"),
    "flash_removal_loss_from_stock": ("flash", "flash_removal"),
    "protected_restoration_gain_from_stock": ("protected_restore", "protected"),
    "flash_sham_loss_from_stock": ("flash", "flash_sham"),
    "protected_sham_gain_from_stock": ("protected_sham", "protected"),
    "flash_background_loss_from_stock": ("flash", "flash_background"),
    "protected_background_gain_from_stock": ("protected_background", "protected"),
    "flash_removal_loss_beyond_background": ("flash_background", "flash_removal"),
    "protected_restoration_gain_beyond_background": ("protected_restore", "protected_background"),
}
PRIMARY = ("flash_removal_loss_beyond_sham", "protected_restoration_gain_beyond_sham")
DRAWS = 20_000
BOOTSTRAP_SEED = 738139
TARGET = .20
PAIR_COUNT = 2
QUERY_HEADS = 32
REFERENCE_HASHES = ("flash_reference_sha256", "protected_reference_sha256", "adapter_sha256")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric_pair(pair, *, missing=False):
    require(type(pair) is list and len(pair) == PAIR_COUNT
            and all((missing and value is None) or (type(value) in (int, float) and math.isfinite(value))
                    for value in pair), "invalid native mirror pair")
    return pair


def boolean_pair(values):
    require(type(values) is list and len(values) == PAIR_COUNT and all(type(value) is bool for value in values),
            "geometric audit needs both recorded mirror flags")
    return values


def dose(row, receivers, sham):
    # patch_audit was shared with 3D residual edits. On native [B,T,H,D]
    # attention output, its historical field counts changed heads per row.
    changed_heads = row["changed_rows"]
    require(row["selected_rows"] == receivers and len(changed_heads) == PAIR_COUNT
            and all(type(counts) is list and len(counts) == receivers
                    and all(type(count) is int and 0 <= count <= QUERY_HEADS for count in counts)
                    for counts in changed_heads),
            "a native attention dose changed its registered receiver extent")
    raw = numeric_pair(row["raw_l2"])
    issued = numeric_pair(row["issued_l2"])
    require(all(norm >= 0 for norm in (*raw, *issued)), "native displacement norms cannot be negative")
    require(all((norm > 0) == any(counts) for norm, counts in zip(issued, changed_heads, strict=True)),
            "represented attention dose disagrees with its changed-head counts")
    within = boolean_pair(row["within_one_percent_raw_norm"])
    require(within == [abs(a - b) <= CONTROL_NORM_RTOL * b for a, b in zip(issued, raw, strict=True)],
            "represented displacement norm flags differ from the recorded BF16 doses")
    if not sham:
        require(raw == issued, "direct edit issued a displacement different from its proposed native write")
        return {"issued": issued}

    result_within = boolean_pair(row["within_one_percent_result_norm"])
    feasible = boolean_pair(row["result_norm_compatible_in_real_geometry"])
    cosine = numeric_pair(row["cosine_to_flash_delta"], missing=True)
    result_reference = numeric_pair(row["donor_result_norm"])
    result_norm = numeric_pair(row["sham_result_norm"])
    require(all(x >= 0 for x in (*result_reference, *result_norm))
            and all(value is None or -1 - 1e-10 <= value <= 1 + 1e-10 for value in cosine)
            and result_within == [abs(a - b) <= CONTROL_NORM_RTOL * b
                                  for a, b in zip(result_norm, result_reference, strict=True)],
            "represented direction or result-norm flags are inconsistent")
    return {"issued": issued, "local_target": raw, "local_dose_within": within,
            "local_result_norm_within": result_within, "local_real_geometry_feasible": feasible,
            "local_cosine_to_target_displacement": cosine}


def source_record(row, label):
    geometry = label["geometries"]["aligned_short"]
    width, receivers = row["width"], row["receivers"]
    expected = {world["role"]: world["expected"] for world in label["worlds"]}
    require(row["id"] == label["id"] and row["family"] == label["family"]
            and width == geometry["width"] and type(receivers) is int and 0 < receivers < width
            and geometry["question_start"] < width - receivers and set(row["worlds"]) == set(WORLDS)
            and set(expected) == set(WORLDS) and expected["factual"] in ([0, 1], [1, 0])
            and expected["factual"] == expected["sham"] == expected["changed"][::-1],
            "source, mirrors or receiver layout does not match the sealed key")
    sender, background = source_positions(geometry["evidence_blocks"], geometry["foil_blocks"],
                                          geometry["question_start"], BLOCK)
    require(row["senders"] == len(sender) == len(background) and set(range(*geometry["gold_span"])).issubset(sender),
            "sender or background token count differs from its sealed source geometry")
    return expected


def collect(tapes, labels, identity, boundary):
    require(tuple(tape["seed"] for tape in tapes) == SEEDS and len(labels) == HELD_PAIRS
            and len({row["id"] for row in labels}) == len({row["family"] for row in labels}) == HELD_PAIRS,
            "the full fixed paired-fit and source-family roster is required")
    require(len({tape["job_id"] for tape in tapes}) == len(SEEDS), "each fit needs a separate terminal job")
    shape = (len(SEEDS), HELD_PAIRS, len(WORLDS))
    margins = {arm: np.empty((*shape, PAIR_COUNT)) for arm in SCORES}
    dose_roster = (*shape, len(LAYERS), PAIR_COUNT)
    dose_arrays = {}
    for policy in POLICIES:
        dose_arrays[policy] = {name: np.empty(dose_roster) for name in
                               ("issued", "treatment_issued", "local_target", "local_cosine_to_target_displacement")}
        dose_arrays[policy].update({name: np.empty(dose_roster, dtype=bool) for name in
                                    ("local_dose_within", "local_result_norm_within", "local_real_geometry_feasible")})
    coordinates = None
    for fit, tape in enumerate(tapes):
        require(all(tape.get(key) == value for key, value in identity.items()) and tape["study"] == STUDY
                and tape["paired_components"] == HELD_PAIRS and tape["same_value_replay_exact"] is True
                and tape["stock_margins_exact"] is True and str(tape["job_id"]).isdecimal()
                and all(is_digest(tape[field]) for field in REFERENCE_HASHES) and len(tape["records"]) == HELD_PAIRS,
                "unbound, incomplete or incompatible native fit tape")
        dims = [(row["width"], row["senders"], row["receivers"]) for row in tape["records"]]
        require(coordinates is None or coordinates == dims, "native geometry differs between paired fits")
        coordinates = dims
        for item, (row, label) in enumerate(zip(tape["records"], labels, strict=True)):
            expected = source_record(row, label)
            for world_index, role in enumerate(WORLDS):
                key = (fit, item, world_index)
                world = row["worlds"][role]
                require(world["expected"] == expected[role] and set(world["margins"]) == set(SCORES)
                        and set(world["audit"]) == set(ARMS)
                        and all(len(site) == len(LAYERS) for site in world["audit"].values()),
                        "the complete private score and site audit grid must be present for each world")
                sign = 2 * np.asarray(expected[role]) - 1
                for arm in SCORES:
                    margins[arm][key] = sign * numeric_pair(world["margins"][arm])
                for arm in ARMS:
                    for site, audit in enumerate(world["audit"][arm]):
                        sham = arm in SHAMS.values()
                        measured = dose(audit, row["receivers"], sham)
                        pos = (*key, site)
                        if sham:
                            policy = arm.removesuffix("_sham")
                            for field, values in measured.items():
                                dose_arrays[policy][field][pos] = values
                        if arm in TREATMENTS.values():
                            policy = arm.split("_", 1)[0]
                            dose_arrays[policy]["treatment_issued"][pos] = measured["issued"]
    prefix = [width - receivers for width, _, receivers in coordinates]
    suffix = [receivers for _, _, receivers in coordinates]
    require(boundary["causal_prefix_length_range"] == [min(prefix), max(prefix)]
            and boundary["tokens_after_boundary_range"] == [min(suffix), max(suffix)],
            "native receiver extent differs from the sealed pre-option ranges")
    return margins, dose_arrays, coordinates


def estimate(per_fit, draws):
    per_question = per_fit.mean(axis=0)
    mean = float(per_question.mean())
    sampled = per_question[draws].mean(axis=1)
    return {"mean": mean, "mean_by_seed": per_fit.mean(axis=1).tolist(),
            "paired_95_interval": np.quantile(sampled, (.025, .975)).tolist()}, sampled - mean


def accuracy(strict):
    return {"correct": int(strict.sum()), "denominator": strict.size,
            "correct_by_seed": strict.sum(axis=1).tolist(), "denominator_per_seed": strict.shape[1]}


def scores(margins, draws):
    result = {}
    for arm, data in margins.items():
        strict = (data > 0).all(axis=3)
        result[arm] = {
            "mean_signed_margin_factual_and_changed": estimate(data[:, :, :2].mean(axis=(2, 3)), draws)[0],
            "strict_factual_and_changed_both_mirrors": accuracy(strict[:, :, :2].all(axis=2)),
            "strict_all_three_worlds_both_mirrors": accuracy(strict.all(axis=2)),
            "worlds": {role: {"gold_oriented_margin": estimate(data[:, :, i].mean(axis=2), draws)[0],
                               "both_mirrors_strict": accuracy(strict[:, :, i]),
                               "correct_mirrors": accuracy((data[:, :, i] > 0).reshape(len(SEEDS), -1)),
                               "ties_by_seed": (data[:, :, i] == 0).sum(axis=(1, 2)).tolist()}
                       for i, role in enumerate(WORLDS)},
        }
    return result


def numeric_summary(data):
    finite = data[np.isfinite(data)]
    return {"count": int(finite.size), "undefined": int(data.size - finite.size),
            "median": float(np.median(finite)) if finite.size else None,
            "range_5_95": np.quantile(finite, (.05, .95)).tolist() if finite.size else None}


def dose_stats(data):
    nonzero = data["local_target"] > 0
    local_ratio = np.divide(data["issued"], data["local_target"], out=np.full(nonzero.shape, np.nan), where=nonzero)
    actual_ratio = np.divide(data["issued"], data["treatment_issued"], out=np.full(nonzero.shape, np.nan),
                             where=data["treatment_issued"] > 0)
    cross_within = np.abs(data["issued"] - data["treatment_issued"]) <= CONTROL_NORM_RTOL * data["treatment_issued"]
    flags = {name: data[name] for name in ("local_dose_within", "local_result_norm_within", "local_real_geometry_feasible")}
    flags["cross_arm_issued_norm_within"] = cross_within
    return {"presentations": int(nonzero.size), "nonzero_local_target_presentations": int(nonzero.sum()),
            "flag_counts": {name: {"all": int(flag.sum()), "nonzero_local_target": int(flag[nonzero].sum())}
                            for name, flag in flags.items()},
            "local_issued_to_target_ratio": numeric_summary(local_ratio),
            "sham_to_actual_treatment_issued_ratio": numeric_summary(actual_ratio),
            "local_cosine_to_target_displacement": numeric_summary(data["local_cosine_to_target_displacement"])}


def dose_report(data):
    return {"all_worlds": dose_stats(data),
            "worlds": {role: dose_stats({key: a[:, :, index] for key, a in data.items()})
                       for index, role in enumerate(WORLDS)},
            "by_layer": {str(layer): dose_stats({key: a[:, :, :, site] for key, a in data.items()})
                         for site, layer in enumerate(LAYERS)},
            "per_case_summary": {"paired_questions": HELD_PAIRS,
                                 "cases_with_every_local_dose_match": int(data["local_dose_within"].all(axis=(0, 2, 3, 4)).sum()),
                                 "cases_with_every_local_result_norm_match": int(data["local_result_norm_within"].all(axis=(0, 2, 3, 4)).sum()),
                                 "within_case_local_dose_match_fraction": numeric_summary(data["local_dose_within"].mean(axis=(0, 2, 3, 4))),
                                 "within_case_local_result_norm_match_fraction": numeric_summary(data["local_result_norm_within"].mean(axis=(0, 2, 3, 4)))}}


def summarize(tapes, hashes, labels, identity, boundary):
    require(len(hashes) == len(SEEDS) and all(map(is_digest, hashes)), "missing private tape digests")
    margins, doses, coordinates = collect(tapes, labels, identity, boundary)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(HELD_PAIRS, size=(DRAWS, HELD_PAIRS))
    reports, centered = {}, {}
    for name, (a, b) in CONTRASTS.items():
        delta = margins[a] - margins[b]
        estimate_main, centered[name] = estimate(delta[:, :, :2].mean(axis=(2, 3)), draws)
        reports[name] = {"factual_and_changed": estimate_main,
                         "worlds": {role: estimate(delta[:, :, index].mean(axis=2), draws)[0]
                                    for index, role in enumerate(WORLDS)}}
    half = float(np.quantile(np.max(np.abs([centered[name] for name in PRIMARY]), axis=0), .95))
    for name in PRIMARY:
        report = reports[name]["factual_and_changed"]
        mean = report["mean"]
        report["simultaneous_95_interval"] = [mean - half, mean + half]
        report["passes_held_site_gate"] = mean >= TARGET and mean - half > 0 and all(value > 0 for value in report["mean_by_seed"])
    _, senders, receivers = zip(*coordinates, strict=True)
    return {"study": STUDY, **identity, "paired_components": HELD_PAIRS, "seeds": list(SEEDS), "layers": list(LAYERS),
            "jobs": [tape["job_id"] for tape in tapes], "worlds": list(WORLDS), "mirrors_per_world": PAIR_COUNT,
            "private_tape_sha256_by_seed": dict(zip(map(str, SEEDS), hashes, strict=True)),
            "references_sha256_by_seed": {str(tape["seed"]): {key: tape[key] for key in REFERENCE_HASHES} for tape in tapes},
            "denominators": {"paired_source_units": HELD_PAIRS, "fits_fixed": len(SEEDS),
                             "world_presentations_per_arm": HELD_PAIRS * len(SEEDS) * PAIR_COUNT,
                             "factual_changed_presentations_per_arm": HELD_PAIRS * len(SEEDS) * PAIR_COUNT * 2,
                             "sender_count_range": [min(senders), max(senders)],
                             "receiver_count_range": [min(receivers), max(receivers)]},
            "scores": scores(margins, draws), "contrasts": reports,
            "geometric_sham_audit": {policy: dose_report(data) for policy, data in doses.items()},
            "bootstrap": {"draws": DRAWS, "seed": BOOTSTRAP_SEED, "unit": "paired whole question, fits fixed",
                          "within_question_average": "two factual/changed worlds and both mirrors within fit",
                          "simultaneous_primary": list(PRIMARY), "simultaneous_half_width": half,
                          "method": "95th percentile of maximum absolute centered deviation over the two primary contrasts",
                          "held_target_logits": TARGET},
            "audit": {"native_stock_margins_exact_all_cases": True, "same_value_replay_exact_first_case_of_each_fit": True,
                      "unregistered_rows_unchanged_reported_by_runner": True,
                      "zero_margins_fail_strict_correctness": True, "norm_checks_never_remove_cases": True,
                      "dose_scope": "local counterfactual at the current arm states; cross-arm issued doses also reported because states can diverge"}}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("stage", "layout-stage", "boundary-receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    owner_directory(args.stage)
    owner_directory(args.layout_stage)
    layout, layout_sha = read_json(args.layout_stage / "short.safe.json")
    private_key, key_sha = read_json(args.layout_stage / "short.key.private.json", private=True)
    gate, gate_sha = read_json(args.layout_stage / "short_competence.safe.json")
    boundary, boundary_sha = read_json(args.boundary_receipt)
    require(layout_sha == STRICT_LAYOUT_SHA256 and key_sha == layout["key_sha256"]
            and boundary["protocol"] == BOUNDARY_PROTOCOL and boundary["layout_manifest_sha256"] == layout_sha
            and boundary["tokenizer_sha256"] == layout["tokenizer_sha256"] and boundary["paired_components"] == HELD_PAIRS
            and boundary["mirrored_option_prefix_exact"] is True and boundary["cuda_model_scoring_performed"] is False,
            "strict source or pre-option authorization does not match the sealed native run")
    admit_gate(gate, layout_sha)
    tapes, hashes = zip(*(read_json(args.stage / f"edge-bundle-{seed}.private.json", private=True)
                         for seed in SEEDS), strict=True)
    identity = {"layout_manifest_sha256": layout_sha, "layout_key_sha256": key_sha,
                "gate_sha256": gate_sha, "boundary_sha256": boundary_sha}
    write_json(args.stage / "edge-bundle.safe.json", summarize(tapes, hashes, private_key["rows"], identity, boundary))


if __name__ == "__main__":
    main()
