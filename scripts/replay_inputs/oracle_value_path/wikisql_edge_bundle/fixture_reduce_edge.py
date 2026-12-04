"""Generated-only reducer fixture with known paired margins and BF16 dose audits."""

from copy import deepcopy
import json
import math

import reduce_edge as reducer


PAIRS = 4
WORLD_SIGNS = {"factual": [0, 1], "changed": [1, 0], "sham": [0, 1]}
IDENTITY = {"layout_manifest_sha256": "a" * 64, "layout_key_sha256": "b" * 64,
            "gate_sha256": "c" * 64, "boundary_sha256": "d" * 64}
BOUNDARY = {"causal_prefix_length_range": [620, 620], "tokens_after_boundary_range": [20, 20]}


def label(index):
    return {"id": f"private-label-{index}", "family": f"private-family-{index}",
            "worlds": [{"role": role, "expected": truth} for role, truth in WORLD_SIGNS.items()],
            "geometries": {"aligned_short": {"width": 640, "question_start": 550,
                                              "evidence_blocks": [1, 2], "foil_blocks": [4, 5, 6], "gold_span": [82, 84]}}}


def raw_margins(gold, labels):
    return [margin * (2 * truth - 1) for margin, truth in zip(gold, labels, strict=True)]


def arm_audit(arm):
    changed_heads = [[32, 16] * 10, [0, 1] * 10]
    if arm.endswith("_sham"):
        return {"selected_rows": 20, "changed_rows": changed_heads, "raw_l2": [1., 1.], "issued_l2": [1., 1.02],
                "within_one_percent_raw_norm": [True, False], "within_one_percent_result_norm": [True, False],
                "result_norm_compatible_in_real_geometry": [True, True], "cosine_to_flash_delta": [0., None],
                "donor_result_norm": [2., 2.], "sham_result_norm": [2., 2.04]}
    return {"selected_rows": 20, "changed_rows": changed_heads, "raw_l2": [1.2, 2.], "issued_l2": [1.2, 2.],
            "within_one_percent_raw_norm": [True, True]}


def case(index, seed_index):
    item = label(index)
    worlds = {}
    for name, expected in WORLD_SIGNS.items():
        strength = .02 * index + .01 * seed_index
        flash_stock = [0., 1.] if index == 0 and name == "factual" else [1., 1.]
        target = (.2 if name == "sham" else .35) + strength
        gold = {"flash": flash_stock, "protected": [.1, .1],
                "flash_removal": [.4 - strength, .4 - strength], "flash_sham": [.8, .8],
                "flash_background": [.9, .9], "protected_restore": [target, target],
                "protected_sham": [0., 0.], "protected_background": [.2, .2]}
        worlds[name] = {"expected": expected,
                        "margins": {arm: raw_margins(margin, expected) for arm, margin in gold.items()},
                        "audit": {arm: [arm_audit(arm) for _ in reducer.LAYERS] for arm in reducer.ARMS}}
    return {"id": item["id"], "family": item["family"], "width": 640, "senders": 128, "receivers": 20,
            "worlds": worlds}


def tape(seed_index, seed):
    return {**IDENTITY, "study": reducer.STUDY, "seed": seed, "job_id": str(seed_index + 1),
            "paired_components": PAIRS, "same_value_replay_exact": True, "stock_margins_exact": True,
            **dict.fromkeys(reducer.REFERENCE_HASHES, "e" * 64),
            "records": [case(index, seed_index) for index in range(PAIRS)]}


def main():
    reducer.HELD_PAIRS = PAIRS
    reducer.DRAWS = 2_000
    inputs = [tape(index, seed) for index, seed in enumerate(reducer.SEEDS)]
    hashes = ["f" * 64] * len(reducer.SEEDS)
    labels = [label(index) for index in range(PAIRS)]
    result = reducer.summarize(inputs, hashes, labels, IDENTITY, BOUNDARY)
    half = result["bootstrap"]["simultaneous_half_width"]
    assert half > 0
    for key, expected, same_answer in zip(reducer.PRIMARY, (.44, .39), (.44, .24), strict=True):
        row = result["contrasts"][key]
        primary = row["factual_and_changed"]
        assert math.isclose(primary["mean"], expected) and math.isclose(row["worlds"]["sham"]["mean"], same_answer)
        assert math.isclose(primary["mean"] - primary["simultaneous_95_interval"][0], half)
        assert primary["passes_held_site_gate"]
    flash = result["scores"]["flash"]
    assert flash["strict_factual_and_changed_both_mirrors"]["correct"] == 9
    assert flash["worlds"]["factual"]["ties_by_seed"] == [1, 1, 1]
    audit = result["geometric_sham_audit"]["flash"]
    assert audit["by_layer"]["0"]["flag_counts"]["local_dose_within"]["all"] == 36
    assert audit["by_layer"]["0"]["flag_counts"]["cross_arm_issued_norm_within"]["all"] == 0
    assert math.isclose(audit["per_case_summary"]["within_case_local_dose_match_fraction"]["median"], .5)
    assert "private-label" not in json.dumps(result) and "private-family" not in json.dumps(result)
    assert all(math.isfinite(value) for value in (half, audit["by_layer"]["0"]["local_issued_to_target_ratio"]["median"]))

    for field, update, message in (
        ("within_one_percent_raw_norm", [True, True], "displacement norm flags"),
        ("changed_rows", [20, 20], "registered receiver extent"),
        ("changed_rows", [[0] * 20, [1] * 20], "changed-head counts"),
    ):
        invalid = deepcopy(inputs)
        invalid[0]["records"][0]["worlds"]["factual"]["audit"]["flash_sham"][0][field] = update
        try:
            reducer.summarize(invalid, hashes, labels, IDENTITY, BOUNDARY)
        except ValueError as error:
            assert message in str(error)
        else:
            raise AssertionError("the reducer accepted an inconsistent native dose")
    print("Generated matched margins, shared family intervals, exact strict counts and norm audit passed.")


if __name__ == "__main__":
    main()
