"""Check the hashes, aggregate-only schemas, and registered FewRel decisions on CPU."""
from hashlib import file_digest
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
RESULTS = ROOT / "results/general_benchmarks_evidence_loss"
ARTIFACTS = {name: RESULTS / f"ld-fewrel-smollm3-role-{name}.json"
             for name in ("generated", "natural", "views")}
PARENT = BASE.parent / "fewrel_native_prefix"
REPAIR = PARENT / "prompt_role_repair"
SOURCE = BASE.parent / "fewrel_role_source"
PRIMARY = ("creation", "institution", "place")
FAMILIES = (*PRIMARY, "kinship")
ARMS = ("generic", "role_phrase", "assignment")
POLICIES = {
    "subject_earlier_first": 1, "subject_earlier_second": 1,
    "object_earlier_first": 1, "object_earlier_second": 1,
    "subject_layout_mirror": 2, "object_layout_mirror": 2,
    "earlier_first_role_mirror": 2, "earlier_second_role_mirror": 2,
    "diagonal_literal": 2, "diagonal_reversed": 2, "all_four": 4,
}
DEPENDENCIES = (
    *(PARENT / n for n in ("native.py", "protocol.json", "input-lock.json", "score-seal.json")),
    *(REPAIR / n for n in ("repair.py", "protocol.json", "contexts.json", "input-seal.json", "generated-gate.json")),
    SOURCE / "download-receipt.json",
)
PACKAGE_FILES = ("replicate.py", "view_diagnosis.py", "fetch_model.py", "reader-protocol.json",
                 "view-protocol.json", "model-lock.json", "verified-assets.json", "score-receipt.json",
                 "README.md", "replay.py", "verify_public.py")
COVERED = (*ARTIFACTS.values(), *DEPENDENCIES, *(BASE / name for name in PACKAGE_FILES))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def keys(value, expected):
    require(isinstance(value, dict) and value.keys() == set(expected), "Unexpected receipt fields")


def finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def count_rate(value, denominator):
    require(finite_number(value) and 0 <= value <= 1, "Invalid rate")
    count = round(value * denominator)
    require(isclose(count, value * denominator, abs_tol=1e-10), "Rate inconsistent with sample size")
    return count


def verify_files():
    lock = load(BASE / "publication-manifest.json")
    keys(lock, ("version", "sha256"))
    expected = {path.relative_to(ROOT).as_posix(): digest(path) for path in COVERED}
    require(lock["version"] == 1 and lock["sha256"] == expected, "Publication file hashes differ")


def verify_counts(values, allowed, total):
    require(isinstance(values, dict) and values.keys() <= allowed, "Unexpected count category")
    require(all(type(v) is int and v >= 0 for v in values.values()), "Invalid counts")
    require(sum(values.values()) == total, "Count total differs")


def reader_cell(cell, sources):
    rates = {
        "pooled_complete_pair_em": sources // 2,
        "raw_complete_pair_em": sources // 2,
        "pooled_source_em": sources,
        "raw_all_four_view_source_em": sources,
        "raw_point_accuracy": sources * 4,
    }
    keys(cell, (*rates, "pooled_head_order", "raw_slots", "raw_view_nll", "sources"))
    require(cell["sources"] == sources, "Wrong source count")
    for label, denominator in rates.items():
        count_rate(cell[label], denominator)
    require(finite_number(cell["raw_view_nll"]) and cell["raw_view_nll"] >= 0, "Invalid binary NLL")
    verify_counts(cell["raw_slots"], {"A", "B", "tie"}, sources * 4)
    verify_counts(cell["pooled_head_order"], {"earlier", "later", "tie"}, sources)


def main():
    verify_files()
    generated, natural, views = (load(ARTIFACTS[name]) for name in ("generated", "natural", "views"))
    receipt = load(BASE / "score-receipt.json")
    keys(receipt, ("gate_sha256", "preopened_natural_role_targets", "raw_sha256", "wall_seconds"))
    require(receipt["gate_sha256"] == digest(ARTIFACTS["generated"]), "Natural run detached from gate")
    require(receipt["preopened_natural_role_targets"] is False, "Target-seal declaration changed")
    require(len(receipt["raw_sha256"]) == 64 and set(receipt["raw_sha256"]) <= set("0123456789abcdef"),
            "Invalid raw commitment")
    require(finite_number(receipt["wall_seconds"]) and receipt["wall_seconds"] > 0, "Missing run wall time")

    keys(generated, ("lock", "outcomes", "compound_gate_passes", "runtime", "last_hidden_projection_check"))
    bindings = {"protocol_sha256": BASE / "reader-protocol.json", "model_lock_sha256": BASE / "model-lock.json",
                "input_seal_sha256": REPAIR / "input-seal.json", "repair_sha256": REPAIR / "repair.py",
                "candidate_code_sha256": BASE / "replicate.py", "source_generated_sha256": REPAIR / "contexts.json"}
    require(generated["lock"] == {k: digest(v) for k, v in bindings.items()}, "Generated bindings differ")
    keys(generated["runtime"], ("chat_enable_thinking", "device", "mlx", "mlx-lm", "model_revision",
                                "verified_assets_sha256"))
    require(generated["runtime"]["verified_assets_sha256"] == digest(BASE / "verified-assets.json"),
            "Checkpoint verification receipt differs")
    require(generated["runtime"]["model_revision"] == load(BASE / "model-lock.json")["commit"],
            "Checkpoint revision differs")
    require(generated["last_hidden_projection_check"] == {
        "decisions_changed": 0, "elements": 8, "maximum_logit_error": 0.0,
        "maximum_margin_error": 0.0, "positionwise_score_bit_equal": 8}, "Projection canary differs")
    keys(generated["outcomes"], ARMS)
    for cell in generated["outcomes"].values():
        reader_cell(cell, 20)
    canary_counts = [count_rate(generated["outcomes"][arm]["pooled_complete_pair_em"], 10) for arm in ARMS]
    small = load(REPAIR / "generated-gate.json")
    old_canary_counts = [count_rate(small["outcomes"][arm]["pooled_complete_pair_em"], 10) for arm in ARMS]
    require(canary_counts == [0, 10, 6] and old_canary_counts == [0, 2, 1], "Generated counts differ")
    require(generated["compound_gate_passes"] is True and any(v >= 6 for v in canary_counts), "Gate differs")

    keys(natural, ("scores", "paired_fixed_family", "score_receipt_sha256"))
    keys(views, ("fixed_family_metrics", "parent_seal_sha256", "per_family",
                 "protocol_sha256", "raw_view_logits_reused"))
    require(natural["score_receipt_sha256"] == views["parent_seal_sha256"] == digest(BASE / "score-receipt.json"),
            "Natural and retrospective results have different parents")
    require(views["raw_view_logits_reused"] is True and
            views["protocol_sha256"] == digest(BASE / "view-protocol.json"), "Retrospective protocol differs")
    for table in (natural["scores"], views["per_family"]):
        keys(table, FAMILIES)
        for cells in table.values():
            keys(cells, ARMS)
    natural_totals = {}
    for arm in ARMS:
        by_family = natural["scores"]
        for fam in FAMILIES:
            cell, view = by_family[fam][arm], views["per_family"][fam][arm]
            reader_cell(cell, 32)
            keys(view, ("assignment_duplicate_logit_gap_mismatch", "average_gold_full_signal",
                        "maximum_prompt_tokens_range", "mean_absolute_full_signal", "mean_absolute_interaction",
                        "mean_absolute_layout", "mean_absolute_role", "policy_accuracy",
                        "signal_dominates_interaction_fraction", "sources"))
            require(view["sources"] == 32, "Retrospective source count differs")
            require(view["assignment_duplicate_logit_gap_mismatch"] == (0 if arm == "assignment" else None),
                    "Assignment duplication check differs")
            low, high = view["maximum_prompt_tokens_range"]
            require(type(low) is type(high) is int and 0 < low <= high, "Invalid token width range")
            require(all(finite_number(view[k]) for k in ("average_gold_full_signal", "mean_absolute_full_signal",
                "mean_absolute_interaction", "mean_absolute_layout", "mean_absolute_role")),
                "Invalid aggregate contrast")
            count_rate(view["signal_dominates_interaction_fraction"], 32)
            keys(view["policy_accuracy"], POLICIES)
            require(view["policy_accuracy"]["all_four"] == cell["pooled_complete_pair_em"],
                    "Four-view reconstruction differs")
        natural_totals[arm] = {
            "pooled_primary": sum(count_rate(by_family[f][arm]["pooled_complete_pair_em"], 16) for f in PRIMARY),
            "strict_unpooled_all": sum(count_rate(by_family[f][arm]["raw_complete_pair_em"], 16) for f in FAMILIES),
            "pooled_kinship": count_rate(by_family["kinship"][arm]["pooled_complete_pair_em"], 16),
            "primary_raw_view_nll": mean(by_family[f][arm]["raw_view_nll"] for f in PRIMARY),
        }
    require([natural_totals[a]["pooled_primary"] for a in ARMS] == [0, 31, 21], "Primary counts differ")
    require([natural_totals[a]["pooled_kinship"] for a in ARMS] == [0, 12, 4], "Kinship counts differ")
    require([natural_totals[a]["strict_unpooled_all"] for a in ARMS] == [0, 0, 6], "Strict counts differ")

    keys(natural["paired_fixed_family"], ("role_phrase", "assignment"))
    for arm, cell in natural["paired_fixed_family"].items():
        keys(cell, ("mean_pooled_pair_difference", "conditional_95pct"))
        lo, hi = cell["conditional_95pct"]
        require(lo > 0 and lo <= hi and hi <= 1 and
                cell["mean_pooled_pair_difference"] == natural_totals[arm]["pooled_primary"] / 48,
                "Prompt improvement interval or mean differs")

    keys(views["fixed_family_metrics"], ARMS)
    for arm, table in views["fixed_family_metrics"].items():
        keys(table, POLICIES)
        for policy, n_views in POLICIES.items():
            cell = table[policy]
            keys(cell, ("conditional_interval_vs_four", "correct_pairs", "eligible_for_fresh_timing_qualification",
                        "macro_pair_em", "point_gap_vs_four", "total", "views"))
            expected = sum(count_rate(views["per_family"][f][arm]["policy_accuracy"][policy], 16) for f in PRIMARY)
            require((cell["views"], cell["total"], cell["correct_pairs"]) == (n_views, 48, expected),
                    "Retrospective presentation or correct-pair counts differ")
            require(cell["macro_pair_em"] == expected / 48 and
                    cell["point_gap_vs_four"] == (expected - natural_totals[arm]["pooled_primary"]) / 48,
                    "Retrospective rate/gap differs")
            lo, hi = cell["conditional_interval_vs_four"]
            require(-1 <= lo <= hi <= 1 and cell["eligible_for_fresh_timing_qualification"] is
                    (n_views == 2 and cell["point_gap_vs_four"] >= -.05 and lo >= -.05),
                    "Retrospective eligibility differs")
    role = views["fixed_family_metrics"]["role_phrase"]
    require(all(not x["eligible_for_fresh_timing_qualification"] for x in role.values()),
            "Role-phrase two-view gate changed")
    best = max((x for x in role.values() if x["views"] == 2), key=lambda x: x["correct_pairs"])
    require(best["correct_pairs"] == 30 and best["conditional_interval_vs_four"] == [-1/6, .125],
            "Best retrospective role-phrase cell differs")
    print(json.dumps({"verified": True, "generated_pair_counts_of_10": dict(zip(ARMS, canary_counts)),
                      "natural": natural_totals, "best_role_phrase_two_view": best}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
