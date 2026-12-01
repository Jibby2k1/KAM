"""Verify the aggregate LD08-E008 archive without opening checkpoints or case arrays."""
import ast
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECEIPTS = HERE / "receipts"
PARENT = HERE.parent / "contextual_qk_rotary_copy_transfer"
PHASES = ("preflight.json", "probe-seal.json", "confirm-seal.json")
FILES = {
    "README.md", "geometry.py", "protocol.json", "verify_public.py",
    "receipts/aggregate.json", "receipts/failure-retry.json",
    *(f"receipts/{name}" for name in PHASES),
    *(f"receipts/first-attempt/{name}" for name in PHASES),
}
EXPECTED_PROTOCOL = "641f2c1c2ca98a3770b3050d7ebfc6d12e53aaacd33702d003d42c489221e3ad"
EXPECTED_AGGREGATE = "56a7aeaa10c3e06ba4e319cabcb81ae3c8d7c82064f06d5dfbe3fde5c0bc5865"
CODES = ("known", "novel")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def compare_number(a, b):
    return isclose(a, b, rel_tol=1e-11, abs_tol=1e-12)


def validate_files():
    checksums = {}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(name in FILES and name not in checksums, f"Unexpected checksum entry {name}")
        require(digest(HERE / name) == expected, f"Checksum differs for {name}")
        checksums[name] = expected
    actual = {path.relative_to(HERE).as_posix() for path in HERE.rglob("*") if path.is_file()}
    require(set(checksums) == FILES and actual == FILES | {"SHA256SUMS"},
            "Public package has unexpected contents")
    require(checksums["protocol.json"] == EXPECTED_PROTOCOL
            and checksums["receipts/aggregate.json"] == EXPECTED_AGGREGATE,
            "Unexpected registered protocol or aggregate")
    return checksums


def validate_parents(plan):
    pins = plan["fits"]
    lock = PARENT / "execution-lock.json"
    fit_admission = PARENT / "receipts" / "fit-admission.json"
    require(digest(lock) == pins["parent_execution_sha256"]
            and digest(PARENT / "rotary_copy.py") == read(lock)["code_sha256"]
            and digest(PARENT / "protocol.json") == read(lock)["protocol_sha256"]
            and digest(PARENT / "receipts" / "manifest.json") == pins["parent_manifest_sha256"]
            and digest(fit_admission) == pins["fit_admission_sha256"]
            and read(fit_admission) == pins["fit_receipts"],
            "Public parent source or checkpoint commitments differ")


def validate_seals(root, runner_pin, plan):
    pre, probe, confirm = (read(root / name) for name in PHASES)
    require(pre["protocol_sha256"] == EXPECTED_PROTOCOL and pre["code_sha256"] == runner_pin
            and pre["passes"] and pre["checked_before_any_checkpoint_bytes"]
            and not pre["checkpoint_bytes_opened"]
            and probe["preflight_sha256"] == digest(root / "preflight.json")
            and confirm["probe_seal_sha256"] == digest(root / "probe-seal.json")
            and probe["all_probe_family_gates_passed"] and not probe["confirmation_generated"]
            and probe["probe_family_grid"] == [2, 2, 2, 2]
            and confirm["exact_nonoverlap"] and not confirm["previous_archives_opened"],
            "Phase order, code, or nonoverlap commitment differs")
    require((confirm["probe_inputs"], confirm["confirm_inputs"], confirm["prior_wide_rows"],
             confirm["prior_short_rows"]) == (768, 2304, 2176, 101248),
            "Generated input counts differ")
    require(set(probe["probe_diagnostics"]) == set(plan["fits"]["fit_receipts"]),
            "Probe checkpoint roster differs")
    for record in probe["probe_diagnostics"].values():
        availability = record["active_fraction_by_family_code_site"]
        require(len(availability) == 4 and all(len(group) == 2 for group in availability)
                and all(len(row) == 2 for group in availability for row in group)
                and all(value >= plan["fidelity"]["min_active_fraction_per_family"]
                        for group in availability for row in group for value in row),
                "A registered probe family failed edit-direction availability")
        require(set(record["fisher"]) == set(CODES), "Probe code families differ")
        for value in record["fisher"].values():
            require(len(value["first_five_eigenvalues"]) == 5
                    and value["factor_relative_error"] <= plan["fidelity"]["factor_relative_error"]
                    and value["finite_difference_max_error"] <= plan["fidelity"]["frozen_small_direction_max_abs_error"],
                    "Probe operator or local derivative fidelity differs")
    return pre, probe, confirm


def validate_history(plan, runner_pin):
    run = read(RECEIPTS / "failure-retry.json")
    first, clean = run["first_attempt"], run["retry"]
    require(run["protocol_sha256"] == EXPECTED_PROTOCOL
            and first["exception_type"] == "TypeError" and first["stage"] == "summaries"
            and not first["aggregate_written"] and clean["status"] == "exit 0"
            and clean["runner_sha256"] == runner_pin,
            "Unexpected failure or retry status")
    original = (HERE / "geometry.py").read_bytes()
    patch = clean["single_reducer_change"]
    after, before = patch["after"].encode(), patch["before"].encode()
    require(original.count(after) == 1, "Retry edit no longer unambiguous")
    failed_source = original.replace(after, before, 1)
    require(sha256(failed_source).hexdigest() == first["runner_sha256"],
            "Could not reconstruct the failed runner exactly")
    ast.parse(original)
    ast.parse(failed_source)
    for parent, receipt, names in ((RECEIPTS / "first-attempt", first, PHASES),
                                    (RECEIPTS, clean, (*PHASES, "aggregate.json"))):
        require(receipt["public_seals"] == {name: digest(parent / name) for name in names},
                "Run history seal differs")
    initial = validate_seals(RECEIPTS / "first-attempt", first["runner_sha256"], plan)
    retry = validate_seals(RECEIPTS, runner_pin, plan)
    require(run["same_probe_confirmation_and_direction_commitments"]
            and all(initial[1][field] == retry[1][field]
                    for field in ("probe_array_sha256", "direction_archive_sha256", "probe_diagnostics"))
            and initial[2]["confirmation_array_sha256"] == retry[2]["confirmation_array_sha256"],
            "Retry used different model directions or generated inputs")
    return retry


def validate_decision(cell, plan):
    main, recorded = cell["main"], cell["decision"]
    stats = plan["statistics"]
    for value in main.values():
        require(len(value["paired95"]) == 2 and len(value["per_seed"]) == 3
                and value["paired95"][0] <= value["paired95"][1]
                and all(isfinite(item) for item in (value["mean"], *value["paired95"], *value["per_seed"]))
                and compare_number(value["mean"], sum(value["per_seed"]) / 3),
                "Outcome summary does not match its three seed aggregates")
    nw, no, ow, oo = (main[f"recipient_{r}_donor_{d}"]["mean"] for r in CODES for d in CODES)
    for name, value in {
        "clean_known_minus_novel": main["clean_known"]["mean"] - main["clean_novel"]["mean"],
        "natural_selectivity_known_minus_novel": main["natural_selectivity_known"]["mean"]
        - main["natural_selectivity_novel"]["mean"],
        "donor_main_known_minus_novel": (nw + ow - no - oo) / 2,
        "recipient_main_known_minus_novel": (nw + no - ow - oo) / 2,
        "donor_recipient_interaction": nw - no - ow + oo,
        "diagonal_structured_minus_random": (nw + oo - main["random_known"]["mean"]
                                            - main["random_novel"]["mean"]) / 2,
    }.items():
        require(compare_number(main[name]["mean"], value), f"Inconsistent paired contrast {name}")

    floor = main["clean_known"]["mean"] >= stats["rotary_native_min"]

    def passes(field, minimum):
        value = main[field]
        return value["mean"] >= minimum and value["paired95"][0] > 0

    clean = passes("clean_known_minus_novel", stats["known_minus_novel_native_min"])
    edit = passes("natural_selectivity_known_minus_novel", stats["known_minus_novel_natural_target_selectivity_min_logits"])
    randomized = passes("diagonal_structured_minus_random", 0.0)
    admitted = floor and clean and edit and randomized
    require(recorded["known_accuracy_floor"] is floor and recorded["fresh_clean_gap_gate"] is clean
            and recorded["fresh_causal_edit_gap_gate"] is edit
            and recorded["matched_structured_random_gate"] is randomized
            and recorded["localization_admitted"] is admitted
            and (recorded["classification"] == "not-admitted") == (not admitted),
            "Localization admission differs from frozen criteria")
    for axis in ("donor", "recipient"):
        effect = main[f"{axis}_main_known_minus_novel"]
        lower, upper = effect["paired97_5"]
        equivalent = lower >= -stats["equivalence_halfwidth_logits"] and upper <= stats["equivalence_halfwidth_logits"]
        qualified = (effect["mean"] >= stats["localization_min_logits"] and lower > 0
                     and sum(value > 0 for value in effect["per_seed"]) >= stats["minimum_positive_fit_seeds"])
        require(recorded[f"{axis}_effect_equivalent"] is equivalent
                and recorded[f"{axis}_effect_pass"] is qualified,
                "Donor or recipient qualification differs from frozen criteria")
    for code, patch in cell["actual_state_patches"].items():
        require(compare_number(patch["full"]["mean"] - patch["query"]["mean"] - patch["prefix"]["mean"],
                               patch["interaction"]["mean"])
                and patch["max_replay_error"] <= plan["fidelity"]["whole_model_and_patch_max_error"]
                and code in CODES, "Exact state patch arithmetic or replay differs")


def main():
    checksums = validate_files()
    plan = read(HERE / "protocol.json")
    validate_parents(plan)
    _, _, _ = validate_history(plan, checksums["geometry.py"])
    result = read(RECEIPTS / "aggregate.json")
    require(result["protocol_sha256"] == EXPECTED_PROTOCOL and result["code_sha256"] == checksums["geometry.py"]
            and result["probe_seal_sha256"] == digest(RECEIPTS / "probe-seal.json")
            and result["confirm_seal_sha256"] == digest(RECEIPTS / "confirm-seal.json")
            and (result["probe_canvases"], result["confirm_canvases"]) == (128, 384)
            and result["process_seconds"] <= plan["cost"]["max_process_seconds"]
            and set(result["fits"]) == set(plan["fits"]["arm_order"]),
            "Aggregate receipt is outside the registered run")
    for cell in result["fits"].values():
        validate_decision(cell, plan)
    rotary = result["fits"]["rotary"]
    decisions = rotary["decision"]
    require(decisions["fresh_clean_gap_gate"] and decisions["fresh_causal_edit_gap_gate"]
            and not decisions["matched_structured_random_gate"]
            and not decisions["localization_admitted"], "Unexpected rotary central result")
    print("Verified LD08-E008 source, six checkpoint commitments, matched failure/retry seals, and aggregate decisions.")


if __name__ == "__main__":
    main()
