"""Check the generated dose release using only safely published receipts."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
AGES = [0, 8, 16, 32, 64, 128, 256, 512]
DOSES = ("zero", "one_eighth", "one_quarter", "one_half", "all")
STRICT = "both_addresses_both_voices_roles_layouts"


def digest(file):
    return hashlib.sha256((HERE / file).read_bytes()).hexdigest()


def read(file):
    return json.loads((HERE / file).read_text())


def verify():
    protocol, pre, qual = [read(file) for file in ("protocol.json", "preregistration.json", "qualification.json")]
    source, fit, blind = [read(file) for file in ("data-manifest.json", "fit-manifest.json", "blind-manifest.json")]
    report = read("aggregate.json")
    assert digest("protocol.json") == pre["protocol_sha256"] == source["protocol_sha256"]
    assert digest("screen.py") == pre["screen_code_sha256"]
    assert digest("preregistration.json") == qual["dose_preregistration_sha256"] == fit["preregistration_sha256"] == report["preregister_sha256"]
    assert digest("qualification.json") == fit["qualification_sha256"]
    assert digest("data-manifest.json") == qual["data_manifest_sha256"] == fit["fresh_source_manifest_sha256"] == blind["source_manifest_sha256"] == report["source_manifest_sha256"]
    assert digest("fit-manifest.json") == blind["fit_sha256"] == report["fit_sha256"]
    assert digest("blind-manifest.json") == report["blind_sha256"]
    assert not blind["opened_transfer_truth"] and fit["unopened_transfer"] and fit["threads"] == 1
    assert qual["all_matched_source_checks_passed"] and qual["no_model_scores_in_qualification"]
    assert (report["fresh_transfer_rows"], report["fresh_transfers_units"], report["invalid_transfer_rows"]) == (13056,48,3840)
    assert report["verified_exact_product_correct_on_all_scopes"] and report["exact_product_accepted_valid_rows"] == 9216
    counts = [2048 * n for n in (0,1,2,4,8)]
    seeds = protocol["exposure"]["five_fit_seeds"]
    by_seed_dose = {(row["seed"],row["arm"]): row for row in fit["rows"]}
    assert len(fit["rows"]) == len(by_seed_dose) == 25
    assert set(by_seed_dose) == {(s,d) for s in seeds for d in DOSES}
    dev_band = []
    for seed in seeds:
        rows = [by_seed_dose[seed, name] for name in DOSES]
        assert len({(row["initial_sha256"], row["exposure_sha256"]) for row in rows}) == 1
        assert [row["changed_question_exposures"] for row in rows] == counts
        assert [row["changed_distinct_rows"] for row in rows] == [32 * n for n in (0,6,12,24,48)]
        by_dose = []
        for row in rows:
            assert (row["param_count"],row["steps"],row["exposure_count"]) == (384,512,32768)
            assert [age["age"] for age in row["trace"]] == AGES
            chosen = sorted(row["trace"], key=lambda age: (-age["development_both_addresses_full_tile"], age["development_bce"], age["age"]))[0]
            assert row["selected_age"] == chosen["age"]
            earliest = next((age["age"] for age in row["trace"] if age["development_both_addresses_full_tile"] >= 0.90), None)
            assert earliest == report["unit_early_learning"][row["arm"]]["earliest_dev_grid_by_seed"][str(seed)]
            by_dose.append(earliest)
        dev_band.append(by_dose)
    assert [sorted(set(group), key=lambda age: 0 if age is None else age) for group in zip(*dev_band)] == [[None],[64],[64],[32,64],[32]]
    measured_fit = sum(row["fit_dev_seconds"] for row in fit["rows"])
    assert math.isclose(report["fit_seconds_single_cpu_thread"], measured_fit, abs_tol=1e-12)
    scope = report["full_scope_metrics"]
    valid = {k for k,v in scope["zero"]["full_raw"].items() if v["valid_scope"]}
    invalid = set(scope["zero"]["full_raw"]) - valid
    short = set(qual["panels_by_phase"]["development"])
    assert len(valid) == 12 and len(invalid) == 5 and len(short) == 4
    for name, outputs in scope.items():
        assert all(outputs["exact_mask"][key][STRICT]["per_seed"] == [1]*5 for key in valid)
        assert all(outputs["full_guarded"][key]["row_coverage"]["per_seed"] == [1]*5 for key in valid)
        assert all(outputs["full_raw"][key]["row_coverage"]["per_seed"] == [1]*5 for key in invalid)
        assert all(outputs["full_guarded"][key][STRICT]["per_seed"] == [1]*5 for key in invalid)
        if name != "zero":
            for key in invalid:
                expected = 1 if key == "duplicate_exact_three" else 0
                assert outputs["full_raw"][key]["high_margin_invalid_fraction"]["per_seed"] == [expected]*5
        for key in valid:
            observed = report["matched_raw_effects_by_panel"][name][key]
            paired = [arm-base for arm,base in zip(outputs["full_raw"][key][STRICT]["per_seed"], scope["zero"]["full_raw"][key][STRICT]["per_seed"], strict=True)]
            assert observed["per_seed_delta"] == paired
            assert observed["paired_seed_effect_band"] == [min(paired),max(paired)]
            assert math.isclose(observed["delta"], sum(paired)/5, abs_tol=1e-15)
    for gate, names in (("in_support",short),("including_long_and_position",valid)):
        passes = [name for name in DOSES if all(min(scope[name]["full_raw"][key][STRICT]["per_seed"]) >= 0.90 for key in names)]
        assert passes == report["all_robust_doses_"+gate]
        assert passes[0] == report["minimum_tested_robust_dose_"+gate]
    assert report["minimum_tested_robust_dose_in_support"] == "one_eighth"
    assert report["minimum_tested_robust_dose_including_long_and_position"] == "one_quarter"
    print("25 paired fits, exact exposure, receipt chain, selection ages, seed effects and scoped gates verified.")


if __name__ == "__main__":
    verify()
