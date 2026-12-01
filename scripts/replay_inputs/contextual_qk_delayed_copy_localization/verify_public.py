"""Verify the localization protocol, exact aggregate decisions, and optional data replay."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import importlib.util
from io import BytesIO
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
PHASE = ROOT.parent / "contextual_qk_delayed_copy_phase"
GEOMETRY = ROOT.parent / "contextual_qk_geometry"
FILES = ("localize.py", "localization-protocol.json", "execution-lock.json", "README.md", "verify_public.py",
         "receipts/result.json", "receipts/input-seal.json", "receipts/independent-input-fidelity.json")


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(test, message):
    if not test:
        raise ValueError(message)


def regenerate(plan, seal):
    import numpy as np
    import localize
    mod = importlib.util.spec_from_file_location("phase_generator", PHASE / "phase_diagnostic.py")
    phase = importlib.util.module_from_spec(mod)
    mod.loader.exec_module(phase)
    inputs, short, labels, delays = phase.seeded_data(plan)
    strata = localize.decode_positions(inputs, delays, plan["strata_bits"])
    require(localize.geometry_receipts(strata, plan) == seal["position_receipts"]
            and phase.verify_copy_invariants(inputs, short, labels, delays, plan) == seal["copy_events"],
            "Generated position-map receipt differs")
    target = BytesIO()
    np.savez(target, inputs=inputs, labels=labels, delays=delays, strata=strata)
    require(sha256(target.getvalue()).hexdigest() == seal["archive_sha256"], "Recreated input bytes differ")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--data", action="store_true", help="Recreate generated inputs with NumPy and no model")
    args = cli.parse_args()
    require(read(ROOT / "publication-manifest.json") ==
            {"version": 1, "sha256": {name: digest(ROOT/name) for name in FILES}}, "Publication hashes differ")
    plan = read(ROOT / "localization-protocol.json")
    lock = read(ROOT / "execution-lock.json")
    seal, result, independent = (read(ROOT / "receipts" / name) for name in
                                 ("input-seal.json", "result.json", "independent-input-fidelity.json"))
    require(lock == {"code_sha256": digest(ROOT / "localize.py"),
                     "protocol_sha256": digest(ROOT / "localization-protocol.json")}, "Execution hashes differ")
    require(seal["execution_sha256"] == digest(ROOT / "execution-lock.json") and seal["models_forwarded"] == 0,
            "Prospective input receipt differs")
    require(seal["phase_crop_wide_overlap"] == 0 and all(v == 0 for v in seal["parent_exact_overlaps"].values()),
            "Input freshness differs")
    require(result["input_seal_sha256"] == independent["input_seal_sha256"] == independent["independent_seal_sha256"]
            == digest(ROOT / "receipts/input-seal.json") and independent["byte_identical"] is True
            and independent["result_sha256"] == digest(ROOT/"receipts/result.json")
            and independent["independent_archive_sha256"] == seal["archive_sha256"], "Independent replay is detached")
    for name, pin in plan["parent_phase_files_sha256"].items():
        file = PHASE / ("receipts/" + Path(name).name if name.startswith("frozen-v1/") else name)
        require(digest(file) == pin, "Phase parent differs")
    source = read(GEOMETRY / "receipts/checkpoint-attestation.json")["fits"]
    require(set(result["preflight_fidelity"]) == set(seal["parent_checkpoint_origins"])
            == {f"{arm}-{seed}" for arm in plan["arms"] for seed in plan["seeds"]}, "Checkpoint matrix differs")
    for name, tracked in seal["parent_checkpoint_origins"].items():
        pinned = source[name]
        require(tracked["fit_receipt_sha256"] == pinned["fit_sha256"]
                and tracked["checkpoint_sha256"] == pinned["checkpoint_sha256"]["1024"], "Checkpoint pin differs")
    fidelity = result["preflight_fidelity"]
    require(sum(r["actual_inherited_mask_checks"] for r in fidelity.values()) == 216
            and sum(r["native_and_full_exact_logit_elements"] for r in fidelity.values()) == 268800,
            "Bitwise and mask fixtures differ")
    require(result["timing"]["scoring_calls"] == plan["cost"]["theoretical_scoring_calls_excluding_fidelity"]
            and result["timing"]["scoring_token_visits"] == plan["cost"]["theoretical_token_visits_excluding_fidelity"],
            "Executed cost differs")

    decision = result["registered_decisions"]
    table = decision["all_subsets"]
    require(set(table) == set(seal["position_receipts"]) and len(table) == 16 and
            decision["simultaneous_family_size"] == 32, "Factorial or bootstrap family differs")
    names = {row["bits"]: name for name, row in table.items()}
    full, native = (table[names[b]]["gain_T4_minus_T0"] for b in (15, 0))
    reference = decision["full_vs_native"]
    require(isclose(reference["point"], full-native) and reference["point"] >= .03
            and reference["pointwise_95pct"][0] > 0 and reference["positive_seeds"] >= 2
            and table[names[15]]["absolute_T4_change"] > 0
            and decision["full_reference_reappears"] is True, "Full reproduction gate differs")
    passed = []
    for condition, row in sorted(table.items(), key=lambda item:item[1]["bits"]):
        proper = 0 < row["bits"] < 15
        accuracy = {a: [result["per_arm"][a][str(s)][condition]["accuracy"] for s in plan["seeds"]] for a in plan["arms"]}
        require(isclose(mean(accuracy["T4"]) - mean(accuracy["T0"]), row["gain_T4_minus_T0"]),
                "Arm accuracy is detached from the contrast")
        for label, anchor in (("relative_to_native", native), ("relative_to_uniform_shift", full)):
            actual = row[label]
            require(isclose(actual["point"], row["gain_T4_minus_T0"]-anchor), "Contrast point differs")
            if proper:
                require(isclose(actual["simultaneous_lower_95pct"],
                                actual["point"]-decision["simultaneous_lower_bound_correction"]),
                        "Familywise lower bound does not reconcile")
        vn, vf = row["relative_to_native"], row["relative_to_uniform_shift"]
        pass_gate = (proper and vn["point"] >= .03 and vn["simultaneous_lower_95pct"] > 0 and
                     vf["simultaneous_lower_95pct"] >= -.03 and vn["positive_seeds"] >= 2
                     and row["absolute_T4_change"] > 0)
        require(row["registered_sufficient"] is pass_gate, "Subset gate differs")
        if pass_gate:
            passed.append(condition)
    require(passed == ["query+event+other"] == decision["passing_proper_subsets"]
            == decision["smallest_passing_subsets"], "Smallest sufficient set differs")
    omissions = decision["per_stratum_local_omission"]
    for stratum, row in omissions.items():
        alternative = table[names[15-plan["strata_bits"][stratum]]]["gain_T4_minus_T0"]
        require(isclose(row["point"], full-alternative) and row["registered_local_omission"] is
                (row["point"] >= .03 and row["simultaneous_lower_95pct"] > 0), "Omission gate differs")
    require({name for name, row in omissions.items() if row["registered_local_omission"]} == {"event", "other"},
            "Omission set differs")
    if args.data:
        regenerate(plan, seal)
    print("Verified 16 subsets, six checkpoints, the paired localization gates, and the fidelity receipts.")


if __name__ == "__main__":
    main()
