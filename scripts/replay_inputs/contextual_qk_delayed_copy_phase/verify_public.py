"""Reconcile the frozen phase/crop result against aggregate and parent receipts."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
from io import BytesIO
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
GEOMETRY = ROOT.parent / "contextual_qk_geometry"
FILES = ("phase_diagnostic.py", "phase-protocol.json", "phase-execution-lock.json", "README.md",
         "verify_public.py", "receipts/input-seal.json", "receipts/independent-fidelity.json",
         "receipts/result.json")


def read(file):
    return json.loads(file.read_bytes())


def digest(file):
    with file.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def verify_data(plan, seal):
    import numpy as np
    from phase_diagnostic import seeded_data, verify_copy_invariants
    generated = seeded_data(plan)
    raw = dict(zip(("wide", "short", "labels", "delays"), generated, strict=True))
    require({name: sha256(array.tobytes()).hexdigest() for name, array in raw.items()}
            == seal["tensor_sha256"], "Recreated array bytes differ")
    output = BytesIO()
    np.savez(output, **raw)
    require(sha256(output.getvalue()).hexdigest() == seal["archive_sha256"], "Recreated archive differs")
    require(verify_copy_invariants(*generated, plan) == seal["generated_copy_invariants"],
            "Copy invariants differ")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="store_true", help="Recreate and verify generated arrays without models")
    args = parser.parse_args()
    require(read(ROOT / "publication-manifest.json") == {
        "version": 1, "sha256": {name: digest(ROOT / name) for name in FILES}}, "Publication hashes differ")
    protocol, execution = (read(ROOT / p) for p in ("phase-protocol.json", "phase-execution-lock.json"))
    seal, result, fidelity = (read(ROOT / "receipts" / p) for p in
                               ("input-seal.json", "result.json", "independent-fidelity.json"))
    require(execution == {"code_sha256": digest(ROOT / "phase_diagnostic.py"),
                          "protocol_sha256": digest(ROOT / "phase-protocol.json")}, "Phase code lock differs")
    require(seal["execution_lock_sha256"] == digest(ROOT / "phase-execution-lock.json")
            and seal["models_forwarded"] == 0 and all(v == 0 for v in seal["parent_exact_input_overlaps"].values()),
            "Phase input admission differs")
    require(result["input_seal_sha256"] == fidelity["input_seal_sha256"] == digest(ROOT / "receipts/input-seal.json")
            and fidelity["result_sha256"] == digest(ROOT / "receipts/result.json")
            and fidelity["regenerated_archive_sha256"] == seal["archive_sha256"]
            and fidelity["regenerated_exact_input_seal"], "Independent verification is detached")

    for name, expected in protocol["parent_files_sha256"].items():
        if name.startswith("locked-v1/"):
            path = GEOMETRY / "receipts" / Path(name).name
        else:
            path = GEOMETRY / name
        require(digest(path) == expected, "Archived parent identity differs")
    parent_checkpoints = read(GEOMETRY / "receipts/checkpoint-attestation.json")["fits"]
    require(set(seal["fits"]) == set(result["phase_zero_bitwise_parity"])
            and len(seal["fits"]) == fidelity["phase_zero_bitwise_checkpoints"] == 15
            and fidelity["phase_zero_bitwise_logit_elements"] == 15*2*80*70
            and all(result["phase_zero_bitwise_parity"].values()), "Phase identity fidelity differs")
    for name, lock in seal["fits"].items():
        parent = parent_checkpoints[name]
        require(lock["fit_receipt_sha256"] == parent["fit_sha256"]
                and lock["checkpoint_sha256"] == parent["checkpoint_sha256"]["1024"], "Parent checkpoint detached")

    recorded = result["decisions"]
    primary = recorded["primary_T4_minus_T0"]
    for condition, target in primary["gains"].items():
        candidate = result["by_arm"]["T4"][condition]["accuracy_by_seed"]
        control = result["by_arm"]["T0"][condition]["accuracy_by_seed"]
        by_seed = [a-b for a, b in zip(candidate, control, strict=True)]
        require(by_seed == target["seed_deltas"] and isclose(mean(by_seed), target["delta"]), "Primary score differs")
    short, wide = (primary["gains"][name]["delta"] for name in ("short_native", "wide_native"))
    pattern, shift = (primary[name] for name in ("short_native_minus_wide_native",
                                                "wide_aligned_minus_wide_native"))
    require(isclose(pattern["delta"], short-wide)
            and isclose(shift["delta"], primary["gains"]["wide_aligned"]["delta"]-wide), "Interaction differs")
    pass_pattern = short >= .03 and wide <= 0 and pattern["delta"] >= .03 and pattern["paired_95pct"][0] > 0
    pass_shift = (pass_pattern and shift["delta"] >= .03 and shift["paired_95pct"][0] > 0
                  and shift["positive_seeds"] >= 2 and recorded["T4_absolute_wide_phase_shift"]["delta"] > 0)
    require(recorded["reproduced_pattern"] is pass_pattern is True
            and recorded["support_for_phase_contribution"] is pass_shift is True, "Registered decisions differ")
    if args.data:
        verify_data(protocol, seal)
    print("Verified 15 parent fits, 1024 copy episodes, phase-zero fidelity, and both registered gates.")


if __name__ == "__main__":
    main()
