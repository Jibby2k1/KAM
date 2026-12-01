"""Authenticate all fit receipts and emit only work, geometry and development aggregates."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


FIT_SEAL = "d0589fdb8f21dcff39f0b5b9bf066d0a2dffafd2066aa6f2d33e0caa960a3a8b"


def projection(work):
    wire = (work / "fit-group-seal.json").read_bytes()
    assert sha256(wire).hexdigest() == FIT_SEAL
    seal = json.loads(wire)
    assert seal["phase"] == "sealed-before-held" and seal["competence_passed"] is True
    out = {}
    for seed, pins in seal["checkpoint_pins"].items():
        data = (work / f"seed-{seed}" / "fit-receipt.json").read_bytes()
        assert sha256(data).hexdigest() == pins["fit_receipt_sha256"]
        receipt = json.loads(data)
        assert receipt["phase"] == "fit-development-only" and not receipt["held_inputs_opened"]
        assert receipt["seed"] == int(seed) and receipt["data_seal_sha256"] == seal["data_seal_sha256"]
        arms = {}
        for name, arm in receipt["arms"].items():
            small = {}
            for mode, run in arm["modes"].items():
                assert run["checkpoint_sha256"] == pins["checkpoints"][f"{name}-{mode}"]
                small[mode] = {"scores": {
                    age: {k: row[k] for k in ("nll", "targets", "fourth_fifth_ties", "routed_rows",
                                             "ce", "kl", "unclipped_norm", "clip_factor") if k in row}
                    for age, row in run["scores"].items()},
                    **{k: run[k] for k in ("fit_sync_s", "scoring_and_audit_s", "peak_added_allocated_b",
                                          "checkpoint_sha256")}}
            arms[name] = {"origin_snapshot_sha256": arm["snapshot_sha256"],
                          "diagnostics": arm["matched_first_update"], "commissioning": arm["commissioning"],
                          "fidelity": arm["fidelity"], "paired_route_census_by_age": arm["paired_route_census_by_age"],
                          "modes": small}
        out[seed] = {"fit_receipt_sha256": pins["fit_receipt_sha256"],
                     **{k: receipt[k] for k in ("job_id", "projected_seed_gpu_s", "program_s",
                                                "train_schedule_sha256")}, "arms": arms}
    assert len(out) == 3 and all(len(r["arms"]) == 2 for r in out.values())
    return {"fit_only_no_held_open": True, "fit_group_seal_sha256": FIT_SEAL,
            "data_seal_sha256": seal["data_seal_sha256"], "reference_development_gains": seal["reference_development_gains"],
            "by_seed": out}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    print(json.dumps(projection(p.parse_args().work), sort_keys=True))
