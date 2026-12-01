"""Verify both family-calibration source seals and aggregate decisions."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def audit_thresholds(scope, payload, key):
    assert payload["lock_sha256"]==pin(scope/"lock.json")
    assert payload[key]==pin(scope/"thresholds.json")


def main():
    scope=Path(__file__).resolve().parent
    repo=scope.parents[2]
    for rel,pinned in read(scope/"manifest.json").items():
        assert pin(repo/rel)==pinned
    results=repo/"results/general_benchmarks_evidence_loss"
    first=read(results/"ld-generated-anchor-family-calibration.json")
    followup=read(results/"ld-generated-anchor-replicate-calibration.json")
    audit_thresholds(scope/"global",first,"thresholds_sha256")
    audit_thresholds(scope/"replicated",followup,"calibration_sha256")
    assert not first["registered_gate"] and first["zero_mistakes_inside_contained_radii"]
    assert followup["primary_passed"] and followup["within_bounds_certified_errors"]==0
    assert len(first["rows"])==144 and len(followup["records"])==54
    summaries={(row["mode"],row["rate"],row["method"]):row for row in first["summaries"]}
    assert len(summaries)==18
    baseline=summaries["exchangeable",5,"family_max"]
    assert (baseline["families_all_contained"],baseline["families"],baseline["accepted_views"])==(11767,12288,32)
    for row in first["rows"]:
        assert row["rows_contained"]<=row["views"] and row["mistakes"]<=row["accepted_views"]
    for receipt in read(scope/"global"/"thresholds.json"):
        family_max=receipt["calibrations"]["5"]["family_max"]
        assert family_max["rank"]==184 and family_max["calibration_count"]==192
    sums={(row["mode"],row["method"]):row for row in followup["aggregate"]}
    nominal=sums["nominal","four_observations"]
    shifted=sums["severity_times_1_8","four_observations"]
    hidden=sums["shared_query_anchor_identity_error","four_observations"]
    assert (nominal["family_contained"],nominal["accepted"],nominal["incorrect_accepted"])==(8894,62073,0)
    assert (shifted["family_contained"],shifted["accepted"],shifted["incorrect_accepted"])==(8894,27347,0)
    assert (hidden["family_contained"],hidden["accepted"],hidden["incorrect_accepted"])==(7056,62065,12794)
    for mode,method in product({row["mode"] for row in followup["records"]},{row["method"] for row in followup["records"]}):
        rows=[row for row in followup["records"] if (row["mode"],row["method"])==(mode,method)]
        grand=sums[mode,method]
        for key in set(grand)-{"mode","method"}:
            assert grand[key]==sum(row[key] for row in rows)
    print("Verified sealed calibration ranks and both contained and shifted family outcomes.")


if __name__=="__main__":
    main()
