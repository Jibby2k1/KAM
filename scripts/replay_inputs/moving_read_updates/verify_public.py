"""Verify scalar outcomes and exact retained-drift identities from the generated grid."""
from hashlib import sha256
import gzip
import json
from pathlib import Path


def read(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix==".gz" else raw)


def main():
    scope=Path(__file__).resolve().parent
    root=scope.parents[2]
    for path,pin in read(scope/"manifest.json").items():
        assert sha256((root/path).read_bytes()).hexdigest()==pin
    report=read(root/"results/general_benchmarks_evidence_loss/ld-generated-moving-read-updates.json.gz")
    assert report["lock_sha256"]==sha256((scope/"lock.json").read_bytes()).hexdigest()
    assert report["primary_pass"]
    assert len(report["records"])==1600 and len(report["summaries"])==200
    assert sum(row["steps_to_first_one_percent"] is None for row in report["records"])==57
    assert max(row["telescope_max_error"] for row in report["records"])<3e-15
    primary={row["arm"]:row for row in report["summaries"]
             if (row["angle"],row["overlap"],row["path"])==(.2,.875,"precess")}
    assert all(row["resolved"]==8 for row in primary.values())
    assert .022<primary["current"]["historical_max_median"]<.023
    assert .30<primary["joint"]["live_weight_max_median"]<.31
    assert .02<primary["joint_transport"]["live_weight_max_median"]<.021
    assert primary["joint"]["updates_median"]==28.5 and primary["joint_transport"]["updates_median"]==57
    print("Verified 1,600 moving-read trajectories, the historical drift gate and exact endpoints.")


if __name__=="__main__":
    main()
