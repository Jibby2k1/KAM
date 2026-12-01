"""Validate generated Q/K placement selection, metrics and normalization controls."""
from hashlib import sha256
import gzip
import json
from pathlib import Path


def read(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix==".gz" else raw)


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    scope=Path(__file__).resolve().parent
    repo=scope.parents[2]
    for name,digest in read(scope/"manifest.json").items():
        assert pin(repo/name)==digest
    plan=read(scope/"protocol.json")
    lock=read(scope/"lock.json")
    assert lock["plan_sha256"]==pin(scope/"protocol.json") and lock["code_sha256"]==pin(scope/"run.py")
    outcomes=repo/"results/general_benchmarks_evidence_loss"
    primary=read(outcomes/"ld-generated-binding-query-key-placement.json.gz")
    followup=read(outcomes/"ld-generated-binding-key-normalization.json")
    selection_path=scope/"selection.json.gz"
    selection=read(selection_path)
    assert len(selection)==144 and all(row["parameters"]==2008 for row in selection)
    for row in selection:
        expected=min(row["trajectory"],key=lambda x:(-x["development"]["strict_quartets"],x["development"]["nll"],x["epoch"]))
        assert row["selected_epoch"]==expected["epoch"]
    selection_pin=sha256(gzip.decompress(selection_path.read_bytes())).hexdigest()
    assert primary["selection_sha256"]==followup["selection_sha256"]==selection_pin
    assert primary["lock_sha256"]==pin(scope/"lock.json")
    assert followup["lock_sha256"]==pin(scope/"normalization-lock.json")
    for name,digest in read(scope/"normalization-lock.json").items():
        assert digest == (selection_pin if name=="selection.json" else pin(scope/name))
    assert len(primary["primary"])==3 and all(row["passed"] for row in primary["primary"])
    assert len(primary["per_run_test"])==288
    for numeric in primary["per_run_test"]:
        m=numeric["metrics"]
        assert m["groups"]==plan["sealed_groups"]==len(m["bit_correct_per_group"])
        assert m["strict_quartets"]==sum(m["bit_correct_per_group"])
    expected={
        (False,"query","affine"):0, (False,"query","silu_query"):1,
        (False,"split","affine"):1, (False,"key","affine"):0,
        (False,"key","silu_key"):1, (True,"key","affine"):1,
        (True,"query","affine"):0,
    }
    for row in primary["test_groups"]:
        key=(row["cosine"],row["lane"],row["head"])
        if key in expected:
            assert row["strict_by_seed"]==[expected[key]]*len(plan["seeds"])
    assert followup["passed"] and len(followup["results"])==12
    successes={"key_only_normalization","native","analytic_ideal"}
    for row in followup["results"]:
        assert row["groups"]==256
        assert all(count==(256 if arm in successes else 0) for arm,count in row["conditions"].items())
    print("Verified 144 fit selections, 288 primary result cells, and 3,072 fresh normalization interventions.")


if __name__=="__main__":
    main()
