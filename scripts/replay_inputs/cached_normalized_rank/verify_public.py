"""Verify the generated cached-normalization timing and ordered-output receipt."""
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def main():
    work=Path(__file__).resolve().parent
    repo=work.parents[2]
    for path,pin in read(work/"manifest.json").items():
        assert sha256((repo/path).read_bytes()).hexdigest()==pin
    plan=read(work/"protocol.json")
    result=read(repo/"results/general_benchmarks_evidence_loss/ld-generated-cached-normalized-key-rank.json")
    assert result["protocol_sha256"]==sha256((work/"protocol.json").read_bytes()).hexdigest()
    assert result["lock_sha256"]==sha256((work/"lock.json").read_bytes()).hexdigest()
    assert len(result["cells"])==54 and len(result["cache"])==9
    assert all(row["max_score_discrepancy"]>=0 and row["largest_certified_error_fraction"]<1 for row in result["cells"])
    assert sum(row["queries_total"] for row in result["cells"])==7380
    assert sum(row["unchecked_rank_changes"] for row in result["cells"])==2556
    assert sum(row["unchecked_membership_changes"] for row in result["cells"])==2461
    assert sum(row["valid_rows"] for row in result["cells"])==2015
    assert all(row["additional_cache_bytes"]==4*plan["axes"]["width"]*row["store"] for row in result["cache"])
    primary=[row for row in result["cells"] if row["mode"]=="continuous" and row["store"] in (4096,16384)
             and row["batch"] in (8,32) and row["k"]==64]
    assert len(primary)==4 and not result["primary_gate"]
    assert all(row["valid_batches"]==0 and row["paired_runtime_ratio_min_median_max"]["guarded"][1]>.90
               for row in primary)
    print("Verified 7,380 rank cases, stored score fidelity, and four missed guarded speed gates.")


if __name__=="__main__":
    main()
