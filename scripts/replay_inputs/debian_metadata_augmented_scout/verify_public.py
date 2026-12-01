#!/usr/bin/env python3
"""Verify the signed-source profile comparison aggregate and archived programs."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULT=ROOT.parents[2]/"results/general_benchmarks_evidence_loss/ld-debian-gtr-asof-metadata.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    package=read(ROOT/"publication-manifest.json")
    for name,pin in package["published_source_sha256"].items():
        assert digest(ROOT/name)==pin
    result=read(RESULT)
    lock=read(ROOT/"run-lock.json")
    seal=read(ROOT/"rank-seal.json")
    check=read(ROOT/"verification.json")
    assert package["byte_exact_readback"] and check["verified"]
    assert digest(RESULT)==package["aggregate_sha256"]==check["replayed_aggregate_sha256"]
    assert lock["script_sha256"]==digest(ROOT/"metadata_scout.py")
    assert result["lock_sha256"]==seal["lock_sha256"]==digest(ROOT/"run-lock.json")
    assert result["rank_sha256"]==seal["rank_sha256"]==check["sealed_rank_sha256"]
    assert result["cases"]==result["exact_verbatim_registry_both_dates"]==163
    assert list(result["original_synopsis_rank_records_reproduced"].values())==[652]*3
    for methods in result["quality"].values():
        for depths in methods.values():
            for row in depths.values():
                cells=row["contingency"]
                assert sum(cells.values())==163
                assert row["baseline"]["joint"]==cells.get("both",0)+cells.get("loss",0)
                assert row["metadata"]["joint"]==cells.get("both",0)+cells.get("rescue",0)
    print("Public as-of metadata experiment, rank binding, and paired summary verified.")


if __name__=="__main__":
    assert __debug__
    main()
