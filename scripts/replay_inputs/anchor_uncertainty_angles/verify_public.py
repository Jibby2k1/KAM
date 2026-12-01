"""Check the locked robust-anchor simulation outcomes."""
from hashlib import sha256
import gzip
import json
from pathlib import Path


def main():
    base=Path(__file__).resolve().parent
    repo=base.parents[2]
    for rel,pin in json.loads((base/"manifest.json").read_bytes()).items():
        assert sha256((repo/rel).read_bytes()).hexdigest()==pin
    path=repo/"results/general_benchmarks_evidence_loss/ld-generated-anchor-angle-certificate.json.gz"
    data=json.loads(gzip.decompress(path.read_bytes()))
    assert data["passed"] and len(data["rows"])==432
    assert data["total_queries"]==sum(row["queries"] for row in data["rows"])==221184
    assert data["tie_witnesses"]==sum(row["verified_tie_witnesses"] for row in data["rows"])==9973
    for row in data["rows"]:
        bounds=row["accepted"]
        assert bounds["cauchy_shared"]<=bounds["angular_shared"]<=row["naive_correct"]
        assert bounds["cauchy_independent"]<=bounds["angular_independent"]<=bounds["angular_shared"]
    primary=data["primary"]
    assert abs(primary["isotropic"]["angular_shared"]-0.9752604166666666)<1e-12
    assert abs(primary["isotropic"]["cauchy_shared"]-0.6953125)<1e-12
    assert primary["shared_key_noise"]["angular_independent"]==0
    print("Verified 221,184 generated anchor decisions, the adoption threshold and 9,973 tie controls.")


if __name__=="__main__":
    main()
