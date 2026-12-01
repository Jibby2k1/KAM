"""Verify orientation-panel selection, exact collisions and held-out outcomes."""
from hashlib import sha256
import gzip
import json
from pathlib import Path


def read(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix==".gz" else raw)


def main():
    work=Path(__file__).resolve().parent
    repo=work.parents[2]
    for rel,pin in read(work/"manifest.json").items():
        assert sha256((repo/rel).read_bytes()).hexdigest()==pin
    outcomes=repo/"results/general_benchmarks_evidence_loss/ld-generated-binding-local-orientation.json.gz"
    result=read(outcomes)
    lock_bytes=(work/"lock.json").read_bytes()
    selection_bytes=gzip.decompress((work/"selection.json.gz").read_bytes())
    assert result["lock_sha256"]==sha256(lock_bytes).hexdigest()
    assert result["selection_sha256"]==sha256(selection_bytes).hexdigest()
    selected=json.loads(selection_bytes)
    assert len(selected)==36 and all(x["parameters"]==3282 for x in selected)
    assert result["primary_gate"] and len(result["results"])==72
    assert len(result["summaries"])==12
    for row in result["results"]:
        metric=row["score"]
        flags=metric["bit_correct_per_group"]
        scopes=row["scope"],row["head"],row["subspace"]
        assert metric["groups"]==len(flags)==192
        assert metric["strict_quartets"]==sum(flags)
        if scopes[0]=="opaque":
            assert metric["views_correct"]<=1536
        succeeds=(scopes[0]=="anchored" or scopes==("concatenated","silu_both","familiar"))
        assert metric["strict_quartets"]==(192 if succeeds else 0)
        if scopes[0]=="anchored":
            assert row["wrong"]["views_correct"]==0
    print("Verified 36 sealed selections and 1,152 group outcomes in each coordinate support.")


if __name__=="__main__":
    main()
