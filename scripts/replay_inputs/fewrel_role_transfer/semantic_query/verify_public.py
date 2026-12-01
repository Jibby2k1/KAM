"""Verify the feature qualifications and archived matched-fit and scoring decisions."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def sha(body):
    return sha256(body).hexdigest()


def check():
    here=Path(__file__).resolve().parent
    repo=here.parents[3]
    for file,digest in read(here/"manifest.json").items():
        assert sha((repo/file).read_bytes())==digest
    f=read(here/"feature-qualification.json")
    assert f["descriptor_count"]==10
    assert f["projection_maximum_abs_cosine_change"]<=.25
    qualification=read(here/"all-new-feature-fits-sealed.json")
    assert qualification["feature_qualification_sha256"]==sha((here/"feature-qualification.json").read_bytes())
    results=repo/"results/general_benchmarks_evidence_loss"
    selections=json.loads(gzip.decompress((results/"ld05-fewrel-semantic-query-selections.json.gz").read_bytes()))
    for key,digest in qualification["seals"].items():
        s=selections[f"{key}/all-selections-sealed.json"]
        seal=json.loads(s)
        assert sha(s.encode())==digest
        feature=selections[f"{key}/features/lock.json"]
        self_audit=json.loads(feature)
        assert self_audit["unchanged_key_candidate_ids_and_role"]
        assert sha(feature.encode())==seal["feature_lock_sha256"]
        for name,choice in seal["folds"].items():
            p=selections[f"{key}/held-out-{name}/selection.json"]
            assert sha(p.encode())==choice["selection_sha256"]
            assert len(json.loads(p)["development_grid"])==24
    result=read(results/"ld05-fewrel-semantic-query.json")
    assert result["all_new_seals_sha256"]==sha((here/"all-new-feature-fits-sealed.json").read_bytes())
    macro=result["macro"]
    baseline=macro["hash"]["affine"]["pair_em"]
    assert abs(macro["semantic"]["affine"]["pair_em"]-baseline-result["paired_primary_effect"])<1e-12
    assert mean(f["geometry"]["hash"][k]["uncovered_mean_energy"]-f["geometry"]["semantic"][k]["uncovered_mean_energy"]
                for k in f["geometry"]["hash"]) == result["uncovered_energy_drop"]
    assert macro["constant"]["affine"]["pair_em"]>macro["permuted"]["affine"]["pair_em"]>baseline
    assert not result["learned_transfer_gate_pass"] and not any(result["gates"].values())
    print("Verified semantic descriptor feature locks, model selections and exact scoped score decisions.")


if __name__=="__main__":
    check()
