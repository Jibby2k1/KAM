"""Verify count-only source qualification without opening DROP data."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT/name).read_bytes())


def digest(name):
    return sha256((ROOT/name).read_bytes()).hexdigest()


def main():
    m=load("publication-manifest.json")
    assert set(m["sha256"])=={p.name for p in ROOT.iterdir() if p.name!="publication-manifest.json"}
    assert all(digest(name)==pin for name,pin in m["sha256"].items())
    plan=load("protocol.json")
    lock=load("execution-lock.json")
    assert all(digest(name)==pin for name,pin in lock.items())
    r=load("aggregate.json")
    v=load("independent-verification.json")
    assert v["replayed_aggregate_sha256"]==digest("aggregate.json")
    assert r["execution_sha256"]==digest("execution-lock.json")
    assert r["official_archive_sha256"]==plan["official_archive"]["sha256"]
    assert r["fixture"]==load("fixture.json")
    p=r["phase_counts"]
    total=sum(sum(x["qa_dispositions"].values()) for x in p.values())
    matched=total-sum(x["qa_dispositions"]["question_pattern"] for x in p.values())
    assert total==4285 and matched==31
    assert r["joined_components"]==r["publisher_dev_passages"]-r["component_metadata"]["exact_text_joins"]
    assert r["bounded_roster_components"]==sum(q["components_in_roster"] for q in p.values())==256
    assert all(x["required_components"]==plan["structural_floor"][kind] for kind,x in p.items())
    assert all(x["structurally_qualified_components"]==0 for x in p.values()) and r["structural_capacity_pass"] is False
    assert r["maximum_reviewable_components_if_distinct"]==0
    assert r["external_cross_benchmark_overlap"]["status"]=="not reached after structural stop"
    assert all(r[k]==0 for k in ("publisher_hidden_test_members_opened","model_outputs",
               "generated_evaluation_prompts","human_review_packets_written"))
    print("Verified the count-only DROP source stop, unchanged source locks and zero downstream materialization.")


if __name__=="__main__":
    main()
