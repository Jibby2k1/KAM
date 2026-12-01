#!/usr/bin/env python3
"""Read aggregate-only receipts and verify preregistered rank custody and statistics."""
import ast
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify():
    lock=read(ROOT/"run-lock.json")
    score_path=ROOT/"aggregate-receipt.json"
    readback=ROOT/"independent-score-readback.json"
    score=read(score_path)
    sealed=read(ROOT/"rank-seal.json")
    source=ROOT/"dense_scout.py"
    assert lock["script_sha256"] == digest(source)
    assert score["lock_sha256"] == sealed["lock_sha256"] == digest(ROOT/"run-lock.json")
    rank_ref = ROOT/"restricted/ranks.json.gz"
    assert score["rank_sha256"] == sealed["sha256"] == digest(rank_ref)
    assert digest(score_path)==digest(readback)
    n=score["paired_body_and_verbatim_cases"]
    assert n==163 and score["both_captures"]==2 and score["lexical_top128_rank_records_exactly_replayed"]==4*n
    assert score["runtime"]==lock["runtime"]
    close = score["cold_ms_and_cache"]
    assert 0 < close["unique_passages"] < close["candidate_instances"]
    assert close["candidate_instances"]==sum(row["candidates"] for row in score["timing_by_capture"])
    for lane, arms in score["recall_counts"].items():
        methods=score["paired_joint_outcomes"][lane]
        for arm,measure in arms.items():
            previous=0
            for depth in map(str,lock["ranking"]["depths"]):
                a=measure[depth]
                assert previous <= a["joint"] <= min(a["early"],a["late"]) <= n
                assert a["joint"] >= a["early"] + a["late"] - n
                previous=a["joint"]
                if arm!="lexical":
                    pair=methods[arm+"_vs_lexical"][depth]
                    assert sum(pair.values())==n
                    assert pair.get("both",0)+pair.get("arm_only",0)==a["joint"]
                    assert pair.get("both",0)+pair.get("lexical_only",0)==arms["lexical"][depth]["joint"]
    code=ast.parse(source.read_text())
    funcs={node.name:node for node in code.body if isinstance(node, ast.FunctionDef)}
    checks={node.func.attr:node.lineno for node in ast.walk(funcs["score"]) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and node.func.attr=="read_gzip"}
    assert all(node.value not in ("paired-labels.json.gz","restricted/paired-labels.json.gz") for node in ast.walk(funcs["rank"])
               if isinstance(node,ast.Constant) and isinstance(node.value,str))
    assert min(node.lineno for node in ast.walk(funcs["score"]) if isinstance(node,ast.Assert)) < checks["read_gzip"]
    assert all(score[key]==0 for key in ("new_network_acquisitions","natural_evaluation_sources_opened","models_trained"))
    print(json.dumps({"verified":True,"replayed_aggregate_sha256":digest(score_path),"rank_artifact_sha256":sealed["sha256"]},sort_keys=True))


if __name__=="__main__":
    assert __debug__
    verify()
