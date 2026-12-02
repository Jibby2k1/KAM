"""Generate sealed fit and tuning BM25 scores from the unchanged FinQA candidate wires."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "finqa_evidence_rank_e424" / "owner-eval-stage-v1"))
from evaluate_finqa import (digest, ordered_candidate_scores, private_pin, rank_rows, require, sealed_json)

SOURCE = "570a1776d484138ecbe15f2635eadc11184f254a106931eefac8f1269767b4c3"
COUNTS = {"fit": (3021, 93454), "tuning": (449, 13197)}


def emit(projection, role, output):
    t0 = perf_counter()
    authority = projection / "source.safe.json"
    require(digest(authority) == SOURCE, "fixed train-internal source differs")
    state = json.loads(authority.read_bytes())
    n, m = COUNTS[role]
    name = f"{role}-blind-wire.jsonl"
    pin = state["artifacts"][name]
    require(state["status"] == "train_roles_verified_after_whole_component_quarantine"
            and state["census"]["role_counts"][role]["questions"] == n,
            "frozen lexical source role differs")
    wire = private_pin(projection / "owner-private" / name, pin)
    with wire.open() as stream:
        scores, indptr = ordered_candidate_scores(map(json.loads, stream))
    require(len(indptr) == n + 1 and scores.shape == (1, m)
            and np.isfinite(scores).all() and digest(wire) == pin,
            "lexical train role denominator or source differs")
    ranks = rank_rows(scores, indptr)
    output.mkdir(mode=0o700)
    path = output / "lexical-rank.private.npz"
    with os.fdopen(os.open(path, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600), "wb") as stream:
        np.savez(stream, scores=scores, candidate_indptr=indptr, ranked_ordinals=ranks)
    return sealed_json(output / "lexical.safe.json", {
        "study": "e426-finqa-bm25-blind-v1", "role": role,
        "source_safe_sha256": SOURCE, "blind_wire_sha256": pin,
        "rank_sha256": digest(path), "candidate_instances": m, "questions": n,
        "ranking_wall_s": perf_counter() - t0, "gold_opened": False,
        "implementation_sha256": digest(Path(__file__)),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--projection",type=Path,required=True)
    parser.add_argument("--role",choices=sorted(COUNTS),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(emit(args.projection,args.role,args.output))
