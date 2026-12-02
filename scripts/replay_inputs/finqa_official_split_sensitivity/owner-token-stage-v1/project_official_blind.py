"""Seal only FinQA official test’s identical ordered E5 and BM25 numeric carrier."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

import evaluate_finqa as ev
import project_tokens as tokens

SOURCE="7f3b5dfc9a0ca8f96cd4b89cbde29c7043926460dff66663959b452d7c0da7e1"
WIRE="6d05edf0f2921104c3ea01a5fa8d575c45f6d95aaf7e2c91e6113d44a4146876"
POLICY="38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4"
Q,C=1147,35862


def write_arrays(path, bits):
    with os.fdopen(os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600),"wb") as handle:
        np.savez_compressed(handle,**bits)


def stage(args):
    r = args.projection/"source.safe.json"
    ev.require(ev.digest(r)==SOURCE,"frozen official test source receipt")
    state=json.loads(r.read_bytes())
    ev.require(state["status"]=="official_test_source_qualified" and state["source_role"]=="official-test"
               and state["full_native_census"]["questions"]==Q
               and state["full_native_census"]["ordered_candidate_instances"]==C
               and state["artifacts"]["blind-wire.jsonl"]==WIRE,
               "official scope or carrier changed")
    blind=ev.private_pin(args.projection/"owner-private"/"blind-wire.jsonl",WIRE)
    raw=blind.read_bytes()
    rows=[json.loads(row) for row in raw.splitlines()]
    payload,details=tokens.project(rows,tokens.initialize_tokenizer(args.tokenizer),
                                   expected_rows=Q,expected_candidates=C)
    stamp=perf_counter()
    bm,offs=ev.ordered_candidate_scores(rows)
    ev.require(ev.digest(blind)==WIRE and bm.shape==(1,C) and np.isfinite(bm).all()
               and np.array_equal(offs,payload["candidate_indptr"]),
               "same original candidate positions under both projections")
    rank=ev.rank_rows(bm,offs)
    lexical_clock=perf_counter()-stamp
    args.output.mkdir(mode=0o700)
    for role in ("blind","lexical"):
        (args.output/role).mkdir(mode=0o700)
    token_file=args.output/"blind"/"tokens.private.npz"
    write_arrays(token_file,payload)
    t=ev.sealed_json(args.output/"blind"/"token-receipt.safe.json",{
        "study":"kam-finqa-frozen-e5-test-input-e431-v1","role":"official-test",
        "source_safe_sha256":SOURCE,"blind_input_sha256":WIRE,
        "tokenizer_sha256":tokens.SOURCE_LOCK["files"]["tokenizer.json"],
        "encoder_revision":tokens.SOURCE_LOCK["revision"],"tokens_sha256":ev.digest(token_file),
        "long_input_policy_sha256":POLICY,**details,
    })
    lexical_file=args.output/"lexical"/"lexical-rank.private.npz"
    write_arrays(lexical_file,{"scores":bm,"candidate_indptr":offs,"ranked_ordinals":rank})
    b=ev.sealed_json(args.output/"lexical"/"lexical.safe.json",{
        "study":"e431-finqa-official-test-bm25-blind-v1","role":"official-test",
        "source_safe_sha256":SOURCE,"blind_wire_sha256":WIRE,"rank_sha256":ev.digest(lexical_file),
        "candidate_instances":C,"questions":Q,"ranking_wall_s":lexical_clock,"gold_opened":False,
        "implementation_sha256":ev.digest(Path(__file__)),
    })
    print(json.dumps({"token_receipt_sha256":t,"lexical_receipt_sha256":b}))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("projection","tokenizer","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    stage(parser.parse_args())
