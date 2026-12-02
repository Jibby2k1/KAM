"""Independently seal exact-target ContractNLI BM25 without model scores or gold."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
from math import fsum, log1p
from pathlib import Path
import os
import re

import numpy as np

from project_tokens_e430 import (PROSPECT, ROLES, STUDY, digest, json_bytes, load_blind, parse_json,
                                 provenance, read, require, validate_document, write)

WORD = re.compile(r"[\w]+", re.UNICODE)


def lexical_scores(query, passages):
    terms = sorted(set(WORD.findall(query.casefold())))
    docs = [Counter(WORD.findall(p.casefold())) for p in passages]
    frequency = Counter(t for t in terms for doc in docs if doc[t])
    weights = {t: log1p((len(docs) - frequency[t] + .5) / (frequency[t] + .5)) for t in terms}
    avg = max(1., fsum(sum(doc.values()) for doc in docs) / len(docs))
    scores = []
    for doc in docs:
        normalization = .3 + .9 * sum(doc.values()) / avg
        scores.append(fsum(weights[t] * 2.2 * doc[t] / (doc[t] + normalization) for t in terms))
    return scores


def project_lexical(docs, expected_questions, expected_candidates):
    scores, indptr, blanks = [], [0], 0
    for doc in docs:
        validate_document(doc)
        target_spans = [doc["text"][a:b] for a,b in doc["spans"]]
        empty = [i for i,s in enumerate(target_spans) if not s.strip()]
        for h in doc["hypotheses"]:
            b = lexical_scores(h,target_spans)
            require(all(b[i] == 0 for i in empty), "native_whitespace_targets_must_score_zero")
            scores.extend(b)
            indptr.append(len(scores))
            blanks+=len(empty)
    values=np.asarray(scores,np.float64)
    starts=np.asarray(indptr,np.int64)
    require(len(starts)==expected_questions+1 and len(values)==expected_candidates
            and np.isfinite(values).all(),"exact_lexical_occurrence_geometry")
    return values,starts,blanks


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=ROLES,required=True)
    for name in ("source","verifier","token-receipt","tokens","output"):
        cli.add_argument("--"+name,type=Path,required=name!="verifier")
    cli.add_argument("--training-source-sha256")
    cli.add_argument("--training-verifier-sha256")
    cli.add_argument("--token-receipt-sha256",required=True)
    args=cli.parse_args()
    provenance()
    docs,nq,nk,blind_pin,source_pin,verify_pin=load_blind(
        args.role,args.source,args.verifier,args.training_source_sha256,args.training_verifier_sha256)
    receipt=parse_json(read(args.token_receipt,128_000,args.token_receipt_sha256))
    require(receipt["study"]==STUDY and receipt["protocol_sha256"]==PROSPECT and receipt["role"]==args.role
            and receipt["blind_input_sha256"]==blind_pin and receipt["source_safe_sha256"]==source_pin
            and receipt["source_verifier_sha256"]==verify_pin and receipt["questions"]==nq
            and receipt["candidate_instances"]==nk and receipt["gold_or_model_scores_opened"] is False,
            "lexical_and_E5_source_receipt_mismatch")
    token_bytes=read(args.tokens,256_000_000,receipt["tokens_sha256"],private=True)
    scores,starts,blanks=project_lexical(docs,nq,nk)
    with np.load(BytesIO(token_bytes),allow_pickle=False) as original:
        require(starts.dtype==original["candidate_indptr"].dtype
                and np.array_equal(starts,original["candidate_indptr"]),"lexical_and_E5_original_occurrence_mismatch")
    args.output.mkdir(mode=0o700)
    path=args.output/"lexical.private.npz"
    with os.fdopen(os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"wb") as f:
        np.savez(f,scores=scores,candidate_indptr=starts)
    out={"study":"kam-contractnli-e430-exact-target-bm25-v1","protocol_sha256":PROSPECT,
         "role":args.role,"source_safe_sha256":source_pin,"source_verifier_sha256":verify_pin,
         "blind_input_sha256":blind_pin,"token_receipt_sha256":args.token_receipt_sha256,
         "tokens_sha256":receipt["tokens_sha256"],"scores_sha256":digest(path.read_bytes()),
         "implementation_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"questions":nq,
         "candidate_instances":nk,"zero_scored_whitespace_target_occurrences":blanks,
         "target_original_span_only":True,"gold_or_model_scores_opened":False}
    write(args.output/"lexical-receipt.safe.json",json_bytes(out))
    print(digest(json_bytes(out)))


if __name__ == "__main__":
    main()
