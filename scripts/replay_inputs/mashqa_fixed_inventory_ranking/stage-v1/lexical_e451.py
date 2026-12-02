"""Exact shared E441 BM25 over MASH-QA literal questions and sentence lists."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from custody_e451 import BLIND_STUDY, HERE, LEXICAL_STUDY, PROTOCOL, ROLES, digest, handoff, io, lex0, need, rank0, tokens, token_arrays


def produce(a):
    need(digest((HERE/'PROSPECTIVE_E451.md').read_bytes())==PROTOCOL,'e451-exact-preregistered-lexical-path')
    s=handoff(a.handoff,a.handoff_sha256,a.e450_stage_sha256)
    r=s['roles'][a.role]
    tok=tokens(a.role,a.tokens,a.token_receipt_sha256,s,a.handoff_sha256)
    reader=io.stable_json(io.read_bytes(a.blind,r['blind_sha256'],64*1024**2))
    need(type(reader) is dict and reader['study']==BLIND_STUDY,'e451-original-blind-reader-text-role')
    scores,offsets=lex0.arrays_from({**reader,'study':lex0.E437},a.role,r)
    _,(_,_,_,expected,_,_)=token_arrays(a.role,a.tokens,tok,s,a.handoff_sha256)
    need(np.array_equal(offsets,expected) and np.isfinite(scores).all() and (scores>=0).all(),
         'e451-lexical-full-exact-occurrence-ABI')
    io.fresh_owner(a.output)
    raw=rank0.numeric_archive({'scores':scores,'candidate_indptr':offsets})
    saved=io.write_new(a.output/'lexical.private.npz',raw)
    info={'study':LEXICAL_STUDY,'role':a.role,'protocol_sha256':PROTOCOL,'source_safe_sha256':a.handoff_sha256,
          'token_receipt_sha256':a.token_receipt_sha256,'tokens_sha256':tok['tokens_sha256'],'blind_input_sha256':r['blind_sha256'],
          'scores_sha256':saved,'implementation_sha256':digest((HERE/'lexical_e451.py').read_bytes()),
          'gold_or_model_scores_opened':False,'occurrence_geometry_exact':True}
    return io.write_new(a.output/'lexical-receipt.safe.json',io.encode(info))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=ROLES,required=True)
    for f in ('handoff','blind','tokens','output'):
        p.add_argument('--'+f,type=Path,required=True)
    for f in ('e450-stage-sha256','handoff-sha256','token-receipt-sha256'):
        p.add_argument('--'+f,required=True)
    try:
        print(produce(p.parse_args()))
    except (OSError,ValueError,TypeError,RuntimeError,KeyError,OverflowError):
        raise SystemExit('e451-blind-lexical-role-verification') from None


if __name__=='__main__':
    main()
