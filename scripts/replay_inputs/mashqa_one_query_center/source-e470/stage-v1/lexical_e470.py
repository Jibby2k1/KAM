"""Run unchanged E441 BM25 on the one-query E466 text carrier inside owner custody."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import common_e470 as c


def compute(reader, offsets, shape, lexical, io):
    c.need(type(reader) is dict and set(reader) == {'study', 'role', 'documents'}
           and reader['study'] == c.E466_STUDY and reader['role'] == c.ROLE
           and type(reader['documents']) is list and len(reader['documents']) == shape['questions'],
           'e470-lexical-single-query-envelope')
    handles = []
    for row in reader['documents']:
        c.need(type(row) is dict and set(row) == {'document', 'questions', 'sentences'} and io.pin(row['document'])
               and type(row['questions']) is list and len(row['questions']) == 1, 'e470-lexical-single-query-row')
        handles.append(row['document'])
    c.need(handles == sorted(set(handles)), 'e470-lexical-exact-blind-row-order')
    scores, index = lexical.arrays_from({**reader, 'study': lexical.E437}, c.ROLE, shape)
    c.need(np.array_equal(index, offsets) and index.dtype == np.int64 and scores.dtype == np.float64
           and np.isfinite(scores).all() and (scores >= 0).all(), 'e470-lexical-token-exact-occurrence-parity')
    return scores, index


def produce(args, plan=c.NATIVE):
    c.verify_stage(args.stage_sha256)
    io, custody, feature_io, lexical = c.lexical_modules()
    source = custody.safe(args.materialization, plan.source)
    shape = c.safe_source(source, plan)
    _, (_, _, _, offsets, _, _), tok = c.token_inputs(args.tokens, io, custody, feature_io, plan)
    blind = io.stable_json(io.read_bytes(args.blind, plan.wire, 64 * 1024**2))
    scores, index = compute(blind, offsets, shape, lexical, io)
    output = c.numeric_npz(scores=scores, candidate_indptr=index)
    info = {'study': c.LEXICAL_STUDY, 'role': c.ROLE, 'protocol_sha256': c.PROTOCOL, 'stage_sha256': args.stage_sha256,
            'source_safe_sha256': plan.source, 'blind_input_sha256': plan.wire, 'token_receipt_sha256': plan.token,
            'tokens_sha256': tok['tokens_sha256'], 'scores_sha256': c.pin(output), 'questions': plan.questions,
            'candidate_instances': plan.candidates, 'implementation_sha256': c.pin(Path(__file__).read_bytes()),
            'parent_e441_bm25_sha256': c.E441_LEXICAL, 'gold_or_model_scores_opened': False,
            'occurrence_geometry_exact': True}
    io.fresh_owner(args.output)
    io.write_new(args.output / 'lexical.private.npz', output)
    return io.write_new(args.output / 'lexical-receipt.safe.json', io.encode(info))


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ('materialization', 'blind', 'tokens', 'output'):
        p.add_argument('--' + arg, type=Path, required=True)
    p.add_argument('--stage-sha256', required=True)
    try:
        print(produce(p.parse_args()))
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, OverflowError):
        raise SystemExit('E470 blind lexical input or occurrence verification stopped.') from None


if __name__ == '__main__':
    main()
