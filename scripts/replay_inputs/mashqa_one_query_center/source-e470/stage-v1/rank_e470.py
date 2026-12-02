"""Blind stock E451 rank adapter for E466's original-training assessment role."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

import numpy as np

import common_e470 as c


def read_features(folder, io, custody, feature_io, plan, tok, nq, nk):
    custody.ensure_dir(folder, custody.FEATURE_ROSTER)
    enc = custody.safe(folder / 'encoding.safe.json', plan.encoding)
    c.need(enc['study'] == 'kam-finqa-frozen-e5-encoded-e419-v2' and enc['role'] == c.ROLE
           and enc['source_receipt_sha256'] == plan.token and enc['input_token_sha256'] == tok['tokens_sha256']
           and enc['encoder_revision'] == custody.E5_REVISION and enc['dtype'] == 'FP32' and enc['dimension'] == 384
           and enc['canary']['same_shape_repeat_exact'] is True and enc['canary']['duplicate_exact'] is True
           and enc['native_ranked_or_any_labels_opened'] is False and enc['query']['logical_sequences'] == nq
           and enc['passage']['logical_sequences'] == nk, 'e470-exact-e419-unlabelled-features')
    raw = io.read_bytes(folder / 'features.private.npz', enc['features_sha256'], c.CAP)
    return feature_io.feature_arrays(raw, 384, nq, nk), enc


def read_lexical(folder, wanted, stage, io, custody, plan, tok, offsets):
    custody.ensure_dir(folder, custody.LEXICAL_ROSTER)
    lex = custody.safe(folder / 'lexical-receipt.safe.json', wanted)
    verified = {'study': c.LEXICAL_STUDY, 'role': c.ROLE, 'protocol_sha256': c.PROTOCOL, 'stage_sha256': stage,
                'source_safe_sha256': plan.source, 'blind_input_sha256': plan.wire, 'token_receipt_sha256': plan.token,
                'tokens_sha256': tok['tokens_sha256'], 'questions': plan.questions, 'candidate_instances': plan.candidates,
                'implementation_sha256': c.pin((c.ROOT / 'lexical_e470.py').read_bytes()),
                'parent_e441_bm25_sha256': c.E441_LEXICAL, 'gold_or_model_scores_opened': False,
                'occurrence_geometry_exact': True}
    c.need(set(lex) == set(verified) | {'scores_sha256'}
           and all(type(lex[k]) is type(v) and lex[k] == v for k, v in verified.items()), 'e470-exact-BM25-source-receipt')
    blob = io.read_bytes(folder / 'lexical.private.npz', lex['scores_sha256'], c.CAP)
    with np.load(BytesIO(blob), allow_pickle=False) as npz:
        c.need(len(npz.files) == 2 and set(npz.files) == {'scores', 'candidate_indptr'}
               and npz['candidate_indptr'].dtype == np.int64 and np.array_equal(npz['candidate_indptr'], offsets),
               'e470-original-BM25-token-offsets')
        vals = npz['scores']
    c.need(vals.dtype == np.float64 and vals.shape == (plan.candidates,) and np.isfinite(vals).all() and (vals >= 0).all(),
           'e470-finite-original-FP64-lexical')
    return vals, lex


def panel_from_inputs(args, io, custody, feature_io, plan):
    scope, (qref, kref, kinds, offsets, nq, nk), tok = c.token_inputs(args.tokens, io, custody, feature_io, plan)
    (query, key), enc = read_features(args.features, io, custody, feature_io, plan, tok, nq, nk)
    values, lex = read_lexical(args.lexical, args.lexical_sha256, args.stage_sha256, io, custody, plan, tok, offsets)
    pins = {'token_receipt_sha256': plan.token, 'encoding_receipt_sha256': plan.encoding,
            'lexical_receipt_sha256': args.lexical_sha256, 'tokens_sha256': tok['tokens_sha256'],
            'features_sha256': enc['features_sha256'], 'lexical_scores_sha256': lex['scores_sha256'],
            'source_safe_sha256': plan.source, 'blind_input_sha256': plan.wire}
    return feature_io.Corpus(scope, query, key, qref, kref, kinds, offsets, None, None, pins), values


def score_unlabelled(panel, bm25, selection, weights, fit, schedule, device):
    c.need(panel.scope.role == c.ROLE and panel.groups is None and panel.supports is None,
           'e470-only-unlabelled-one-query-inference')
    score, ranks = fit.score(panel, bm25, selection, weights, device, schedule)
    na, nc = len(fit.arms(schedule)), len(panel.kref)
    c.need(score.dtype == np.float64 and ranks.dtype == np.int32 and score.shape == ranks.shape == (na, nc)
           and np.isfinite(score).all() and panel.offsets.dtype == np.int64, 'e470-original-full-stock-score-geometry')
    for lo, hi in zip(panel.offsets[:-1], panel.offsets[1:], strict=True):
        # An independent stable lexical sort audits original local candidate identity for every arm.
        width = hi - lo
        local = np.broadcast_to(np.arange(width, dtype=np.int32), (na, width))
        correct = np.lexsort((local, -score[:, lo:hi]), axis=1)
        c.need(np.array_equal(ranks[:, lo:hi], correct), 'e470-full-local-original-order-rank-replay')
    return score, ranks


def produce(args, plan=c.NATIVE):
    c.verify_stage(args.stage_sha256)
    io, custody, feature_io, _ = c.lexical_modules()
    rank = c.load_module(c.PARENT, 'rank_e451')
    parent = c.load_module(c.PARENT, 'custody_e451')
    rank.verify_source(c.E451_STAGE)
    options = SimpleNamespace(stage_sha256=c.E451_STAGE, e450_stage_sha256=c.E450_STAGE,
                              handoff_sha256=c.E450_HANDOFF)
    begin = perf_counter()
    handoff = parent.handoff(args.e450_handoff, c.E450_HANDOFF, c.E450_STAGE)
    selected, weights = rank.selected(options, handoff, args.selection, c.E451_SELECTION, with_weights=True)
    c.need(selected['device_type'] == args.device, 'e470-original-fit-and-rank-device-type')
    if args.device == 'cuda':
        c.need(rank.torch.cuda.is_available() and rank.torch.cuda.device_count() == 1, 'e470-exactly-one-visible-CUDA-device')
    corpus, bm25 = panel_from_inputs(args, io, custody, feature_io, plan)
    scores, ranks = score_unlabelled(corpus, bm25, selected, weights, parent.fit0, rank.SCHEDULE, args.device)
    elapsed = perf_counter() - begin
    blob = c.numeric_npz(scores=scores, ranked_ordinals=ranks, candidate_indptr=corpus.offsets)
    receipt = {'study': c.RANK_STUDY, 'protocol_sha256': c.PROTOCOL, 'stage_sha256': args.stage_sha256,
               'role': c.ROLE, 'source_e466_stage_sha256': c.E466_STAGE, 'e451_stage_sha256': c.E451_STAGE,
               'e450_handoff_sha256': c.E450_HANDOFF, 'selection_sha256': c.E451_SELECTION,
               'checkpoint_roster_sha256': c.pin(io.encode(selected['checkpoints'])), 'rows': plan.questions,
               'candidates': plan.candidates, 'score_data_sha256': c.pin(blob), 'blind_artifacts': corpus.pins,
               'arms': parent.fit0.arms(rank.SCHEDULE), 'native_gold_opened': False, 'pair_metadata_opened': False,
               'device_type': args.device, 'rank_application_s': elapsed}
    io.fresh_owner(args.output)
    io.write_new(args.output / 'ranking.private.npz', blob)
    return io.write_new(args.output / 'rank.safe.json', io.encode(receipt))


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ('e450-handoff', 'selection', 'tokens', 'features', 'lexical', 'output'):
        p.add_argument('--' + arg, type=Path, required=True)
    for arg in ('stage-sha256', 'lexical-sha256'):
        p.add_argument('--' + arg, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    try:
        print(produce(p.parse_args()))
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, OverflowError):
        raise SystemExit('E470 blind rank selection, inputs or full local rank verification stopped.') from None


if __name__ == '__main__':
    main()
