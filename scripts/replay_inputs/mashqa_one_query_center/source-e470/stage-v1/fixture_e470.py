"""Generated one-query lexical and stock rank replay with deliberately reordered ragged rows."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import common_e470 as c
import lexical_e470 as lexical
import rank_e470 as rank

STAGE = 'e' * 64
ROWS = (
    ('Which green apples?', ('green apple', 'only pear', 'plum', 'green apples', 'other', 'green apple')),
    ('Which lemons?', ('large lemon', 'lime trees', 'lemon peel', 'pears', 'green rind', 'other', 'extra orange')),
    ('Which pears?', ('green apple', 'only pear', 'plum', 'green apples', 'other', 'green apple')),
    ('Which plums?', ('soft plum', 'red plum', 'red plums', 'yellow pears', 'ripe apples', 'pear', 'green', 'only apple')),
    ('Which apples?', ('only pear', 'large apple', 'only apple', 'pear', 'green apple', 'other')),
)


def fail(action, reason):
    try:
        action()
    except ValueError as err:
        assert reason in str(err), str(err)
        return
    raise AssertionError('generated corrupt input was accepted')


def write(io, path, payload):
    return io.write_new(path, io.encode(payload) if type(payload) is dict else payload)


def synthetic_inventory(folder, order, io, custody):
    folder.mkdir(mode=0o700)
    for name in ('tokens', 'features'):
        (folder / name).mkdir(mode=0o700)
    docs = [{'document': f'{i:064x}', 'questions': [ROWS[j][0]], 'sentences': list(ROWS[j][1])}
            for i, j in enumerate(order)]
    text = {'study': c.E466_STUDY, 'role': c.ROLE, 'documents': docs}
    blind = write(io, folder/'reader.private.json', text)
    sizes = [len(ROWS[j][1]) for j in order]
    n, total = len(order), sum(sizes)
    scope = {'study': c.E466_STUDY, 'role': c.ROLE, 'literal_source_role': '_train', 'protocol_sha256': c.E466_PROTOCOL,
             'stage_sha256': c.E466_STAGE, 'source_capacity_sha256': c.SOURCE_CAPACITY, 'e461_projection_sha256': c.E461_PROJECTION,
             'explicit_twin_group_in_blind_wire': False, 'owner_keys_transfer_authorized': False,
             'shape': {'blind_sha256': blind, 'documents': n, 'questions': n, 'candidate_instances': total,
                       'candidate_width_min': min(sizes), 'candidate_width_max': max(sizes)}}
    src = write(io, folder/'source.safe.json', scope)
    q_by_text = {row[0]: i for i, row in enumerate(ROWS)}
    k_by_text = {txt: i for i, txt in enumerate(sorted({txt for _, sentences in ROWS for txt in sentences}))}
    local_keys = {}
    references = np.array([local_keys.setdefault(txt, len(local_keys)) for j in order for txt in ROWS[j][1]], np.int32)
    u = len(local_keys)
    offsets = np.r_[np.int64(0), np.cumsum(sizes, dtype=np.int64)]

    def role_tokens(ids, prefix):
        return np.array([(101, *prefix, i, 102) for i in ids], dtype=np.int32).ravel()

    numeric = c.numeric_npz(query_sequence_indptr=np.arange(n + 1, dtype=np.int64) * 5,
                            query_tokens=role_tokens((3300 + j for j in order), (23032, 1024)),
                            query_reference=np.arange(n, dtype=np.int32),
                            candidate_sequence_indptr=np.arange(u + 1, dtype=np.int64) * 5,
                            candidate_tokens=role_tokens((5000 + k_by_text[k] for k in local_keys), (6019, 1024)),
                            candidate_reference=references, candidate_kind=np.zeros(total, dtype=np.uint8),
                            candidate_indptr=offsets)
    tok_data = write(io, folder/'tokens/tokens.private.npz', numeric)
    tok = {'study': c.E466_STUDY, 'role': c.ROLE, 'protocol_sha256': c.E466_PROTOCOL, 'stage_sha256': c.E466_STAGE,
           'source_safe_sha256': src, 'source_capacity_sha256': c.SOURCE_CAPACITY, 'e461_projection_sha256': c.E461_PROJECTION,
           'blind_input_sha256': blind, 'questions': n, 'candidate_instances': total, 'table_rows': 0,
           'encoder_revision': custody.E5_REVISION, 'tokenizer_sha256': custody.E5_TOKENIZER,
           'long_input_policy_sha256': custody.E5_POLICY, 'source_archive_opened_by_token_process': False,
           'owner_keys_opened_by_token_process': False, 'no_truncation': True, 'gold_or_model_scores_opened': False,
           'tokens_sha256': tok_data, 'unique_query_tokens': n, 'unique_passage_tokens': u,
           'query_unique_token_total': 5*n, 'passage_unique_token_total': 5*u,
           'long_query_sequences': 0, 'long_passage_sequences': 0}
    tok_pin = write(io, folder/'tokens/token-receipt.safe.json', tok)
    features = np.eye(384, dtype=np.float32)
    q = np.array([features[q_by_text[ROWS[j][0]]] for j in order])
    k = np.array([features[k_by_text[x]] for x in local_keys])
    fpin = write(io, folder/'features/features.private.npz', c.numeric_npz(query=q, passage=k))
    enc = {'study': 'kam-finqa-frozen-e5-encoded-e419-v2', 'role': c.ROLE, 'dtype': 'FP32', 'dimension': 384,
           'encoder_revision': custody.E5_REVISION, 'source_receipt_sha256': tok_pin, 'input_token_sha256': tok_data,
           'native_ranked_or_any_labels_opened': False, 'features_sha256': fpin,
           'canary': {'same_shape_repeat_exact': True, 'duplicate_exact': True},
           'query': {'logical_sequences': n}, 'passage': {'logical_sequences': u}}
    enc_pin = write(io, folder/'features/encoding.safe.json', enc)
    plan = c.Target(src, blind, tok_pin, enc_pin, n, total, min(sizes), max(sizes))
    with patch.object(c, 'verify_stage', side_effect=lambda sha: c.need(sha == STAGE, 'fixture-stage')):
        lx_pin = lexical.produce(SimpleNamespace(stage_sha256=STAGE, materialization=folder/'source.safe.json',
                                  blind=folder/'reader.private.json', tokens=folder/'tokens', output=folder/'lexical'), plan)
    opts = SimpleNamespace(tokens=folder/'tokens', features=folder/'features', lexical=folder/'lexical',
                           lexical_sha256=lx_pin, stage_sha256=STAGE)
    return text, scope, tok, opts, plan


def synthetic_selection(folder, io, parent, original, schedule):
    source_pin = '2' * 64
    names = ('fit', 'tuning')
    source = {'roles': {role: {'questions': 9, 'blind_sha256': '3' * 64} for role in names},
              'support_pins': {role: {'support_receipt_sha256': '4' * 64} for role in names}}
    artifacts = {role: {'source_safe_sha256': source_pin, 'blind_input_sha256': '3' * 64,
                        'owner_label_receipt_sha256': '4' * 64} for role in names}
    fits = [SimpleNamespace(groups=(role,), pins=artifacts[role]) for role in names]
    model, f = parent.model0, parent.fit0
    weights, exposures, audits, canonical = {}, [], [], {}
    for arm in f.FITTED:
        for seed in schedule.seeds:
            state = model.model_arrays(arm, seed, schedule)
            if arm == 'query_blind':
                state['passage_weight'][1:10] = np.arange(1, 10, dtype=np.float32) / np.float32(32)
            else:
                state['v'][:9, 0] = np.arange(1, 10, dtype=np.float32) / np.float32(64)
            weights[arm, seed] = state
            for rate in schedule.rates:
                for age in schedule.ages:
                    canonical[arm, seed, rate, age] = {'map': .25 + age / 128, 'complete5': .50, 'positive_nll': 1.}
    for seed in schedule.seeds:
        tape = model.update_tape(source['roles']['fit']['questions'], schedule, seed)
        exposures.append({'seed': seed, 'updates': schedule.ages[-1], 'queries_exposed': sum(map(len, tape)),
                          'ordered_tape_sha256': io.digest(io.encode([part.tolist() for part in tape]))})
        audits.append({'seed': seed, 'forced_bin_positive_positions': 0, 'exact_overlap_positions': 1,
                       'positive_positions': 3, 'unchanged_query_support_sets': 1, 'assignment_sha256': '5' * 64})
    choices = {arm: f.choose(canonical, arm, schedule) for arm in ('true', 'query_blind')}
    choices['permuted'] = choices['true']
    notes = {'schedule': {'seeds': schedule.seeds, 'rates': schedule.rates, 'ages': schedule.ages,
                          'rank': schedule.rank, 'batch': schedule.batch, 'feature_width': schedule.dimension},
             'choices': {arm: {'rate': rate, 'age': age} for arm, (rate, age) in choices.items()},
             'tuning_grid': [{'arm': arm, 'seed': seed, 'rate': rate, 'age': age, **scores}
                             for (arm, seed, rate, age), scores in canonical.items()],
             'hybrid_grid': [{'dense_weight': w, 'map': .45, 'complete5': .60, 'positive_nll': 1.} for w in f.WEIGHTS],
             'hybrid_dense_weight': .50, 'null_position_bin_counts': audits, 'matched_training_exposure': exposures,
             'matched_initialization_verified': True}
    args = SimpleNamespace(output=folder, stage_sha256=c.E451_STAGE, e450_stage_sha256=c.E450_STAGE,
                           handoff_sha256=source_pin, device='cpu')
    selection_pin = original.write_selection(args, *fits, notes, weights, 1., schedule)
    actual, pulled = original.selected(args, source, folder, selection_pin, with_weights=True, schedule=schedule)
    assert len(pulled) == len(actual['checkpoints']) == 15
    for key in weights:
        assert all(np.array_equal(value, weights[key][name]) for name, value in pulled[key].items())
    fail(lambda: original.selected(args, source, folder, 'f' * 64, with_weights=True, schedule=schedule), 'artifact-hash')
    return actual, pulled


def verify():
    c.manifest(c.PARENT, 'E451_STAGE.sha256', c.E451_STAGE)
    io, custody, feature, lex = c.lexical_modules()
    parent = c.load_module(c.PARENT, 'custody_e451')
    original = c.load_module(c.PARENT, 'rank_e451')
    original.verify_source(c.E451_STAGE)
    schedule = replace(original.SCHEDULE, rates=(.01, .02), ages=(2, 4), batch=8)
    with TemporaryDirectory() as temporary:
        base = Path(temporary).resolve()
        forward, shuffled = (0, 1, 2, 3, 4), (3, 0, 4, 1, 2)
        first = synthetic_inventory(base/'initial', forward, io, custody)
        second = synthetic_inventory(base/'reordered', shuffled, io, custody)
        sel, weights = synthetic_selection(base/'selection', io, parent, original, schedule)
        score_arrays = []
        for text, raw_shape, _, opts, plan in (first, second):
            corpus, lx = rank.panel_from_inputs(opts, io, custody, feature, plan)
            assert corpus.groups is None and corpus.supports is None and corpus.offsets.dtype == np.int64
            shape = c.safe_source(raw_shape, plan)
            source_lx, expected_ptr = lex.arrays_from({**text, 'study': lex.E437}, c.ROLE, shape)
            assert np.array_equal(lx, source_lx) and np.array_equal(corpus.offsets, expected_ptr)
            scores, ranks = rank.score_unlabelled(corpus, lx, sel, weights, parent.fit0, schedule, 'cpu')
            original_scores, original_ranks = parent.fit0.score(corpus, lx, sel, weights, 'cpu', schedule)
            assert np.array_equal(scores.view(np.uint64), original_scores.view(np.uint64))
            assert np.array_equal(ranks, original_ranks) and scores.shape[0] == 18
            packed = c.numeric_npz(scores=scores, ranked_ordinals=ranks, candidate_indptr=corpus.offsets)
            with np.load(BytesIO(packed), allow_pickle=False) as npz:
                assert set(npz.files) == {'scores', 'ranked_ordinals', 'candidate_indptr'}
                assert npz['scores'].dtype == np.float64 and npz['ranked_ordinals'].dtype == np.int32
            score_arrays.append((scores, ranks, corpus.offsets))
        for j, original_index in enumerate(shuffled):
            before, after = score_arrays
            lo, hi = before[2][original_index:original_index+2]
            left, right = after[2][j:j+2]
            assert np.array_equal(before[0][:, lo:hi].view(np.uint64), after[0][:, left:right].view(np.uint64))
            assert np.array_equal(before[1][:, lo:hi], after[1][:, left:right])
        text, raw, tok, opts, plan = first
        shape = c.safe_source(raw, plan)
        good_offsets = score_arrays[0][2]
        bad_offsets = good_offsets.copy()
        bad_offsets[1] += 1
        fail(lambda: lexical.compute(text, bad_offsets, shape, lex, io), 'occurrence-parity')
        tainted = {**text, 'documents': [{**text['documents'][0], 'component': 'secret'}] + text['documents'][1:]}
        fail(lambda: lexical.compute(tainted, good_offsets, shape, lex, io), 'single-query-row')
        multiple = {**text, 'documents': [{**text['documents'][0], 'questions': ['a', 'b']}] + text['documents'][1:]}
        fail(lambda: lexical.compute(multiple, good_offsets, shape, lex, io), 'single-query-row')
        swapped = {**text, 'documents': text['documents'][::-1]}
        fail(lambda: lexical.compute(swapped, good_offsets, shape, lex, io), 'exact-blind-row-order')
        fail(lambda: c.safe_tokens({**tok, 'role': 'official-test'}, custody, io, plan), 'blind-token-receipt')
        fail(lambda: rank.read_lexical(opts.lexical, opts.lexical_sha256, STAGE, io, custody, plan, tok, bad_offsets),
             'BM25-token-offsets')
        fail(lambda: rank.panel_from_inputs(opts, io, custody, feature, replace(plan, encoding='f' * 64)), 'artifact-hash')
    return {'study': 'kam-mashqa-e470-generated-reordered-stock-v1', 'generated_rows': len(ROWS), 'stock_arms': 18,
            'stock_checkpoints_replayed': 15, 'inherited_bm25_fp64_bits_exact': True,
            'inherited_stock_score_bits_and_full_ranks_exact': True, 'row_reorder_realigns_exact_on_fixture': True,
            'bad_owner_field_role_pins_and_coordinates_rejected': True, 'native_inputs_and_weights_opened': False}


if __name__ == '__main__':
    io, _, _, _ = c.lexical_modules()
    print(io.encode(verify()).decode('ascii'), end='')
