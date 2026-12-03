"""Invented source replay, actual pinned tokenizer, and isolated output checks."""

import argparse
import ast
from collections import Counter
from math import fsum, log1p
from pathlib import Path
import re
import tempfile

import numpy as np

import blind_tokens_e572 as blind
import materialize_e572 as owner


E419_SHA = '3d93016444e279aeb4e2a6f7d347abf4f7c2606c83a6b131292b51561a70fa3e'
LEXICAL_SHA = '5ce5933ee15d2775c984d291bfcf25cbc4b2fb3bc9074cd74c60b727c62c8a87'
HEAD = 'https://www.gov.uk/'


def family_doc(name, path):
    label = 'synthetic' + name
    one = ['<h1>' + label + '</h1>', '<p>' + label + ' café &amp; original</p>',
           '<li>' + label + ' condition beta</li>', '<h2>' + label + ' section heading</h2>',
           '<tr>' + label + ' visible finding</tr>', '<p>' + label + ' alternate region</p>',
           '<p>' + label + ' duplicate background</p>', '<p>' + label + ' duplicate background</p>', '<p> </p>']
    return {'url': HEAD + path, 'contents': one}


def questions(doc, phase, n, both):
    groups = ((1, 4), (2, 5)) if both else ((1,), (2,))
    return [{'id': f'generated-{phase}-{n}-{i}', 'url': doc['url'],
             'question': f'What report mentions synthetic {phase}work{n} hypothesis{i}?',
             'scenario': ' '.join(f'{phase}{n}sc{i}term{j}' for j in range(10)),
             'answers': [['synthetic-answer-leak-marker', []]],
             'evidences': [doc['contents'][p] for p in group]} for i, group in enumerate(groups)]


def endpoints(parent, source):
    a, b, c, rejected, dev = (family_doc(*row) for row in (
        ('a','guide/position-a'), ('b','guide/position-b'), ('c','different-policy'),
        ('rejected','scoped-reject'), ('dev','reserved-dev')))
    train = [q for i, bank in enumerate((a,b,c,rejected)) for q in questions(bank, 'train', i, i != 1)]
    old = questions(dev, 'dev', 0, True)
    train[-2]['scenario'] = old[0]['scenario'] + ' arranged another qualifier after that exact old statement'
    unselected = {'url': HEAD + 'opaque-outside-test-carrier', 'contents': ['untouched inventoried role']}
    raw = dict(zip(owner.PIN_ORDER, map(blind.wire, (train, old, [a,b,c,rejected,dev,unselected])), strict=True))
    scope = (8, 4, 2, 1, 6)
    fixture = parent.qualify(source, *(raw[k] for k in owner.PIN_ORDER), scope=scope)
    assert fixture['strict_component_count'] == fixture['strong_component_count'] == 2
    assert fixture['all_development_linked_excluded_train_documents'] == 1
    picks = owner.replay_exact_winners(parent, source, raw, fixture, scope=scope)
    assert {q.endpoints[0].url for q in picks} == {a['url'], c['url']}
    bad = dict(fixture, strict_component_count=3)
    try:
        owner.replay_exact_winners(parent, source, raw, bad, scope=scope)
    except ValueError as failure:
        assert str(failure) == 'verbatim_e570_exact_full_aggregate_replay'
    else:
        raise AssertionError('changed parent counts were accepted')
    pins = tuple(blind.digest(raw[k]) for k in owner.PIN_ORDER)
    seed = bytes(range(32))
    data, pairs, shape = owner.products(parent, source, picks, raw[owner.PIN_ORDER[0]], seed, 'generated-one-off-v1', pins)
    another, other_pairs, other_shape = owner.products(parent, source, picks, raw[owner.PIN_ORDER[0]], seed, 'generated-one-off-v2', pins)
    assert another != data and other_pairs != pairs and other_shape == shape
    req = data['requests']
    assert set(row['request'] for row in req).isdisjoint(x['request'] for x in another['requests'])
    text = blind.wire(data)
    assert b'synthetic-answer-leak-marker' not in text and b'gov.uk' not in text and b'generated-train-' not in text
    assert b'&amp;' not in text and b' & original' in text and b'<h1>' not in text
    original_queries = {row['scenario']+'\n\n'+row['question'] for row in train}
    assert all(row['query'] in original_queries and row['query'].count('\n') == 2 for row in req)
    assert [row['request'] for row in req] == sorted(row['request'] for row in req)
    assert all(len(row['bank']) == 9 and row['bank'][6] == row['bank'][7] and row['bank'][-1] == ' ' for row in req)
    assert set(pair['candidate_bank_width'] for pair in pairs) == {9}
    assert all(r['candidate_bank_width'] == len(req[m['ordinal']]['bank']) and req[m['ordinal']]['request'] == m['request']
               for r in pairs for m in r['members'])
    assert any(abs(row['members'][0]['ordinal'] - row['members'][1]['ordinal']) > 1 for row in pairs)
    return data, pairs, shape


def full_pair_count(parent, source):
    docs = [family_doc(str(i),f'generated-full-{i}') for i in range(401)]
    for doc in docs[374:]:
        doc['contents'] = [doc['contents'][i] for i in (1,2,4,5)]
    train = [q for i, doc in enumerate(docs) for q in questions(doc, 'full-train', i, i < 374)]
    excluded = family_doc('excluded', 'generated-old-development')
    dev = questions(excluded, 'full-dev', 0, True)
    raw = dict(zip(owner.PIN_ORDER, map(blind.wire, (train, dev, [*docs, excluded])), strict=True))
    scope = (802,401,2,1,402)
    reference = parent.qualify(source, *(raw[k] for k in owner.PIN_ORDER), scope=scope)
    assert reference['strict_component_count'] == 401 and reference['strong_component_count'] == 374
    picks = owner.replay_exact_winners(parent,source,raw,reference,scope=scope)
    pins = tuple(blind.digest(raw[k]) for k in owner.PIN_ORDER)
    _, _, census = owner.products(parent,source,picks,raw[owner.PIN_ORDER[0]],bytes(range(32)),'full-generated-fixture',pins)
    assert [census['strict_pairs'],census['strong_pairs'],census['requests'],census['candidate_occurrences']] == [401,374,802,6948]
    assert census['full_bank_width_pairs'] == {4:27,9:374}
    assert [census['full_bank_width_below_five_pairs'],census['full_bank_width_below_five_endpoints']] == [27,54]
    assert sum(2 * count * min(5, width) for width, count in census['full_bank_width_pairs'].items()) == 3956
    return {'synthetic_pairs_strong_and_requests':[401,374,802], 'exact_full_generated_candidate_occurrences':6948,
            'generated_full_bank_below_5_pairs_and_endpoints': [27,54], 'generated_exact_min5_retrieval_slots':3956}


def vetted_functions(file, pin, names, namespace):
    raw = file.read_bytes()
    assert blind.digest(raw) == pin
    tree = ast.parse(raw.decode('utf-8'))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in selected} == set(names)
    exec(compile(ast.Module(body=selected,type_ignores=[]), '<pinned-numeric-reference>', 'exec'), namespace)
    return namespace


def unpack_numeric_bm25(arrays, ordinal):
    ql, qr = arrays['query_word_indptr'][ordinal:ordinal+2]
    words = arrays['query_words']
    ordered = sorted(set(words[ql:qr]))
    lo, hi = arrays['candidate_indptr'][ordinal:ordinal+2]
    kt = arrays['candidate_words']
    ptr = arrays['candidate_word_sequence_indptr']
    bags = [Counter(kt[ptr[j]:ptr[j+1]]) for j in arrays['candidate_word_reference'][lo:hi]]
    n = len(bags)
    counts = [sum(b.values()) for b in bags]
    expected_len = max(1., fsum(counts) / n)
    freq = {t: sum(b[t] > 0 for b in bags) for t in ordered}
    weight = {t: log1p((n - freq[t] + .5)/(freq[t] + .5)) for t in ordered}
    denominators = [.3 + .9 * width / expected_len for width in counts]
    return [fsum(weight[t] * 2.2 * bag[t] / (bag[t] + denominator) for t in ordered)
            for bag, denominator in zip(bags, denominators, strict=True)]


def verify_files(data, expected_pairs, shape, tokenizer, encoding_source, lexical_source):
    tok = blind.tokenizer(tokenizer)
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp).resolve() / 'generated-e572'
        stamp = owner.publish(output, tokenizer, data, expected_pairs, shape, 'generated-one-off-v1', 'a'*64, 'b'*64)
        root = output / 'blind-reader'
        hand = blind.decode((output/'handoff.safe.json').read_bytes())
        assert stamp == blind.digest((output/'handoff.safe.json').read_bytes())
        assert hand['raw_request_text_written_to_disk_by_stage'] is False and hand['hpg_or_external_transfer_authorized'] is False
        assert all((file.stat().st_mode & 0o777) == 0o600 for d in (root,output/'owner-grading') for file in d.iterdir())
        assert set(item.name for item in root.iterdir()) == blind.BLIND_FILES
        assert (output/'owner-grading'/'gold.private.json').is_file()
        gold = blind.decode((output/'owner-grading'/'gold.private.json').read_bytes())
        assert gold['pairs'] == expected_pairs and gold['token_receipt_sha256'] == hand['blind_receipt_sha256']
        assert 'support_ordinals' not in (root/'token-receipt.safe.json').read_text()
        fixture_role = vetted_functions(encoding_source, E419_SHA, ('require','digest','read_sequences','read_role'),
                                       {'np':np, 'json':__import__('json'), 'LOCK':{'revision':blind.ENCODER_REVISION,
                                        'files':{'tokenizer.json':blind.TOKENIZER_SHA}}, 'LONG_POLICY':blind.LONG_POLICY})
        pref = {mode: tuple(tok.encode(mode + ': ',add_special_tokens=False).ids) for mode in ('query','passage')}
        _, _, rec = fixture_role['read_role'](root/'token-receipt.safe.json', hand['blind_receipt_sha256'],root/'tokens.private.npz',pref)
        assert rec['candidate_instances'] == 36 and rec['questions'] == 4
        with np.load(root/'request-index.private.npz',allow_pickle=False) as f:
            request = f['request_ids']
            assert f.files == ['request_ids'] and request.shape == (4,32) and request.dtype == np.uint8
        assert [bytes(row).hex() for row in request] == [r['request'] for r in data['requests']]
        with np.load(root/'tokens.private.npz',allow_pickle=False) as f:
            rptr, kref = f['candidate_indptr'], f['candidate_reference']
            assert all(kref[rptr[i]+6] == kref[rptr[i]+7] for i in range(len(request)))
            for pair in gold['pairs']:
                first, second = [m['ordinal'] for m in pair['members']]
                assert np.array_equal(kref[rptr[first]:rptr[first+1]], kref[rptr[second]:rptr[second+1]])
        reference = vetted_functions(lexical_source, LEXICAL_SHA, ('lexical_scores',),
                                     {'WORD':re.compile(r'[\w]+', re.UNICODE), 'Counter':Counter, 'log1p':log1p, 'fsum':fsum})
        with np.load(root/'lexical-terms.private.npz',allow_pickle=False) as f:
            assert np.array_equal(f['candidate_indptr'], rptr)
            for i, row in enumerate(data['requests']):
                a = unpack_numeric_bm25(f, i)
                b = reference['lexical_scores'](row['query'], row['bank'])
                assert np.array_equal(a,b)
            assert all(f[x].dtype.kind in 'iu' for x in f.files)
        # A failed blind tokenization leaves no owner grade or complete marker.
        partial = output.parent / 'generated-blind-negative'
        bad = ({**data, 'requests':[dict(data['requests'][0], hidden_support=[1]), *data['requests'][1:]]})
        try:
            owner.publish(partial, tokenizer, bad, expected_pairs, shape, 'generated-one-off-v1', 'a'*64, 'b'*64)
        except ValueError as err:
            assert str(err) == 'blind_tokenizer_subprocess_failed'
        else:
            raise AssertionError('forbidden gold field in the subprocess input was accepted')
        assert not (partial/'owner-grading').exists() and not (partial/'handoff.safe.json').exists()
        assert not any((partial/'blind-reader').iterdir())
    return {'native_e419_numeric_reader_reference_accepted': True, 'lexical_generated_scores_bit_identical_to_original_e451': True,
            'request_handle_segment_dimensions': [4,32], 'generated_exact_occurrence_count': 36,
            'duplicate_and_blank_candidate_slots_retained': True,
            'separate_owner_permissions_and_no_release_if_blind_pipe_has_gold': True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for f in ('e570-source','e566-source','tokenizer','encoding-source','lexical-source'):
        p.add_argument('--'+f,type=Path,required=True)
    a = p.parse_args()
    parent = owner.historical_source(a.e570_source)
    source = parent.inherited_e566(a.e566_source)
    data, pairs, census = endpoints(parent,source)
    result = verify_files(data,pairs,census,a.tokenizer,a.encoding_source,a.lexical_source)
    safe = {'study':owner.STUDY, 'generated_only': True, 'passed': True,
            'all_parent_selection_fields_replayed_with_passive_capture': True,
            'strong_winner_and_development_exclusion_independently_checked': True,
            'fresh_opaque_releases_preserve_fixed_source_pair_counts': True, 'output_fixture': result,
            'full_pair_denominator_fixture':full_pair_count(parent,source)}
    print(blind.wire(safe).decode('ascii'),end='')


if __name__ == '__main__':
    main()
