"""Independently audit E177 commitments, original tokens, and all scored causal keys."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import unicodedata

from build_wire import PLAN, canonical, fingerprint, load_module, read, save, sealed


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def positions(offsets, a, b):
    out = [i for i, (start, end) in enumerate(offsets) if start < end and start < b and a < end]
    entire = {j for i in out for j in range(*offsets[i])}
    assert set(range(a, b)) <= entire
    return out, entire - set(range(a, b))


def audit(args):
    from pyarrow.parquet import read_table
    from tokenizers import Tokenizer

    cfg = read(PLAN)
    prior = sealed(args.e171_receipt, cfg['e171_source_receipt_sha256'])
    excluded = sealed(args.e171_groups, cfg['e171_private_groups_sha256'])
    assert prior['group_map_sha256'] == cfg['e171_private_groups_sha256']
    original = sealed(args.original_protocol, cfg['original_source_protocol_sha256'])
    lexical = load_module(args.e168_source, original['e168_parser_sha256'], 'e168_lexical_reference')
    receipt_path = args.wire / 'inference/source-receipt.json'
    receipt = read(receipt_path)
    assert receipt_path.read_bytes() == (args.wire / 'scorer/source-receipt.json').read_bytes()
    assert receipt['source_protocol_sha256'] == fingerprint(PLAN)
    assert receipt['builder_sha256'] == fingerprint(PLAN.parent / 'build_wire.py')
    assert receipt['model_outputs_opened'] == receipt['gpu_actions'] == 0
    assert receipt['author_source_pin_sha256'] == fingerprint(args.development) == cfg['author_dev_sha256']
    rows = sealed(args.wire / 'inference/private-held.json', receipt['held_wire_sha256'])
    allowlist = sealed(args.wire / 'inference/private-allowlist.json', receipt['allowlist_sha256'])
    roles = sealed(args.wire / 'scorer/private-groups.json', receipt['group_map_sha256'])
    assert len(rows) == len(allowlist) == len(roles) == cfg['rows']
    assert fingerprint(args.e164_test) == original['e164_original_test_sha256']
    import json
    old = {normalized(json.loads(s)['text']) for s in args.e164_test.read_bytes().splitlines()}
    corpus = read_table(args.development, columns=['text']).column('text').to_pylist()
    old_e171 = {normalized(corpus[r['group']]) for r in excluded.values()}
    novel = {normalized(corpus[r['group']]) for r in roles.values()}
    assert len(old_e171) == cfg['excluded_e171_groups'] and len(novel) == cfg['rows']
    assert not novel.intersection(old) and not novel.intersection(old_e171)
    codec = args.tokenizer / 'tokenizer.json'
    assert fingerprint(codec) == receipt['stack_tokenizer_file_pins']['tokenizer.json']
    tokenizer = Tokenizer.from_file(str(codec))
    width_rows = Counter()
    stats = Counter()
    recent = cfg['last_local_context_tokens']
    for i, row in enumerate(rows):
        assert set(row) == {'id', 'context', 'target', 'keep_a_key_positions', 'keep_b_key_positions'}
        assert row['id'] == i and sha256(canonical(row)).hexdigest() == allowlist[i]
        role = roles[str(i)]
        assert set(role) == {'group', 'target_mode'} and role['target_mode'] in ('keep_a', 'keep_b')
        source = corpus[role['group']]
        head, gap, last = source.rpartition(' ')
        assert head and gap and last
        line = head.rstrip()
        label = source[len(line):]
        body = tokenizer.encode(line)
        encoded = tokenizer.encode(source)
        n, t = len(row['context']), len(row['target'])
        assert body.ids == row['context'] and encoded.ids == row['context'] + row['target']
        goal = lexical.supported_target(label)
        words = {pair: normalized(line[slice(*pair)]) for pair in lexical.word_spans(line)}
        true, = [span for span, value in words.items() if value == goal]
        target_positions, outside = positions(body.offsets, *true)
        assert all(line[i].isspace() for i in outside)
        assert target_positions == row[role['target_mode'] + '_key_positions']
        other = 'keep_b' if role['target_mode'] == 'keep_a' else 'keep_a'
        sham = row[other + '_key_positions']
        assert any(value != goal and positions(body.offsets, *word)[0] == sham and
                   all(line[j].isspace() for j in positions(body.offsets, *word)[1])
                   for word, value in words.items())
        assert len(target_positions) == len(sham) in (1, 2) and not set(target_positions).intersection(sham)
        assert max(target_positions + sham) < n - recent
        assert (n - max(target_positions) - 1) // cfg['distance_bucket_width'] == (
            n - max(sham) - 1) // cfg['distance_bucket_width']
        visible = n + t - 1
        width = next(w for w in cfg['width_ceilings'] if w >= visible)
        pad = width - visible
        width_rows[width] += 1
        scalar_identity = {k + pad: k for k in range(visible)}
        expected_local = frozenset(range(n - recent + pad, width))
        expected = {
            'full': frozenset(scalar_identity), 'local': expected_local,
            'keep_a': expected_local | {p + pad for p in row['keep_a_key_positions']},
            'keep_b': expected_local | {p + pad for p in row['keep_b_key_positions']},
        }
        assert expected['full'] == frozenset(range(pad, width))
        for mode, live in expected.items():
            older = {scalar_identity[k] for k in live if k < pad + n - recent}
            if mode == 'full':
                assert older == set(range(n - recent))
            elif mode == 'local':
                assert not older
            else:
                assert older == set(row[mode + '_key_positions'])
            for m in range(t):
                query = pad + n + m - 1
                attended = {scalar_identity[k] for k in live if k <= query}
                kept_tail = {i for i in attended if i >= n - recent}
                assert kept_tail == set(range(n - recent, n + m))
                assert n + m - 1 in attended and n + m not in attended
                assert len(kept_tail) == recent + m
                stats['exact_scored_query_key_sets'] += 1
            if mode != 'full':
                min_live = min(live)
                stats['physical_early_query_rows_with_no_keys'] += min_live - pad
                assert min_live <= pad + n - 1
            stats['exact_original_supports'] += 1
        stats['independently_reconstructed_source_rows'] += 1
        stats['exact_one_or_two_token_spans'] += 2
        stats['target_tokens'] += t
    assert width_rows == {v['ceiling']: v['rows'] for v in receipt['width_buckets']}
    assert stats['target_tokens'] == receipt['target_tokens']
    assert stats['exact_scored_query_key_sets'] == len(cfg['modes']) * receipt['target_tokens']
    return {'study': cfg['study'], **stats, 'old_model_scored_panels_overlapping_exact_text': 0,
            'verified_blind_receipt_sha256': fingerprint(receipt_path), 'private_rows_exported': 0,
            'model_outputs_opened': 0, 'gpu_actions': 0}


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for name in ('wire', 'e171-receipt', 'e171-groups', 'original-protocol', 'e168-source',
                 'development', 'e164-test', 'tokenizer', 'output'):
        p.add_argument(f'--{name}', type=Path, required=True)
    args = p.parse_args()
    save(args.output, audit(args))
