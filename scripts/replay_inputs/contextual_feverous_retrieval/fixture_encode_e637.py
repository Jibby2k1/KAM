"""Generated-only wire, canonical B32, bit, egress and failure fixtures."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import encode_e637 as e


PREFIXES = {'query': (861, 247), 'passage': (862, 247)}
SOURCE = 'a'*64


def generated():
    rows = []
    q_sizes, p_sizes = (4, 25, 97, 129), [24]*34 + [25, 33, 49, 65, 97, 129, 193, 257, 385, 512]
    for role, lens in (('query', q_sizes), ('passage', p_sizes)):
        for length in lens:
            index = len(rows)
            inside = [1000+index]*(length-4)
            rows.append([101, *PREFIXES[role], *inside, 102])
    query_count = len(q_sizes)
    query = np.asarray([i%query_count for i in range(e.REQUESTS)], dtype='<i4')
    width = 9
    passages = len(rows)-query_count
    base = np.empty(e.REQUESTS*width, dtype='<i4')
    true = np.empty_like(base)
    sham = np.empty_like(base)
    perm = np.empty_like(base)
    for req in range(e.REQUESTS):
        lo, hi = width*req, width*(req+1)
        base[lo:hi] = [(req+i)%passages+query_count for i in range(width)]
        true[lo:hi] = [(req+(i%6))%passages+query_count for i in range(width)]
        perm[lo:hi] = np.arange(width) if req%7 == 0 else np.roll(np.arange(width), 2)
        sham[lo:hi] = true[lo+perm[lo:hi]]
    ids = sorted(sha256(f'e637-generated-request-{i}'.encode()).hexdigest() for i in range(e.REQUESTS))
    rowlens = np.array([len(row) for row in rows], dtype='<i8')
    arr = {'tokens': np.array([s for row in rows for s in row], dtype='<i4'),
           'token_indptr': np.concatenate(([0], rowlens.cumsum())).astype('<i8'), 'query_ref': query,
           'bare_ref': base, 'true_ref': true, 'sham_ref': sham, 'sham_from': perm,
           'candidate_indptr': np.arange(0, len(true)+1, width, dtype='<i8'),
           'request_ids': np.asarray(ids, dtype='S64')}
    buckets = np.array([min(b for b in e.BUCKETS if length <= b) for length in rowlens])
    clock = sum(((int((buckets == b).sum())+31)//32)*32*b for b in e.BUCKETS)
    moved = true != sham
    meta = {'study': e.WIRE_STUDY, 'role': e.ROLE, 'status': 'sealed-blind-token-wire',
            'e636_protocol_sha256': e.PROTOCOL, 'e635_partition_sha256': e.PARTITION, 'e419_lock_sha256': e.E419_LOCK,
            'source_text_receipt_sha256': SOURCE, 'requests': len(query), 'candidate_occurrences': len(true),
            'unique_sequences': len(rows), 'original_nonpadding_tokens': int(rowlens[query].sum()+rowlens[base].sum()+rowlens[true].sum()),
            'scheduled_padded_slots': clock, 'sham_token_moved_requests': int(moved.reshape(-1, width).any(axis=1).sum()),
            'sham_token_moved_slots': int(moved.sum()), 'contains_truth': False}
    return arr, meta


def seal(arr, receipt):
    stream = BytesIO()
    np.savez(stream, **arr)
    raw = stream.getvalue()
    document = receipt | {'compact_sha256': sha256(raw).hexdigest(), 'compact_bytes': len(raw)}
    return raw, document


class Fake:
    def __init__(self, *, damage=False):
        self.calls = 0
        self.damage = damage

    def forward(self, rows, width):
        assert len(rows) == 32 and width in e.BUCKETS and max(map(len, rows)) <= width
        self.calls += 1
        x = np.arange(e.DIMENSION, dtype=np.int64)
        means = []
        for slot, row in enumerate(rows):
            serial = int(row.astype(np.int64) @ np.arange(1, len(row)+1, dtype=np.int64))
            spin = slot if self.damage else 0
            means.append(((serial+spin+x*(serial%123+1)) % 251 - 125).astype('<f4'))
        return np.asarray(means, dtype='<f4')


def rejected(fn, code):
    try:
        fn()
    except e.Stop as exc:
        assert str(exc) == code, (str(exc), code)
    else:
        raise AssertionError(code)


def bad_cases(raw, arr, meta, layout):
    rejected(lambda: e.token_receipt(e.wire(meta | {'contains_truth': 0}), SOURCE), 'keyless-token-scope-and-commitments')
    rejected(lambda: e.token_receipt(e.wire(meta | {'scheduled_padded_slots': e.MAX_PADDED+1}), SOURCE), 'token-receipt-bounded-census')
    rejected(lambda: e.token_receipt(e.wire(meta | {'owner_label': []}), SOURCE), 'token-receipt-exact-fields')
    bad, _ = seal(arr | {'owner_label': np.zeros(1)}, meta)
    rejected(lambda: e.read_arrays(bad, meta), 'exact-bounded-token-zip')
    bad, _ = seal(arr | {'true_ref': arr['true_ref'].astype('<i8')}, meta)
    rejected(lambda: e.read_arrays(bad, meta), 'token-array-header')
    wrong = arr['sham_from'].copy()
    wrong[0] = wrong[1]
    rejected(lambda: e.geometry(arr | {'sham_from': wrong}, meta, PREFIXES),
             'whole-bank-ordinal-permutation-and-exact-token-equality')
    changed = arr['sham_ref'].copy()
    changed[0] = changed[0]+1
    rejected(lambda: e.geometry(arr | {'sham_ref': changed}, meta, PREFIXES),
             'whole-bank-ordinal-permutation-and-exact-token-equality')
    invalid_ptr = arr['token_indptr'].copy()
    invalid_ptr[1] = 513
    rejected(lambda: e.geometry(arr | {'token_indptr': invalid_ptr}, meta, PREFIXES),
             'no-truncation-and-complete-nonempty-banks')
    rejected(lambda: e.geometry(arr, meta | {'scheduled_padded_slots': meta['scheduled_padded_slots']+32}, PREFIXES),
             'exact-canonical-schedule-and-source-census')
    atom = arr['tokens'].copy()
    start, stop = arr['token_indptr'][4:6]
    atom[start:stop] = atom[stop:stop+(stop-start)]
    rejected(lambda: e.geometry(arr | {'tokens': atom}, meta, PREFIXES), 'exact-global-token-atoms-must-be-deduplicated')
    damaged = e.Executor(Fake(damage=True), lambda: None)
    rejected(lambda: e.generated_admission(damaged, layout, lambda: 0.0, len(arr['true_ref'])),
             'generated-b32-repeat-reorder-duplicate-distinction')
    assert not damaged.counts['native-primary']
    slow = e.Executor(Fake(), lambda: None)
    rejected(lambda: e.generated_admission(slow, layout, lambda: 1799.0, len(arr['true_ref'])),
             'generated-worst-full-b32-projection-wall-gate')
    assert not slow.counts['native-primary']
    with TemporaryDirectory(prefix='e637-input-pin-fixture-') as directory:
        out = Path(directory)/'tokens.private.npz'
        e.write_private(out, raw)
        assert e.pinned_file(out, meta['compact_sha256'], e.MAX_WIRE_BYTES, private=True) == raw
        rejected(lambda: e.pinned_file(out, '2'*64, e.MAX_WIRE_BYTES, private=True), 'exact-artifact-size-and-pin')
    return 13


def main():
    arr, base = generated()
    raw, meta = seal(arr, base)
    assert e.token_receipt(e.wire(meta), SOURCE) == meta
    checked = e.read_arrays(raw, meta)
    assert set(checked) == set(arr) and all(e.bit_equal(v, checked[k]) for k, v in arr.items())
    layout = e.geometry(checked, meta, PREFIXES)
    e.token_digest_replay(checked, layout.counts['ordered_unique_token_rows_sha256'])
    executor = e.Executor(Fake(), lambda: None)
    admission = e.generated_admission(executor, layout, lambda: 2.0, len(arr['true_ref']))
    assert executor.counts['native-primary'] == 0 and all(admission[k] for k in (
        'generated_b32_row_reorder_exact', 'generated_full_shape_repeat_exact', 'generated_duplicate_exact'))
    vectors = e.encode_once(executor, layout)
    scores, checks = e.score_all(vectors, checked, layout, lambda: None)
    assert e.bit_equal(scores[2], scores[1, layout.mapped_sham])
    assert checks['technical_requests'] == 8 and checks['technical_arm_occurrences'] == 216
    assert executor.counts['native-primary'] == 11 and executor.counts['native-technical-repeat'] == 10
    assert executor.slots == layout.counts['scheduled_padded_slots'] + admission['generated_padded_slots'] + admission['planned_native_repeat_padded_slots']
    assert np.array_equal(scores[1, ::9], scores[1, 6::9])
    assert np.any(scores[1] != scores[2])
    duplicates = {}
    for i, (lo, hi) in enumerate(zip(arr['candidate_indptr'][:-1], arr['candidate_indptr'][1:], strict=True)):
        for lane, tag in enumerate(e.ARMS):
            for p in range(lo, hi):
                identity = (int(arr['query_ref'][i]), int(arr[tag+'_ref'][p]))
                bits = scores[lane, p].tobytes()
                assert bits == duplicates.setdefault(identity, bits)
    negative_zeros = np.full((1, e.DIMENSION), -0.0, dtype='<f4')
    ones = np.ones(e.DIMENSION, dtype='<f4')
    assert e.fixed_cosine(ones, negative_zeros).tobytes() == np.float64(e.scalar_cosine(ones, negative_zeros[0])).tobytes()
    with TemporaryDirectory(prefix='e637-generated-owner-safe-') as directory:
        out = Path(directory)
        common = e.headers(SimpleNamespace(stage_sha256='3'*64, source_text_receipt_sha256=SOURCE, receipt_sha256='4'*64), meta)
        safe = e.publish(out, common, {'sha256': '5'*64, 'projected_seconds': 62.0}, checked, scores,
                         layout.counts, checks, {'generated_fixture': True}, lambda: 8.0, lambda: 1, lambda: None)
        score_safe = e.exact_json(e.pinned_file(out/'e5-scores.safe.json', safe, 32768, private=True))
        compact = score_safe['compact']
        blob = e.pinned_file(out/'e5-scores.private.npz', compact['sha256'], e.MAX_SCORE_BYTES, private=True)
        with np.load(BytesIO(blob), allow_pickle=False) as files:
            assert set(files.files) == {'scores', 'candidate_indptr', 'request_ids'}
            assert e.bit_equal(files['scores'], scores) and e.bit_equal(files['request_ids'], arr['request_ids'])
    fixture = {'generated_only': True, 'model_weights_loaded': False, 'requests': meta['requests'],
               'candidate_occurrences': meta['candidate_occurrences'], 'widths': list(layout.widths),
               'executed_padded_slots': executor.slots, 'forward_calls': {k:v for k,v in executor.counts.items() if v},
               'strict_sham_bit_replay': True, 'signed_zero_same_scalar_bits': True,
               'ordered_token_stream_replayed': True, 'duplicate_cross_request_atom_scores_exact': True,
               'compact_score_arrays_and_opaque_ids_paired': True, 'malformed_cases_fail_closed': bad_cases(raw, arr, meta, layout)}
    print(e.wire(fixture).decode('ascii'), end='')


if __name__ == '__main__':
    main()
