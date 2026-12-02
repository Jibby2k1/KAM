"""Strict blind wire, model binding and batch contract for PIQA."""
from collections import defaultdict
from itertools import product
from math import isfinite
from pathlib import Path

from source_e346 import (PROTOCOL, STUDY, decode, digest, encode, require)

SOURCE_RECEIPT = '5de8a42e2721885abc26433c610c6e4bea233b054e0b559c42d0605849008af9'
ROWS, BATCH = 1838, 8
WIDTHS = (64, 128, 256, 512, 1024, 2048, 4096)
CONTINUATION = ('full', 'hide-goal')
MODES = (*CONTINUATION, 'letter-native', 'letter-mirror')
MEMORY_MAX = 80 * 1024 ** 3
PROJECTION_MAX, APP_MAX = 900, 1120


def coordinates(count=ROWS):
    return [(i, mode, s) for i in range(count) for mode in MODES
            for s in (range(2) if mode in CONTINUATION else (-1,))]


def bucket(n):
    require(type(n) is int and 0 < n < WIDTHS[-1], 'score_input_context_out_of_range')
    return next(w for w in WIDTHS if n <= w)


def prepared_widths(rows):
    groups = defaultdict(list)
    for item in rows:
        groups[(item['mode'], bucket(len(item['tokens'])))].append(item)
    for subset in groups.values():
        subset.sort(key=lambda v: (len(v['tokens']), v['ordinal'], v['solution']))
    return groups


def census(rows):
    groups = prepared_widths(rows)
    baseline = []
    for mode, width in product(MODES, WIDTHS):
        rows = groups[(mode, width)]
        n = len(rows)
        batches = (n + BATCH - 1) // BATCH
        max_suffix = max((len(row['tokens']) - row['prefix'] for row in rows), default=0) if mode in CONTINUATION else 0
        baseline.append({'mode': mode, 'width': width, 'rows': n, 'batches': batches,
                         'fillers': batches * BATCH - n, 'maximum_solution_span': max_suffix})
    return baseline


def batches(rows):
    groups = prepared_widths(rows)
    for mode, width in product(MODES, WIDTHS):
        lane = groups[(mode, width)]
        for i in range(0, len(lane), BATCH):
            real = lane[i:i + BATCH]
            yield mode, width, real, real + [real[0]] * (BATCH - len(real))


def number(val):
    try:
        return type(val) in (int, float) and isfinite(val)
    except OverflowError:
        return False


def good_memory(memory):
    return (memory.keys() == {'peak_allocated_bytes', 'peak_reserved_bytes'} and
            all(type(value) is int and 0 < value <= MEMORY_MAX for value in memory.values()) and
            memory['peak_allocated_bytes'] <= memory['peak_reserved_bytes'])


def auth_receipt(receipt, model_contract):
    fields = {'study','protocol_sha256','source_receipt_sha256','native_rows','scoring_rows','physical_geometry',
              'blind_wire_sha256','tokenizer_files','letter_token_ids','render_check_sha256'}
    require(type(receipt) is dict and receipt.keys() == fields and receipt['study'] == STUDY and
            receipt['protocol_sha256'] == PROTOCOL and receipt['source_receipt_sha256'] == SOURCE_RECEIPT and
            receipt['native_rows'] == ROWS and receipt['scoring_rows'] == len(coordinates()) and
            receipt['tokenizer_files'] == model_contract.TOKENIZER_FILES and
            all(model_contract.ishash(receipt[k]) for k in ('blind_wire_sha256','render_check_sha256')),
            'canonical_inference_receipt_changed')
    geometry = receipt['physical_geometry']
    require(type(geometry) is list and len(geometry) == len(MODES) * len(WIDTHS), 'sealed_physical_width_schedule_changed')
    for row, how in zip(geometry, product(MODES, WIDTHS), strict=True):
        require(type(row) is dict and row.keys() == {'mode','width','rows','batches','fillers','maximum_solution_span'} and
                (row['mode'], row['width']) == how and all(type(row[k]) is int and row[k] >= 0 for k in
                ('width','rows','batches','fillers','maximum_solution_span')) and
                row['batches'] == (row['rows'] + BATCH - 1) // BATCH and
                row['fillers'] == row['batches'] * BATCH - row['rows'], 'sealed_physical_cell_changed')
        require((row['maximum_solution_span'] > 0) == (row['rows'] > 0 and row['mode'] in CONTINUATION)
                and row['maximum_solution_span'] < row['width'], 'sealed_continuation_bound_changed')
    for mode in MODES:
        n = sum(v['rows'] for v in geometry if v['mode'] == mode)
        require(n == (2 * ROWS if mode in CONTINUATION else ROWS), 'incomplete_mode_census')
    pair = receipt['letter_token_ids']
    require(type(pair) is list and len(pair) == 2 and pair[0] != pair[1] and
            all(type(x) is int and 0 <= x < 128256 for x in pair), 'candidate_letter_token_registry_changed')
    return receipt


def auth_blind(rows, receipt, tokenizer):
    expected = coordinates()
    special = set(tokenizer.all_special_ids)
    vocabulary_size = len(tokenizer)
    require(type(rows) is list and len(rows) == len(expected), 'native_blind_row_count_changed')
    for row, key in zip(rows, expected, strict=True):
        require(type(row) is dict and row.keys() == {'ordinal','mode','solution','tokens','prefix','chars'} and
                (row['ordinal'], row['mode'], row['solution']) == key and type(row['ordinal']) is int and
                type(row['solution']) is int and type(row['tokens']) is list and 0 < len(row['tokens']) < WIDTHS[-1] and
                all(type(tok) is int and 0 <= tok < vocabulary_size and tok not in special for tok in row['tokens']),
                'native_blind_identity_scope_or_token_changed')
        if row['mode'] in CONTINUATION:
            require(type(row['prefix']) is int and 0 < row['prefix'] < len(row['tokens']) and
                    type(row['chars']) is int and 0 < row['chars'] <= 16000, 'unbounded_candidate_score_span')
        else:
            require(row['prefix'] is None and row['chars'] is None, 'letter_view_contains_unregistered_fields')
    require(census(rows) == receipt['physical_geometry'], 'native_physical_batch_census_changed')
    return rows


def source_root(folder):
    base = Path(folder).resolve()
    manifest = base / 'E334_READER.sha256'
    require(digest(manifest.read_bytes()) == 'bd2d0ab7022e6f76a0ff66078c67fd6ec04e0f138cb508dad26076d959988c8a',
            'E334_model_reader_parent_manifest_changed')
    module = base / 'common_e334.py'
    require(digest(module.read_bytes()) == '1a05b402f7494185a8f64a1ac0150d09207a823f6e16cbeb6bd75f90ef946b68',
            'E334_model_reader_common_code_changed')
    return base
