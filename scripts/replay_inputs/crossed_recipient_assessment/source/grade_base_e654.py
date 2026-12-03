"""Authenticate and grade the E631-frozen E632 menu-position crossover."""

import argparse
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import math
import os
from pathlib import Path
import stat
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np


STUDY = 'kam-e632-menu-position-crossover-v1'
PROTOCOL = '18113aeec10ac70f2c6b90cd8cd3984cf1e886daeb3eeea9beb4ac704b91a53e'
REGISTRATION = '119559671fbdc27e49ee80a7136a7814ad82efe902cef1de2b3c247aa72d26ee'
E623 = '18e91c7162d556434b010439afaa4eb7e0972d6c449a1fddc7986d790427411d'
ROLES = {'commissioning': 64, 'assessment': 128}
FLOOR = {'commissioning': 48, 'assessment': 96}
LAYOUTS = ('early', 'late')
MIRRORS = ('base', 'reverse')
QUERIES = ('factual', 'alternate')
EDITS = ('active', 'global-signed', '64-block')
ARMS = ('baseline', *(f'{position}-{edit}' for position, edit in product(LAYOUTS, EDITS)))
STRATA = tuple(product((0, 1), repeat=3))
DRAWS = 65_536
SEED = 631_109
LOWER = Fraction(1, 340)
DESC = (Fraction(1, 40), Fraction(39, 40))


class Rejected(ValueError):
    """A control, admission or authentication check failed."""


def need(condition, code):
    if not condition:
        raise Rejected(code)


def shape(role):
    return (1 if role == 'commissioning' else 7, ROLES[role], 2, 2, 2, 2, 2)


def validate_logits(role, arr):
    need(arr.dtype.str == '<f4' and arr.shape == shape(role), 'compact-logits-shape-or-dtype')
    bits = arr.view('<u4')
    need(np.isfinite(arr).all() and not np.any(bits & np.uint32(65535)),
         'compact-logits-finite-exact-bfloat16')


def validate_truth(role, target, strata):
    count = ROLES[role]
    need(target.shape == (count, 2, 2, 2, 2) and target.dtype.kind in 'iu'
         and ((target == 0) | (target == 1)).all(), 'truth-shape-or-candidate')
    need(np.array_equal(target[:, 0], target[:, 1])
         and np.array_equal(target[:, :, 0], target[:, :, 1])
         and (target[:, :, :, 0] != target[:, :, :, 1]).all()
         and (target[..., 0] != target[..., 1]).all(), 'truth-crossover-complements')
    need(strata.shape == (count, 3) and strata.dtype.kind in 'iu'
         and ((strata == 0) | (strata == 1)).all(), 'stratum-shape-or-categories')
    members = [np.flatnonzero((strata == cell).all(axis=1)) for cell in STRATA]
    need(all(len(group) == count // 8 for group in members), 'stratum-incomplete-or-unbalanced')
    return np.array(members, dtype=np.int64)


def exact_units(logits):
    ratios = [float(value).as_integer_ratio() for value in logits.ravel()]
    den = max(d for _, d in ratios)
    ints = np.array([n * (den // d) for n, d in ratios], dtype=object)
    return ints.reshape(logits.shape), den


def signs_and_margins(logits, truth, need_margins):
    truth_index = np.broadcast_to(truth[None, ..., None], logits.shape[:-1] + (1,))
    other_index = 1 - truth_index
    correct = np.take_along_axis(logits, truth_index, axis=-1)[..., 0]
    other = np.take_along_axis(logits, other_index, axis=-1)[..., 0]
    signs = (correct > other).astype(np.int8) - (correct < other).astype(np.int8)
    if not need_margins:
        return signs, None, None
    integers, den = exact_units(logits)
    a = np.take_along_axis(integers, truth_index, axis=-1)[..., 0]
    b = np.take_along_axis(integers, other_index, axis=-1)[..., 0]
    return signs, a - b, den


def strict_counts(signs):
    def summarize(choice):
        count = choice.shape[0]
        across = choice.reshape(count, -1)
        return {
            'views': int(choice.size),
            'correct_views': int(np.count_nonzero(choice > 0)),
            'opposite_world_donor_following_views': int(np.count_nonzero(choice < 0)),
            'tie_views': int(np.count_nonzero(choice == 0)),
            'strict_correct_families_all_views': int(np.count_nonzero((across > 0).all(axis=1))),
            'strict_donor_following_families_all_views': int(np.count_nonzero((across < 0).all(axis=1))),
        }

    return {
        arm: {'both_layouts': summarize(signs[i]), 'layouts': {
            layout: {'pooled': summarize(signs[i, :, j]), 'queries': {
                query: summarize(signs[i, :, j, :, q]) for q, query in enumerate(QUERIES)
            }} for j, layout in enumerate(LAYOUTS)
        }} for i, arm in enumerate(ARMS[:signs.shape[0]])
    }


def scientific_columns(margin, denominator):
    # All columns are exact integers in common units of 1/(16*denominator).
    # There are two host worlds and two menu orders for each query.
    direct = (margin[0:1] - margin[1:]).sum(axis=(3, 5))
    effects = {}
    statistics = {}
    for layout_i, layout in enumerate(LAYOUTS):
        for arm_i, arm in enumerate(ARMS[1:]):
            values = direct[arm_i, :, layout_i, :]
            name = f'M:{layout}:{arm}'
            effects[layout, arm, 'pooled'] = 2 * values.sum(axis=1)
            statistics[name] = effects[layout, arm, 'pooled']
            for q, query in enumerate(QUERIES):
                effects[layout, arm, query] = 4 * values[:, q]
                statistics[f'{name}:{query}'] = effects[layout, arm, query]

    for query in ('pooled', *QUERIES):
        d0 = effects['early', 'early-active', query] - effects['early', 'late-active', query]
        d1 = effects['late', 'late-active', query] - effects['late', 'early-active', query]
        # Each summand is a multiple of 2 in the shared units.
        for name, value in (('d0', d0), ('d1', d1), ('C', (d0+d1)//2), ('P', (d0-d1)//2)):
            statistics[f'{name}:{query}'] = value

    bound_names = ['d0:pooled', 'minus-d0', 'd1:pooled', 'minus-d1']
    statistics['minus-d0'] = -statistics['d0:pooled']
    statistics['minus-d1'] = -statistics['d1:pooled']
    for layout, position in product(LAYOUTS, repeat=2):
        for sham in EDITS[1:]:
            name = f'{layout}:{position}-active-minus-{sham}'
            statistics[name] = effects[layout, f'{position}-active', 'pooled'] - effects[layout, f'{position}-{sham}', 'pooled']
            bound_names.append(name)
    statistics['one-plus-C'] = 16*denominator + statistics['C:pooled']
    statistics['one-minus-C'] = 16*denominator - statistics['C:pooled']
    bound_names.extend(('C:factual', 'C:alternate', 'C:pooled', 'one-plus-C', 'one-minus-C'))
    need(len(bound_names) == len(set(bound_names)) == 17, 'registered-bound-roster')
    return statistics, tuple(bound_names)


def resamples(members, chunk=256):
    rng = np.random.Generator(np.random.PCG64(SEED))
    axis = np.arange(8)[None, :, None]
    for start in range(0, DRAWS, chunk):
        positions = rng.integers(16, size=(min(chunk, DRAWS-start), 8, 16), dtype=np.int64)
        yield members[axis, positions].reshape((-1, 128))


def bootstrap(members, columns):
    max_entry = max(abs(x) for x in columns.flat)
    # Ordinary logits use one bounded int64 array. Limb summation also supports the
    # entire finite BF16 wire, including jointly large and subnormal coordinates.
    plain = 128 * max_entry <= np.iinfo(np.int64).max
    if plain:
        source = columns.astype(np.int64)
    else:
        sign = np.where(columns < 0, -1, 1)
        limbs = [((abs(columns) >> bit) & 65535).astype(np.int64) * sign
                 for bit in range(0, max_entry.bit_length(), 16)]
    samples = np.empty((DRAWS, columns.shape[1]), dtype=np.int64 if plain else object)
    start = 0
    for family_ids in resamples(members):
        if plain:
            batch = source[family_ids].sum(axis=1, dtype=np.int64)
        else:
            batch = np.zeros((len(family_ids), columns.shape[1]), dtype=object)
            for limb in reversed(limbs):
                batch = (batch << 16) + limb[family_ids].sum(axis=1, dtype=np.int64)
        samples[start:start+len(batch)] = batch
        start += len(batch)
    return samples


def quantile(sorted_values, prob):
    off = prob * (len(sorted_values)-1)
    lo = off.numerator // off.denominator
    mix = off - lo
    left = int(sorted_values[lo])
    if mix == 0:
        return Fraction(left)
    return left + mix * (int(sorted_values[lo+1])-left)


def scientific(role, logits, target, strata):
    validate_logits(role, logits)
    members = validate_truth(role, target, strata)
    assessment = role == 'assessment'
    signs, margin, denominator = signs_and_margins(logits, target, assessment)
    counts = strict_counts(signs)
    stock = counts['baseline']['both_layouts']['strict_correct_families_all_views']
    result = {'stock_strict_both_layout_all_sixteen': stock, 'stock_floor': FLOOR[role],
              'stock_pass': stock >= FLOOR[role], 'raw_menu_counts': counts}
    if not assessment:
        return result

    statistics, bound_names = scientific_columns(margin, denominator)
    samples = bootstrap(members, np.column_stack(tuple(statistics.values())))
    scale = 16 * denominator * 128
    means, lower, descriptive = {}, {}, {}
    for i, (name, values) in enumerate(statistics.items()):
        means[name] = Fraction(sum(values), scale)
        ordered = np.sort(samples[:, i])
        if name in bound_names:
            lower[name] = quantile(ordered, LOWER) / scale
        descriptive[name] = {
            'mean_logits': float(means[name]),
            'descriptive_paired_95_logits': [float(quantile(ordered, q) / scale) for q in DESC],
        }

    def sham_specific(layout, position):
        return means[f'M:{layout}:{position}-active'] >= 1 and all(
            lower[f'{layout}:{position}-active-minus-{sham}'] > 0 for sham in EDITS[1:]
        )

    stock_pass = result['stock_pass']
    menu = stock_pass and means['C:pooled'] >= 1 and all(lower[name] > 0 for name in (
        'C:pooled', 'C:factual', 'C:alternate', 'd0:pooled', 'd1:pooled'
    )) and all(sham_specific(layout, layout) for layout in LAYOUTS)
    position_compatible = stock_pass and abs(means['P:pooled']) >= 1 and all(
        lower[name] > 0 for name in ('one-plus-C', 'one-minus-C')
    )
    early = position_compatible and all(lower[name] > 0 for name in ('d0:pooled', 'minus-d1')) and all(
        sham_specific(layout, 'early') for layout in LAYOUTS
    )
    late = position_compatible and all(lower[name] > 0 for name in ('minus-d0', 'd1:pooled')) and all(
        sham_specific(layout, 'late') for layout in LAYOUTS
    )
    need(sum((menu, early, late)) <= 1, 'nonexclusive-registered-classification')
    decision = ('menu-following' if menu else 'stationary-early' if early else
                'stationary-late' if late else 'unclassified')
    return result | {
        'classification': decision,
        'decision': {'menu_following': menu, 'stationary_early': early, 'stationary_late': late},
        'registered_one_sided_bounds': {
            name: descriptive[name] | {'one_sided_lower_familywise_logits': float(lower[name]),
                                       'lower_sign_exact': int(lower[name] > 0)-int(lower[name] < 0)}
            for name in bound_names
        },
        'descriptive_paired_estimates': descriptive,
        'bootstrap': {'draws': DRAWS, 'seed': SEED, 'strata': 8, 'families_each': 16,
                      'one_sided_contrasts': 17, 'lower_quantile': '1/340', 'interpolation': 'linear',
                      'rng': 'PCG64', 'draw_order': 'draw-stratum-member',
                      'comparisons_and_bounds_decided_exactly_before_display_rounding': True},
    }


BACKEND = 'forced-SDPA-MATH-BF16-paired-4D'
RUNTIME = {'gpu': 'NVIDIA RTX PRO 6000 Blackwell Server Edition', 'torch': '2.8.0+cu128',
           'transformers': '5.14.0', 'tokenizers': '0.22.2'}
MODEL = ['meta-llama/Meta-Llama-3-8B-Instruct', 'uf-hpg-2024-04-19']
TIMING_FIELDS = ('model_load_and_fixed_setup_s', 'commissioning_capture_s', 'technical_replay_s',
                 'worst_edited_score_b8_s', 'worst_compact_reduce_b8_s')
CANARY_FIELDS = ('stock_2d_vs_4d_rows', 'stock_repeat_rows', 'physical_repeat_rows',
                 'capture_returning_none_rows', 'same_world_early_rows', 'same_world_late_rows',
                 'pristine_reload_rows', 'edited_timing_probe_rows')
TECH_FIELDS = {'arms', 'geometry', 'full_logit_canaries', 'cross_query_prefix_pairs',
               'cross_layout_prefix_pairs', 'all_host_issued_and_off_band_bits_checked',
               'layer', 'mask_sha256', 'dose', 'call_plan', 'timing', 'assessment_projected_seconds',
               'effective_reserved_cap_bytes', 'technical_peak_reserved_bytes', 'tf32',
               'full_vocab_or_hidden_archived'}
SCORE_FIELDS = {'technical_sha256', 'arms', 'axes', 'compact', 'candidate_column_order',
                'score_calls', 'total_b8_calls', 'elapsed_seconds', 'peak_reserved_bytes',
                'full_vocab_or_hidden_archived'}


def pin(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def authenticated(path, expected, maximum, label, *, private=False):
    need(pin(expected), label + '-external-sha')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as handle:
        info = os.fstat(handle.fileno())
        need(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= maximum, label + '-bounded-regular-file')
        if private:
            need(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600,
                 label + '-owner-only-file')
        raw = handle.read(maximum + 1)
    need(len(raw) == info.st_size and sha256(raw).hexdigest() == expected, label + '-bytes-or-sha')
    return raw


def no_duplicate_fields(pairs):
    doc = dict(pairs)
    need(len(doc) == len(pairs), 'duplicate-json-field')
    return doc


def parse_doc(raw):
    def invalid(_):
        raise Rejected('nonfinite-json-constant')

    result = json.loads(raw, object_pairs_hook=no_duplicate_fields, parse_constant=invalid)
    need(type(result) is dict, 'receipt-not-object')
    return result


def doc(path, expected, label):
    return parse_doc(authenticated(path, expected, 262_144, label))


def canonical(doc):
    return (json.dumps(doc, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                       allow_nan=False) + '\n').encode('ascii')


def equals(value, expected, label):
    # JSON canonical equality keeps integer axes distinct from booleans.
    need(canonical(value) == canonical(expected), label)


def positive_seconds(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def projection(timing):
    need(type(timing) is dict and set(timing) == set(TIMING_FIELDS)
         and all(positive_seconds(timing[k]) for k in TIMING_FIELDS), 'engineering-finite-timing-fields')
    load, capture, technical, edited, reduce = (timing[k] for k in TIMING_FIELDS)
    result = 1.25*(load + 2*capture + technical + 1792*(edited + reduce))
    need(math.isfinite(result) and result > 0, 'engineering-finite-projection')
    return result


def call_plan(role):
    capture = 2*ROLES[role]
    scoring = capture*(1 if role == 'commissioning' else 7)
    return {'capture_b8': capture, 'technical_b8': 128, 'score_b8': scoring,
            'total_planned_b8': capture+128+scoring, 'hard_cap_b8': 384 if role == 'commissioning' else 2304}


def parent_gate(grade):
    decision = grade.get('decision')
    need(grade.get('role') == 'assessment' and grade.get('families') == 128
         and grade.get('technical_pass') is True and grade.get('keys_stayed_local') is True
         and grade.get('row_scores_or_targets_emitted') is False and type(decision) is dict
         and decision.get('stock_pass') is True and type(decision.get('whole_postquery_gate_by_mask')) is dict
         and decision['whole_postquery_gate_by_mask'].get('no-cut') is True
         and decision.get('localized_six_row_bands') == ['B'], 'registered-positive-e623-parent')


def commissioning_gate(grade, stage_sha256, source_sha256):
    required = {'study': STUDY, 'status': 'commissioning-graded', 'role': 'commissioning', 'complete': True,
                'stage_sha256': stage_sha256, 'protocol_sha256': PROTOCOL, 'registration_sha256': REGISTRATION,
                'e623_grade_sha256': E623, 'source_sha256': source_sha256, 'families': 64, 'views': 1024,
                'technical_pass': True, 'stock_floor': 48, 'stock_pass': True, 'assessment_engineering_fit': True,
                'keys_stayed_local': True, 'complete_compact_inputs_authenticated_before_key': True,
                'row_scores_or_targets_emitted': False}
    equals({k: grade.get(k) for k in required}, required, 'registered-positive-commissioning-grade')
    for field in ('worker_receipt_sha256', 'owner_receipt_sha256', 'technical_sha256', 'score_sha256',
                  'menu_logits_sha256', 'prompt_sha256', 'roster_sha256'):
        need(pin(grade.get(field)), 'commissioning-complete-commitments')
    stock = grade.get('stock_strict_both_layout_all_sixteen')
    need(type(stock) is int and 48 <= stock <= 64, 'commissioning-stock-floor')
    limit = projection(grade.get('engineering_timing'))
    need(limit == grade.get('assessment_projected_seconds') and limit < 1800, 'commissioning-wall-gate')


def physical_common(args, worker):
    need(all(pin(x) for x in (args.stage_sha256, args.source_sha256, args.worker_sha256,
                              worker.get('prompt_sha256'), worker.get('family_roster_sha256'))),
         'exact-physical-common-pins')
    return {'study': STUDY, 'role': args.role, 'stage_sha256': args.stage_sha256,
            'e631_protocol_sha256': PROTOCOL, 'e631_registration_sha256': REGISTRATION,
            'e623_safe_assessment_sha256': E623, 'commissioning_grade_sha256': args.commissioning_grade_sha256,
            'source_sha256': args.source_sha256, 'worker_sha256': args.worker_sha256,
            'prompt_sha256': worker['prompt_sha256'], 'family_roster_sha256': worker['family_roster_sha256'],
            'families': ROLES[args.role], 'batch_size': 8, 'width': 68, 'backend': BACKEND,
            'runtime': RUNTIME, 'model': MODEL, 'keys_opened': False}


def compact_read(root, expected, block, role):
    length = int(np.prod(shape(role))) * 4
    need(type(block) is dict and set(block) == {'file', 'bytes', 'sha256', 'arrays'}, 'compact-commitment-shape')
    equals({'file': block['file'], 'sha256': block['sha256'], 'arrays': block['arrays']},
           {'file': 'compact.private.npz', 'sha256': expected,
            'arrays': {'menu_logits': {'dtype': '<f4', 'shape': list(shape(role))}}},
           'compact-binary-commitment-or-array-contract')
    need(type(block['bytes']) is int and length < block['bytes'] <= length + 4096, 'compact-binary-size-claim')
    raw = authenticated(root / 'compact.private.npz', expected, length + 4096, 'compact-binary', private=True)
    need(len(raw) == block['bytes'], 'compact-file-exact-length')
    with ZipFile(BytesIO(raw)) as archive:
        entries = archive.infolist()
        need(len(entries) == 1 and entries[0].filename == 'menu_logits.npy'
             and entries[0].compress_type == ZIP_STORED and length < entries[0].file_size <= length+1024,
             'compact-zip-sole-bounded-npy')
        member = BytesIO(archive.read(entries[0]))
        need(np.lib.format.read_magic(member) == (1, 0), 'compact-npy-version')
        recorded_shape, fortran, dtype = np.lib.format.read_array_header_1_0(member, max_header_size=1024)
        need(recorded_shape == shape(role) and not fortran and dtype.str == '<f4', 'compact-exact-npy-header')
        body = member.read(length+1)
        need(len(body) == length and member.tell() == entries[0].file_size, 'compact-exact-npy-envelope')
        arr = np.frombuffer(body, dtype='<f4').reshape(recorded_shape)
    validate_logits(role, arr)
    return arr


def owner_truth(owner_rows, worker_rows, role):
    count = ROLES[role]
    need(len(owner_rows) == len(worker_rows) == count*16, 'complete-key-and-blind-view-count')
    truth = np.empty((count, 2, 2, 2, 2), dtype=np.int8)
    strata = np.empty((count, 3), dtype=np.int8)
    seen = set()
    for i in range(count):
        family = worker_rows[16*i]['family']
        need(pin(family) and family not in seen, 'unique-key-families')
        seen.add(family)
        cell = owner_rows[16*i]['stratum']
        need(type(cell) is list and len(cell) == 3 and all(type(j) is int and j in (0, 1) for j in cell),
             'canonical-key-stratum')
        strata[i] = cell
        for l, m, q, w in product(range(2), repeat=4):
            index = 16*i + 8*l + 4*m + 2*q + w
            row, worker = owner_rows[index], worker_rows[index]
            ids = worker['tokens']
            coordinates = (48, 50) if l == 0 else (55, 57)
            menu = sorted(ids[j] for j in coordinates)
            address = {'family': family, 'layout': LAYOUTS[l], 'mirror': MIRRORS[m], 'query': QUERIES[q], 'world': w}
            equals({k: row.get(k) for k in address}, address, 'ordered-exact-key-address')
            equals({k: worker.get(k) for k in address}, address, 'ordered-exact-blind-address')
            target, other = row['target_token_id'], row['other_token_id']
            need(type(target) is int and type(other) is int and target != other and sorted((target, other)) == menu
                 and row['stratum'] == cell, 'key-sorted-menu-and-stratum-join')
            truth[i, l, m, q, w] = menu.index(target)
    validate_truth(role, truth, strata)
    return truth, strata


GEOMETRY = {'B8': 8, 'width': 68, 'hidden': 4096, 'vocab': 128256, 'readout': 67, 'query_start': 42,
            'bands': {'early': list(range(45, 52)), 'late': list(range(52, 59))},
            'menu_coordinates': {'early': [48, 50], 'late': [55, 57]}}
AXES = {'layout': list(LAYOUTS), 'mirror': list(MIRRORS), 'query': list(QUERIES), 'world': [0, 1],
        'candidate': ['smaller_token_id', 'larger_token_id']}


def causal_mask_hash():
    mask = np.triu(np.full((68, 68), 0xff80, dtype='<u2'), k=1)
    return sha256(mask.tobytes() * 8).hexdigest()


def valid_moments(record, count, *, ratio):
    need(type(record) is dict and set(record) == {'count', 'min', 'mean', 'max'}
         and type(record['count']) is int and record['count'] == count, 'dose-summary-count')
    lo, avg, hi = (record[k] for k in ('min', 'mean', 'max'))
    if count == 0:
        need(lo is None and avg is None and hi is None, 'empty-dose-summary')
        return
    need(all(type(x) in (float, int) and math.isfinite(x) for x in (lo, avg, hi))
         and 0 <= lo <= hi, 'finite-ordered-dose-extrema')
    magnitude = max(1.0, abs(lo), abs(hi))
    need(lo-1e-10*magnitude <= avg <= hi+1e-10*magnitude, 'dose-mean-between-extrema')
    if ratio:
        need(0.95 <= lo <= hi <= 1.05, 'dose-realized-ratio-window')


def dose_contract(dose, count):
    names = ('active_norm', 'global_signed_norm', 'block_norm', 'global_signed_ratio', 'block_ratio')
    counters = {'rows_per_sham', 'bit_equal_zero_rows', 'eligible_nonzero_rows_per_sham'}
    need(type(dose) is dict and set(dose) == counters | {'by_layout_position', 'cohort_sha256',
                                                        'realized_nonzero_norm_ratio_inclusive'}
         and pin(dose['cohort_sha256']), 'complete-dose-cohort-commitment')
    equals(dose['realized_nonzero_norm_ratio_inclusive'], [0.95, 1.05], 'registered-dose-window')
    cells = dose['by_layout_position']
    need(type(cells) is dict and set(cells) == {f'{l}:{p}' for l, p in product(LAYOUTS, repeat=2)},
         'complete-layout-position-dose-grid')
    zeros = 0
    for layout, position in product(LAYOUTS, repeat=2):
        cell = cells[f'{layout}:{position}']
        need(type(cell) is dict and set(cell) == counters | {'position', 'fragment', *names},
             'exact-cell-dose-summary')
        expected = 56*count
        nzero = cell['bit_equal_zero_rows']
        need(type(nzero) is int and 0 <= nzero <= expected, 'dose-zero-row-denominator')
        zeros += nzero
        eligible = expected-nzero
        fixed = {'position': position, 'fragment': 'menu' if position == layout else 'neutral',
                 'rows_per_sham': expected, 'eligible_nonzero_rows_per_sham': eligible}
        equals({k: cell[k] for k in fixed}, fixed, 'exact-cell-dose-denominators')
        for name in names:
            ratio = name.endswith('_ratio')
            valid_moments(cell[name], eligible if ratio else expected, ratio=ratio)
    equals({k: dose[k] for k in counters}, {'rows_per_sham': 224*count, 'bit_equal_zero_rows': zeros,
                                          'eligible_nonzero_rows_per_sham': 224*count-zeros},
           'pooled-dose-census-sums')


def admit_scores(args, worker):
    names = {'technical.safe.json', 'score.safe.json', 'compact.private.npz'}
    root = args.scores
    need(root.is_dir() and not root.is_symlink() and {p.name for p in root.iterdir()} == names,
         'closed-physical-score-directory')
    tech = doc(root / 'technical.safe.json', args.technical_sha256, 'technical-receipt')
    score = doc(root / 'score.safe.json', args.score_sha256, 'score-receipt')
    common = physical_common(args, worker)
    need(set(tech) == set(common) | TECH_FIELDS | {'status'}, 'technical-receipt-exact-fields')
    need(set(score) == set(common) | SCORE_FIELDS | {'status'}, 'score-receipt-exact-fields')
    arm_names = list(ARMS[:shape(args.role)[0]])
    count = ROLES[args.role]
    plan = call_plan(args.role)
    fixed_tech = common | {
        'status': 'technical-pass', 'arms': arm_names, 'geometry': GEOMETRY,
        'full_logit_canaries': dict.fromkeys(CANARY_FIELDS, 128), 'cross_query_prefix_pairs': 8*count,
        'cross_layout_prefix_pairs': 8*count, 'all_host_issued_and_off_band_bits_checked': True,
        'layer': 16, 'mask_sha256': causal_mask_hash(), 'call_plan': plan, 'tf32': False,
        'full_vocab_or_hidden_archived': False,
    }
    equals({k: tech[k] for k in fixed_tech}, fixed_tech, 'technical-registered-complete-parity-and-shape')
    projected = projection(tech['timing'])
    need(type(tech['assessment_projected_seconds']) in (int, float)
         and projected == tech['assessment_projected_seconds']
         and (args.role == 'commissioning' or projected < 1800), 'technical-exact-projected-wall')
    memory = (tech['effective_reserved_cap_bytes'], tech['technical_peak_reserved_bytes'], score['peak_reserved_bytes'])
    cap, tech_peak, score_peak = memory
    need(all(type(v) is int for v in memory) and 0 < tech_peak <= score_peak <= cap <= 96*2**30,
         'technical-physical-memory-cap')
    dose_contract(tech['dose'], count)
    fixed_score = common | {
        'status': 'complete-keyless-compact-score', 'technical_sha256': args.technical_sha256,
        'arms': arm_names, 'axes': AXES, 'candidate_column_order': 'ascending-token-id',
        'score_calls': plan['score_b8'], 'total_b8_calls': plan['total_planned_b8'],
        'full_vocab_or_hidden_archived': False,
    }
    equals({k: score[k] for k in fixed_score}, fixed_score, 'score-registered-complete-axes-and-call-counts')
    need(positive_seconds(score['elapsed_seconds']) and score['elapsed_seconds'] < 1800,
         'score-complete-within-wall')
    arr = compact_read(root, args.menu_logits_sha256, score['compact'], args.role)
    return arr, tech, score


def grade_with_owner(args, source, worker, worker_rows):
    # Do not move this input gate after load_owner. It authenticates both sealed
    # numerical receipts and the bounded compact byte payload before key access.
    logits, tech, score = admit_scores(args, worker)
    _, owner_rows = source.load_owner(args.owner, args.owner_receipt_sha256, worker, args.worker_sha256,
                                      worker_rows, tokenizer_dir=args.tokenizer)
    target, strata = owner_truth(owner_rows, worker_rows, args.role)
    result = scientific(args.role, logits, target, strata)
    return {
        'study': STUDY, 'status': args.role + '-graded', 'role': args.role, 'complete': True,
        'stage_sha256': args.stage_sha256, 'source_sha256': args.source_sha256,
        'protocol_sha256': PROTOCOL, 'registration_sha256': REGISTRATION, 'e623_grade_sha256': E623,
        'commissioning_grade_sha256': args.commissioning_grade_sha256,
        'families': ROLES[args.role], 'views': 16*ROLES[args.role], 'technical_pass': True,
        'assessment_engineering_fit': tech['assessment_projected_seconds'] < 1800,
        'assessment_projected_seconds': tech['assessment_projected_seconds'], 'engineering_timing': tech['timing'],
        'worker_receipt_sha256': args.worker_sha256, 'owner_receipt_sha256': args.owner_receipt_sha256,
        'technical_sha256': args.technical_sha256, 'score_sha256': args.score_sha256,
        'menu_logits_sha256': args.menu_logits_sha256, 'prompt_sha256': worker['prompt_sha256'],
        'roster_sha256': worker['family_roster_sha256'], 'keys_stayed_local': True,
        'complete_compact_inputs_authenticated_before_key': True, 'row_scores_or_targets_emitted': False,
        'dose_aggregate': tech['dose'],
        'physical_application_seconds': score['elapsed_seconds'],
        'physical_peak_reserved_bytes': score['peak_reserved_bytes'],
    } | result


def work(args, source):
    parent_gate(doc(args.e623_safe, E623, 'e623-parent-assessment'))
    need(source.stage(args.source_sha256) == args.source_sha256, 'exact-source-stage')
    if args.role == 'assessment':
        need(args.commissioning_grade is not None and pin(args.commissioning_grade_sha256),
             'assessment-external-prior-commissioning-pin')
        passed = doc(args.commissioning_grade, args.commissioning_grade_sha256, 'commissioning-admission')
        commissioning_gate(passed, args.stage_sha256, args.source_sha256)
    need(source.scope_gate(args.role, stage_sha256=args.stage_sha256, source_sha256=args.source_sha256,
                           commissioning_grade=args.commissioning_grade,
                           commissioning_grade_sha256=args.commissioning_grade_sha256) == args.commissioning_grade_sha256,
         'registered-exact-source-role')
    worker, rows = source.load_worker(args.worker, args.worker_sha256, stage_sha256=args.stage_sha256,
                                      role=args.role, commissioning_grade_sha256=args.commissioning_grade_sha256)
    need(worker['source_sha256'] == args.source_sha256, 'blind-source-manifest-binding')
    return grade_with_owner(args, source, worker, rows)


def assembled_grade_stage(root, stage_pin, source_pin):
    raw = authenticated(root / 'E632_STAGE.sha256', stage_pin, 24_576, 'assembled-stage')
    names = {}
    for line in raw.decode('ascii').splitlines():
        value, name = line.split('  ', 1)
        path = Path(name)
        need(pin(value) and name not in names and not path.is_absolute() and '..' not in path.parts
             and name == path.as_posix(), 'assembled-stage-line-shape')
        names[name] = value
    grade_parts = {'grade_e632.py', 'fixture_grade_e632.py', 'grade-generated.safe.json',
                   'E632_GRADE.sha256', 'GRADE_ABI_E632.md'}
    required = {f'source/{name}' for name in grade_parts | {'source_e632.py', 'E632_SOURCE.sha256'}}
    need(required <= names.keys() and names['source/E632_SOURCE.sha256'] == source_pin,
         'assembled-stage-grade-and-source-members')
    for part in sorted(required):
        authenticated(root / part, names[part], 131_072, 'assembled-grade-member')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role', choices=ROLES, required=True)
    for name in ('worker', 'owner', 'scores', 'tokenizer', 'e623-safe', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    for name in ('stage-sha256', 'source-sha256', 'worker-sha256', 'owner-receipt-sha256',
                 'technical-sha256', 'score-sha256', 'menu-logits-sha256'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--commissioning-grade', type=Path)
    p.add_argument('--commissioning-grade-sha256')
    args = p.parse_args()
    try:
        assembled_grade_stage(Path(__file__).resolve().parent.parent, args.stage_sha256, args.source_sha256)
        import source_e632 as source

        need(not args.output.exists() and args.output.is_absolute()
             and args.output.parent == args.output.parent.resolve(strict=True), 'fresh-owner-output')
        output = canonical(work(args, source))
        fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(output)
            stream.flush()
            os.fsync(stream.fileno())
        print(sha256(output).hexdigest())
    except Rejected as exc:
        raise SystemExit(f'e632-grade-{exc}') from None
    except (ValueError, TypeError, OSError, KeyError, AttributeError, IndexError, OverflowError, BadZipFile, EOFError):
        raise SystemExit('e632-grade-fail-closed') from None


if __name__ == '__main__':
    main()
