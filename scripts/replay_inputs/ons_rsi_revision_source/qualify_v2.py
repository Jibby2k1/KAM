"""Independent typed source/clock agreement and adjacent-pair capacity for E175."""
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import json
import re

from acquire import PLAN, ROOT, RECEIPTS, check_pins, digest, load, need, seal
from source_format import as_date, canon, csv_tables, read_table, xlsx_tables

KINDS = {'csv': csv_tables, 'xlsx': xlsx_tables}
HEADER_FIELDS = ('title', 'unit', 'preunit', 'base year', 'index base')


def months(first, last):
    yr, mo = map(int, first.split('-'))
    dates = []
    while (current := f'{yr:04d}-{mo:02d}') <= last:
        dates.append(current)
        yr += mo == 12
        mo = mo % 12 + 1
    return dates


def title_type(text, block):
    compact = re.sub(r'[^a-z0-9]', '', text.casefold())
    kind = 'vol' if 'volume' in block['frozen_type'] else 'val'
    expanded = ('volume' if kind == 'vol' else 'value') + 'seasonallyadjusted'
    return 'allbusinessindex' in compact and (kind + 'sa' in compact or expanded in compact)


def dates(headers, field, day, require_csv, codes):
    by = headers.get(field, {})
    known = {code: as_date(by[code]) for code in codes if by.get(code)}
    attested = {day} if isinstance(day, str) else set(day)
    need(set(known.values()) <= attested, 'file embedded release date conflicts with publisher clock')
    need(not require_csv or set(known) == set(codes), 'CSV required embedded issued metadata is missing')
    return len(known)


def load_edition(edition, block, pinned):
    codes = set(block['series'])
    version = edition['version']
    records, observations, fields = {}, {}, {}
    beginning = block['reference_range'][0]
    want_months = months(beginning, edition['reference_through'])
    for fmt, reader in KINDS.items():
        item = pinned[(version, fmt)]
        path = ROOT / item['path']
        raw = path.read_bytes()
        need(len(raw) == item['bytes'] and digest(raw) == item['sha256'], 'private source bytes changed')
        headers, values = read_table(reader(path), codes, first_month=beginning)
        need(set(values) == set(want_months), 'monthly grid/latest-month differs from declared reference')
        need(all(vals[c] is not None for c in codes for vals in values.values()), 'missing typed monthly cell')
        need(all(title_type(headers['title'][c], block) for c in codes), 'selected series fails frozen type predicate')
        observed_declaration = dates(headers, 'release date', edition['declared_release_day'], fmt == 'csv', codes)
        next_declaration = dates(headers, 'next release', (edition['declared_next_release_day'], edition['superseded_day']), False, codes)
        fields[fmt] = {key: {code: canon(headers.get(key, {}).get(code, '')) for code in codes} for key in HEADER_FIELDS}
        observations[fmt] = values
        records[fmt] = {'typed_grid_cells': len(values)*len(codes), 'embedded_release_fields': observed_declaration,
                        'embedded_next_release_fields': next_declaration}
    need(observations['csv'] == observations['xlsx'], 'independent format agreement failed on exact monthly values')
    combined, omitted = {}, {}
    for field in HEADER_FIELDS:
        differing = [c for c in codes if fields['csv'][field][c] and fields['xlsx'][field][c]
                     and fields['csv'][field][c] != fields['xlsx'][field][c]]
        need(not differing, 'independent format agreement failed on declared typed metadata')
        combined[field] = {c: fields['csv'][field][c] or fields['xlsx'][field][c] for c in codes}
        omitted[field] = {fmt: sum(not entry for entry in fields[fmt][field].values()) for fmt in KINDS}
    return observations['csv'], combined, {'version': version, 'reference_through': edition['reference_through'],
                                           'native_attestations': records, 'typed_metadata_omissions': omitted}


def oracle(history, code, month, cutoff):
    eligible = [(issued, vals[month][code]) for issued, vals in history if issued <= cutoff and month in vals and code in vals[month]]
    return max(eligible)[1] if eligible else None


def bracket_before(iso):
    from datetime import datetime, timedelta
    return (datetime.fromisoformat(iso) - timedelta(microseconds=1)).isoformat()


def candidate_for(history, code, month, left, right):
    boundaries = history[left][0], history[right][0]
    direct = tuple(history[edition][1][month][code] for edition in (left, right))
    actual = tuple(oracle(history, code, month, t) for t in boundaries)
    need(direct == actual and oracle(history, code, month, bracket_before(boundaries[1])) == direct[0],
         'typed clock disagrees with direct pair or release boundary')
    return {'series': code, 'reference_month': month, 'before': str(direct[0]), 'after': str(direct[1]),
            'before_utc': boundaries[0], 'after_utc': boundaries[1], 'label': 'changed' if direct[0] != direct[1] else 'stable',
            'latest_only_both_correct': actual[0] == direct[1]}


def case_priority(case):
    key = '|'.join(case[k] for k in ('series', 'reference_month', 'before_utc', 'after_utc'))
    return sha256((PLAN['panel_hash_salt'] + '|' + key).encode()).hexdigest()


def summarize_case_roster(block, history):
    listed = {}
    pair_stats = {}
    for left in range(len(history)-1):
        right = left+1
        left_months = set(history[left][1])
        right_months = set(history[right][1])
        need(len(right_months-left_months) == 1 and not left_months-right_months, 'consecutive monthly acquisition differs')
        candidates = sorted(left_months & right_months & set(months(*block['reference_range'])))
        counters = Counter()
        for month in candidates:
            for code in block['series']:
                item = candidate_for(history, code, month, left, right)
                counters[item['label']] += 1
                listed.setdefault((code, month), []).append(item)
        pair_stats[history[right][0]] = {k: counters[k] for k in ('changed', 'stable')}
    unique = {'changed': [], 'stable': []}
    for cases in listed.values():
        changes = [x for x in cases if x['label'] == 'changed']
        selected = changes[0] if changes else min(cases, key=case_priority)
        unique[selected['label']].append(selected)
    audit, passed = {}, True
    for label, groups in unique.items():
        groups.sort(key=case_priority)
        counts = {'components': len(groups), 'series_with_case': len({r['series'] for r in groups}),
                  'distinct_transitions_with_case': len({r['after_utc'] for r in groups}),
                  'exact_clock_both_correct': len(groups), 'latest_only_both_correct': sum(r['latest_only_both_correct'] for r in groups)}
        tests = {'count': counts['components'] >= block['floor_per_label'],
                 'series': counts['series_with_case'] >= PLAN['minimum_distinct_series_per_class'],
                 'transition': counts['distinct_transitions_with_case'] >= PLAN['minimum_post_release_transitions_per_class']}
        audit[label] = {'counts': counts, 'gates': tests}
        passed &= all(tests.values())
    return {'raw_adjacent_pairs': pair_stats, 'deduplicated': audit, 'source_floors_pass': passed,
            'series_month_components': len(listed)}, unique


def fixture():
    stamps = ('2020-01-01T06:00:00+00:00', '2020-02-01T06:00:00+00:00', '2020-03-01T06:00:00+00:00')
    values = ({'2019-12': {'X': Decimal('4.20'), 'Y': Decimal('0.5')}},
              {'2019-12': {'X': Decimal('4.21'), 'Y': Decimal('0.50')}, '2020-01': {'X': Decimal('9'), 'Y': Decimal('3')}},
              {'2019-12': {'X': Decimal('4.210'), 'Y': Decimal('0.5')}, '2020-01': {'X': Decimal('9'), 'Y': Decimal('2')},
               '2020-02': {'X': Decimal('0'), 'Y': Decimal('1')}})
    history = tuple(zip(stamps, values))
    need(oracle(history, 'X', '2020-01', stamps[0]) is None and oracle(history, 'X', '2019-12', bracket_before(stamps[0])) is None,
         'oracle generated absent-case check failed')
    changed = candidate_for(history, 'X', '2019-12', 0, 1)
    stable = candidate_for(history, 'Y', '2019-12', 0, 1)
    need(changed['label'] == 'changed' and not changed['latest_only_both_correct'], 'latest-only generated revision check failed')
    need(stable['label'] == 'stable' and stable['latest_only_both_correct'], 'latest-only generated stable check failed')
    test = {'series': ['X', 'Y'], 'reference_range': ['2019-12', '2020-01'], 'floor_per_label': 0}
    stats, labels = summarize_case_roster(test, history)
    need(stats['series_month_components'] == 4 and {label: len(rows) for label, rows in labels.items()} == {'changed': 2, 'stable': 2},
         'generated roster introduction/split/deduplication check failed')
    return {'publication_boundary': True, 'missing_month': True, 'latest_only_changed_vs_stable': True,
            'component_deduplication_and_new_month_exclusion': True}


def run():
    check_pins('receipts/pre-native-lock.json')
    check_pins('receipts/parser-compatibility-lock.json')
    test = fixture()
    metadata = load('receipts/metadata-qualification.json')
    capture = load('receipts/native-capture.json')
    need(capture['combined_bytes'] <= PLAN['transfer_hard_cap_bytes'] and len(capture['objects']) == 16,
         'locked source coverage/cap memo differs')
    pinned = {(k['version'], k['format']): k for k in capture['objects']}
    panels = {}
    private_rosters = {}
    addresses, refs, releases = (set() for _ in range(3))
    completed = []
    ongoing = None
    try:
        for block in PLAN['blocks']:
            editions = [r for r in metadata['records'] if r['block'] == block['name']]
            need(len(editions) == 4 and not (addresses & set(block['series']))
                 and not (refs & set(months(*block['reference_range'])))
                 and not (releases & {r['published_utc'] for r in editions}), 'panel independence or exact source count failed')
            addresses.update(block['series'])
            refs.update(months(*block['reference_range']))
            releases.update(r['published_utc'] for r in editions)
            history, native_summary = [], []
            reference_fields = None
            for edition in editions:
                ongoing = {'panel': block['name'], 'version': edition['version']}
                row, meaning, receipt = load_edition(edition, block, pinned)
                if reference_fields is None:
                    reference_fields = meaning
                need(reference_fields == meaning, 'selected type or declared basis changes across editions')
                history.append((edition['published_utc'], row))
                native_summary.append(receipt)
                completed.append(ongoing)
            stats, choices = summarize_case_roster(block, history)
            panels[block['name']] = {**stats, 'format_and_time_attestations': native_summary,
                                     'floor_per_label': block['floor_per_label'], 'native_type': block['frozen_type']}
            private_rosters[block['name']] = choices
    except Exception as err:
        seal('receipts/source-qualification-parser-v2-stop.json', {'status': 'source_integrity_stop', 'failure': str(err),
             'type': type(err).__name__, 'fixture': test, 'completed_editions': completed, 'failed_scope': ongoing,
             'native_bytes': capture['native_bytes'], 'total_acquisition_bytes': capture['combined_bytes'], 'prompt_scoring_opened': False})
        raise
    success = all(stats['source_floors_pass'] for stats in panels.values())
    roster_pin = None
    if success:
        roster_pin = seal('native-private/qualified-rosters.json', private_rosters)
    result = {'status': 'source_capacity_admitted' if success else 'source_capacity_stop',
              'metadata_sha256': digest((RECEIPTS / 'metadata-qualification.json').read_bytes()),
              'native_capture_sha256': digest((RECEIPTS / 'native-capture.json').read_bytes()),
              'typed_fixture': test, 'panels': panels, 'cohort_private_commitment_sha256': roster_pin,
              'total_acquisition_bytes': capture['combined_bytes'], 'no_model_scoring_or_prompts': True}
    print('Qualification', seal('receipts/source-qualification.json', result), result['status'])


if __name__ == '__main__':
    run()
