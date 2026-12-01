"""Check E175 public-safe chronology, commitments, cap and source-stop arithmetic."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(name):
    return sha256((ROOT / name).read_bytes()).hexdigest()


def load(name):
    return json.loads((ROOT / name).read_bytes())


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_pins(pins, scope, custody):
    for name, expected in load(pins)['source_sha256'].items():
        observed = digest(name) if (ROOT / name).is_file() else custody.get(name)
        need(observed == expected, scope + ' commitment mismatch')


def verify():
    lines = (ROOT / 'SHA256SUMS').read_text().splitlines()
    paths = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    need(lines == [f'{digest(name)}  {name}' for name in paths], 'package hash mismatch')
    design = load('design.json')
    amendment = load('chronology-amendment-v2.json')
    first = load('receipts/independent-metadata-stop.json')
    meta = load('receipts/metadata-qualification.json')
    capture = load('receipts/native-capture.json')
    outcome = load('receipts/source-qualification.json')
    independent = load('receipts/independent-capacity-readback.json')
    metadata_sources = [meta['archive'], *meta['amendment_source_objects'],
                        *(p for row in meta['records'] for p in row['release_entries'].values())]
    custody = {entry['path']: entry['sha256'] for entry in metadata_sources}
    for name in ('panel-lock', 'metadata-amendment-lock', 'pre-native-lock', 'parser-compatibility-lock'):
        check_pins('receipts/' + name + '.json', name, custody)
    need(first['archive_metadata_qualified_editions'] == 7 and first['registered_editions'] == 8 and first['native_files_read'] == 0
         and digest('receipts/independent-metadata-stop.json') == amendment['unchanged_v1_stop_sha256']
         and digest('receipts/metadata-stop.json') == first['stop_receipt_sha256'], 'original stop linkage differs')
    expected_versions = [92, 93, 94, 95, 114, 115, 116, 117]
    need([v['version'] for v in meta['records']] == expected_versions and not meta['native_opened'], 'amended archive roster differs')
    delayed = meta['records'][-1]
    need(delayed['declared_release_day'] == amendment['only_affected_release_day'] == '2025-07-25'
         and delayed['declared_next_release_day'] == amendment['declared_successor_day_still_on_prior_release_entries'] == '2025-08-22'
         and delayed['superseded_day'] == amendment['actual_successor_day'] == '2025-09-05'
         and len(meta['amendment_source_objects']) == 3, 'planned and actual clock attestations differ')
    need(len(capture['objects']) == 16 and {(x['version'], x['format']) for x in capture['objects']} ==
         {(v, kind) for v in expected_versions for kind in design['types']}, 'closed format coverage differs')
    need(sum(p['bytes'] for p in metadata_sources) + 350000 == meta['metadata_bytes'] == 1735265
         and sum(x['bytes'] for x in capture['objects']) == capture['native_bytes'] == 33185317
         and meta['metadata_bytes'] + capture['native_bytes'] == capture['combined_bytes'] == outcome['total_acquisition_bytes']
         == independent['total_cumulative_body_bytes'] == 34920582 <= design['transfer_hard_cap_bytes'] == 35000000,
         'cumulative byte cap differs')
    need(digest('receipts/pre-native-lock.json') == capture['pre_native_lock_sha256']
         and digest('receipts/metadata-qualification.json') == outcome['metadata_sha256']
         and digest('receipts/native-capture.json') == outcome['native_capture_sha256'] == independent['native_capture_sha256']
         and digest('receipts/source-qualification.json') == independent['source_qualification_sha256'], 'custody receipts differ')
    need(outcome['status'] == 'source_capacity_stop' and outcome['cohort_private_commitment_sha256'] is None
         and outcome['no_model_scoring_or_prompts'] and not independent['candidate_roster_generated']
         and all(outcome['typed_fixture'].values()), 'source-stop scope differs')
    expected = ((79, 1), (78, 2))
    typed_cells = 0
    for spec, capacity in zip(design['blocks'], expected):
        name = spec['name']
        panel = outcome['panels'][name]
        check = independent['counts'][name]
        raw = panel['raw_adjacent_pairs']
        need(raw == check['raw_adjacent_pairs'] and len(raw) == 3 and sum(v['changed'] for v in raw.values()) == 171
             and sum(v['stable'] for v in raw.values()) == 45, 'adjacent counts differ')
        need(panel['floor_per_label'] == spec['floor_per_label'] and panel['native_type'] == spec['frozen_type']
             and panel['series_month_components'] == sum(capacity) == 80 and not panel['source_floors_pass'], 'panel floor or type differs')
        for label, n in zip(('changed', 'stable'), capacity):
            item = panel['deduplicated'][label]
            c = item['counts']
            need(c['components'] == n and c['exact_clock_both_correct'] == n
                 and c['latest_only_both_correct'] == (0 if label == 'changed' else n)
                 and all(c[k] == v for k, v in check['deduplicated'][label].items()), 'panel capacity or comparator differs')
            need(item['gates'] == {'count': n >= spec['floor_per_label'],
                                   'series': c['series_with_case'] >= design['minimum_distinct_series_per_class'],
                                   'transition': c['distinct_transitions_with_case'] >= design['minimum_post_release_transitions_per_class']},
                 'capacity gate differs')
        for item in panel['format_and_time_attestations']:
            csv, sheet = (item['native_attestations'][k] for k in ('csv', 'xlsx'))
            need(csv['typed_grid_cells'] == sheet['typed_grid_cells'] and csv['embedded_release_fields'] == 8,
                 'exact format agreement differs')
            typed_cells += csv['typed_grid_cells']
    need(typed_cells == 608, 'typed-cell total differs')
    print('E175 exact package hashes, eight clocks, sixteen files, 608 cells, and both capacity stops verified.')


if __name__ == '__main__':
    verify()
