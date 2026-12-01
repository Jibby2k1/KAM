"""Audit typed ComCat origin histories and emit count-only capacity receipts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
from itertools import combinations, pairwise
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import json

import source_pilot as source

HOUR = 3_600_000
DAY = 24 * HOUR
FIELDS = ('eventtime', 'latitude', 'longitude', 'depth')
ERROR_FIELDS = ('magnitude-error', 'horizontal-error', 'vertical-error')


def nonnull_dec(value):
    return Decimal(value) if value is not None else None


def delay_band(value):
    if value < 0:
        return None
    if value < HOUR:
        return 'lt-hour'
    if value < DAY:
        return '1-hour-to-lt-day'
    if value < 30 * DAY:
        return '1-day-to-lt-30-days'
    return 'at-least-30-days'


def geo_distance(first, second):
    def ang(event):
        row = event['latest_coordinates']
        return radians(float(row[1])), radians(float(row[0]))
    try:
        a, x = ang(first)
        b, y = ang(second)
    except (TypeError, IndexError):
        return None
    q = sin((b - a) / 2)**2 + cos(a) * cos(b) * sin((y - x) / 2)**2
    return 2 * 6371.0088 * asin(min(1.0, sqrt(q)))


def coalesce(events):
    parent = list(range(len(events)))
    edge_count = Counter()

    def owner(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, j in combinations(range(len(events)), 2):
        first, second = events[i][1], events[j][1]
        products_a = {v['code'] for v in first['origins']}
        products_b = {v['code'] for v in second['origins']}
        aliases = set(first['aliases']) & set(second['aliases'])
        shared = products_a & products_b
        pair_times = first['latest_origin_ms'], second['latest_origin_ms']
        distance = geo_distance(first, second)
        cluster = all(isinstance(n, int) for n in pair_times) and distance is not None and (
            abs(pair_times[0] - pair_times[1]) <= DAY and distance <= 100)
        for key, flag in [('alias', aliases), ('shared-origin-code', shared), ('time-space-neighbor', cluster)]:
            if flag:
                edge_count[key] += 1
        if aliases or shared or cluster:
            parent[owner(j)] = owner(i)
    return [owner(i) for i in range(len(events))], edge_count


def eligible_signature(origin):
    content = origin['origin']
    mag, tag, review = content['magnitude'], content['magnitude-type'], content['review-status']
    if mag is None or tag is None or review is None or content['eventtime'] is None:
        return None
    if any(content[field] is None for field in ('latitude', 'longitude', 'depth')):
        return None
    if not content['eventsource'] or not content['eventsourcecode']:
        return None
    return tag.lower(), review.lower(), content['eventsource'].lower(), content['eventsourcecode']


def analyze_event(event, count):
    versions = defaultdict(list)
    delay_histogram = Counter()
    positive, stable = set(), set()
    absolute_changes = []
    clock_like_top_level, clock_like_properties = set(), set()
    for row in event['origins']:
        origin = row['origin']
        versions[row['code']].append(row)
        count['exact_us_origin_version_rows'] += 1
        count['exact_delete_version_rows'] += row['status'] == 'DELETE'
        count['versions_with_attachment_manifest_modified_time'] += row['attachment_manifest_with_modified_time'] > 0
        for field in ERROR_FIELDS:
            err = nonnull_dec(origin[field])
            if err is not None:
                count[field + '_present'] += 1
                if err != Decimal(0):
                    count[field + '_nonzero'] += 1
        for field in row['product_metadata_keys']:
            if any(term in field.lower() for term in ('publish', 'receipt', 'received', 'seen', 'disseminat')):
                clock_like_top_level.add(field)
        for field in row['origin_property_keys']:
            if any(term in field.lower() for term in ('publish', 'receipt', 'received', 'seen', 'disseminat')):
                clock_like_properties.add(field)
        if origin['eventtime'] is not None:
            delay = row['update_ms'] - origin['eventtime']
            delay_histogram[delay_band(delay) or 'negative'] += 1
    count['events_with_exact_us_origin'] += bool(versions)
    count['events_with_superseded_same_key'] += any(len(seq) >= 2 for seq in versions.values())
    for chain in versions.values():
        assert chain == sorted(chain, key=lambda v: v['update_ms'])
        for previous, current in pairwise(chain):
            count['adjacent_same_key_version_pairs'] += 1
            if 'DELETE' in (previous['status'], current['status']):
                count['adjacencies_touching_delete'] += 1
                continue
            a, b = eligible_signature(previous), eligible_signature(current)
            if a is None or b is None:
                count['incomplete_active_adjacent_pairs'] += 1
                continue
            if a[2:] != b[2:]:
                count['on_product_event_identity_change_pairs'] += 1
                continue
            one, two = previous['origin'], current['origin']
            if a[0] != b[0]:
                count['same_key_magnitude_type_switch_pairs'] += 1
                continue
            count['same_magnitude_type_active_pairs'] += 1
            if any(one[field] != two[field] if field == 'eventtime' else
                   nonnull_dec(one[field]) != nonnull_dec(two[field]) for field in FIELDS):
                count['other_typed_coordinate_depth_or_eventtime_change_pairs'] += 1
            if a[1] != b[1]:
                count['review_class_transition_pairs'] += 1
                continue
            lag = delay_band(current['update_ms'] - two['eventtime'])
            if lag is None:
                count['excluded_negative_creation_delay_pairs'] += 1
                continue
            size = abs(Decimal(two['magnitude']) - Decimal(one['magnitude']))
            if size > 0:
                count['eligible_changed_magnitude_adjacent_pairs'] += 1
                positive.add((a[0], a[1], lag))
                absolute_changes.append(size)
            else:
                count['eligible_stable_magnitude_adjacent_pairs'] += 1
                stable.add((a[0], a[1], lag))
    return positive, stable, delay_histogram, clock_like_top_level, clock_like_properties, absolute_changes


def capacity(roles):
    pairs = {frozenset((a, b)) for a, b in combinations(roles, 2)
             if (roles[a][0] & roles[b][1]) or (roles[b][0] & roles[a][1])}
    nodes = sorted(roles)

    @lru_cache(None)
    def solve(remaining):
        if not remaining:
            return 0
        first, *tail = remaining
        best = solve(tuple(tail))
        for i, partner in enumerate(tail):
            if frozenset((first, partner)) in pairs:
                best = max(best, 1 + solve(tuple(tail[:i] + tail[i + 1:])))
        return best

    return len(pairs), solve(tuple(nodes))


def summarize(plan, pilot):
    available = [(block['name'], item) for block in pilot['blocks'] for item in block['events']]
    grouping, edges = coalesce(available)
    components = defaultdict(set)
    for (block, _), group in zip(available, grouping, strict=True):
        components[group].add(block)
    cross_block = {group for group, blocks in components.items() if len(blocks) > 1}

    blocks = {}
    for block in pilot['blocks']:
        name = block['name']
        roles = defaultdict(lambda: [set(), set()])
        counts, lags = Counter(), Counter()
        product_clock_fields, property_clock_fields = set(), set()
        changes = []
        for (acquisition, row), group in zip(available, grouping, strict=True):
            if acquisition != name:
                continue
            pos, stable, lag, clock_top, clock_props, actual_changes = analyze_event(row, counts)
            lags.update(lag)
            product_clock_fields |= clock_top
            property_clock_fields |= clock_props
            changes.extend(actual_changes)
            if group not in cross_block:
                roles[group][0].update(pos)
                roles[group][1].update(stable)
        num_edges, maximum = capacity(roles)
        blocks[name] = {'discovery_request_failed': block['discovery_request_failed'],
                        'discovered_events': block['discovered_count'], 'detail_events_available': len(block['events']),
                        'independent_role_families_after_exclusions': len(roles),
                        'family_positive_count': sum(bool(a) for a, _ in roles.values()),
                        'family_stable_sham_count': sum(bool(b) for _, b in roles.values()),
                        'families_with_both_eligible_roles': sum(bool(a and b) for a, b in roles.values()),
                        'eligible_matching_edges': num_edges,
                        'maximum_retrospective_disjoint_positive_sham_pairs': maximum,
                        'maximum_exact_public_as_of_pairs': 0,
                        'latest_body_product_fields_that_look_like_publication_fields': sorted(product_clock_fields),
                        'latest_body_origin_property_names_that_look_like_publication_fields': sorted(property_clock_fields),
                        'creation_minus_origin_histogram': dict(lags),
                        'max_absolute_same_type_magnitude_change': str(max(changes)) if changes else None,
                        'source_history_counts': dict(counts)}
    note = pilot['sentinel']
    safe_sentinel = {name: value for name, value in note.items() if not isinstance(value, list)}
    passed_history = bool(note['same_key_superseded_version_added'] and note['same_response_identity'])
    qualified = sum(value['maximum_retrospective_disjoint_positive_sham_pairs'] > 0 for value in blocks.values())
    boundary = {
        'protocol': plan['protocol'], 'plan_sha256': source.PIN, 'capture_disposition': pilot['disposition'],
        'sentinel': safe_sentinel, 'blocks': blocks, 'acquisition_receipts': pilot['receipts'],
        'metadata_response_body_bytes': pilot['network_body_bytes'],
        'detail_event_families': len(components), 'coalescing_match_edge_counts': dict(edges),
        'cross_block_family_components_excluded': len(cross_block),
        'blocks_with_matched_retrospective_roles': qualified, 'blocks_with_verified_publication_pairs': 0,
        'superseded_version_access_verified': passed_history, 'strict_public_as_of_benchmark_gate_passed': False,
        'report_text_attachments_or_user_data_endpoints_requested': 0,
        'queries_model_examples_or_evaluation_outcomes_created': 0,
    }
    return boundary


def canary():
    current = {'magnitude': '5.20', 'magnitude-type': 'mww', 'eventtime': 0, 'eventsource': 'us',
               'eventsourcecode': 'fake', 'review-status': 'reviewed', 'latitude': '4.0', 'longitude': '3.0',
               'depth': '8.0', 'magnitude-error': '0.1', 'horizontal-error': None, 'vertical-error': '0'}
    def entry(age, value, status='UPDATE'):
        return {'code': 'fake', 'update_ms': age, 'origin': {**current, 'magnitude': value},
                'origin_property_keys': [], 'product_metadata_keys': [], 'status': status,
                'attachment_manifest_with_modified_time': 0}
    simulated = {'origins': [entry(100, '5.2'), entry(200, '5.20'), entry(300, '5.3'),
                             entry(400, '0.0', 'DELETE'), entry(500, '5.0')]}
    c = Counter()
    a, b, *_ = analyze_event(simulated, c)
    assert a == b == {('mww', 'reviewed', 'lt-hour')}
    assert c['eligible_stable_magnitude_adjacent_pairs'] == c['eligible_changed_magnitude_adjacent_pairs'] == 1
    assert c['adjacencies_touching_delete'] == 2
    assert capacity({0:[a,b], 1:[a,b], 2:[a,b]}) == (3,1)
    assert capacity({0:[a,b], 1:[a,set()], 2:[set(),b], 3:[a,set()]}) == (5,2)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('capture', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    canary()
    protocol = (source.HERE / 'protocol.json').read_bytes()
    assert source.sha(protocol) == source.PIN
    raw = args.capture.read_bytes()
    audit = summarize(json.loads(protocol), json.loads(raw))
    audit['typed_projection_sha256'] = source.sha(raw)
    audit['analyzer_sha256'] = source.sha(Path(__file__).read_bytes())
    audit['generated_numeric_decimal_and_exact_matching_fixture_passed'] = True
    source.write(args.out, audit)
    print('Verified typed public-origin metadata and wrote aggregate counts.')
