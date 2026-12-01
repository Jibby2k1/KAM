"""Verify archived USGS aggregate commitments and the frozen-domain capacity ceiling."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PINS = {
    'protocol.json': '1f7d71adc7bcd664d68fbfd7d17dd508b203196f6a114fb3af56e06c71c02399',
    'source_pilot.py': '6afd5fd3de4ab97efc3ea27190fb86b94c1e11aa39f016b0fe68f6c1eaa4915f',
    'transport-repair.json': 'd82d0941aa32d33b1e09c1a38f81b3343c55c043d26b4601f18eb4f0f736a753',
    'capture_repair.py': 'b0784a6a4d0aea754bfefafb49c198ff03c5f7d7b8b9007d4698ab6231e42ad2',
    'analyze_pilot.py': '428cc70bd9e3b33ce95d2175583ddcc14d7c53c3894b0dad0571b1e6d86d6902',
    'original-aggregate.json': '360a604d4f4bda00d3f1b73f2681329ce5081a9a5e2d44a5519db4feb98e1683',
}
RESULT_PATH = REPO / 'results/general_benchmarks_evidence_loss/ld12-usgs-origin-revision-source.json'
AGGREGATE_PIN = '1a9cfeff0a686b143f7fb876b4b73b8915a9d1f5810f59524a8e82e8a411d0b3'


def load(path, pin):
    body = path.read_bytes()
    assert sha256(body).hexdigest() == pin
    return json.loads(body)


def verify():
    for path, pin in PINS.items():
        assert sha256((HERE / path).read_bytes()).hexdigest() == pin, path
    old = load(HERE / 'original-aggregate.json', PINS['original-aggregate.json'])
    p = load(HERE / 'protocol.json', PINS['protocol.json'])
    fix = load(HERE / 'transport-repair.json', PINS['transport-repair.json'])
    new = load(RESULT_PATH, AGGREGATE_PIN)
    assert old['plan_sha256'] == new['plan_sha256'] == fix['original_protocol_sha256'] == PINS['protocol.json']
    assert new['analyzer_sha256'] == old['analyzer_sha256'] == PINS['analyze_pilot.py']
    assert fix['original_source_program_sha256'] == PINS['source_pilot.py']
    assert fix['maximum_total_response_bytes_unchanged'] == p['requests']['maximum_total_response_bytes']
    assert old['capture_disposition'] == 'sentinel-historical-version-gate-unverified'
    assert old['blocks'] == {} and len(old['acquisition_receipts']) == 2
    assert old['acquisition_receipts'][1]['body_bytes'] == fix['old_sentinel_maximum_bytes']
    assert old['acquisition_receipts'][1]['error'] == 'body-size-cap'
    assert new['superseded_version_access_verified']
    assert new['capture_disposition'] == 'creation-order-only'
    assert new['sentinel']['exact_current_origin_versions'] == 1
    assert new['sentinel']['exact_all_origin_versions'] == 5
    assert new['sentinel']['same_key_superseded_version_added'] == 4
    assert not new['sentinel']['first_public_visibility_clock_verified']
    assert len(new['acquisition_receipts']) == 19
    assert sum(item['body_bytes'] for item in new['acquisition_receipts']) == new['metadata_response_body_bytes'] == 2125032
    assert new['metadata_response_body_bytes'] <= p['requests']['maximum_total_response_bytes']
    cap_misses = [item for item in new['acquisition_receipts'] if item.get('error') == 'body-size-cap']
    assert len(cap_misses) == 3
    assert all(item['slot'].startswith('california-nevada-2025-04-event-') for item in cap_misses)
    assert all(item['body_bytes'] == p['requests']['maximum_event_details_bytes'] for item in cap_misses)
    assert {block['name'] for block in p['blocks']} == set(new['blocks'])
    counts = Counter()
    delay = Counter()
    matched = upper = 0
    discovered = details = 0
    for name, block in new['blocks'].items():
        assert block['discovered_events'] <= p['discovery']['limit']
        counts.update(block['source_history_counts'])
        delay.update(block['creation_minus_origin_histogram'])
        pairs = block['maximum_retrospective_disjoint_positive_sham_pairs']
        matched += pairs > 0
        discovered += block['discovered_events']
        details += block['detail_events_available']
        missing = block['discovered_events'] > block['detail_events_available']
        upper += pairs > 0 or (missing and block['discovered_events'] >= 2)
        assert block['maximum_exact_public_as_of_pairs'] == 0
        assert not block['latest_body_product_fields_that_look_like_publication_fields']
        assert not block['latest_body_origin_property_names_that_look_like_publication_fields']
    assert (discovered, details, new['detail_event_families']) == (13, 10, 9)
    assert new['coalescing_match_edge_counts'] == {'time-space-neighbor': 1}
    assert counts['exact_us_origin_version_rows'] == sum(delay.values()) == 31
    assert counts['eligible_changed_magnitude_adjacent_pairs'] == 2
    assert counts['eligible_stable_magnitude_adjacent_pairs'] == 19
    assert counts['adjacent_same_key_version_pairs'] == 21
    assert counts['other_typed_coordinate_depth_or_eventtime_change_pairs'] == 11
    assert matched == new['blocks_with_matched_retrospective_roles'] == 1
    assert upper == 2 and not new['strict_public_as_of_benchmark_gate_passed']
    assert new['blocks_with_verified_publication_pairs'] == 0
    assert new['queries_model_examples_or_evaluation_outcomes_created'] == 0
    assert new['report_text_attachments_or_user_data_endpoints_requested'] == 0
    print('Verified both capture receipts, the 2/4 optimistic matching ceiling, and the missing-publication stop.')


if __name__ == '__main__':
    verify()
