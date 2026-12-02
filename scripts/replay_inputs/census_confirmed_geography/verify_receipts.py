from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def pinned(path, expected):
    raw = (ROOT / path).read_bytes()
    assert sha256(raw).hexdigest() == expected
    return json.loads(raw)


if __name__ == '__main__':
    acquisition_pin = '817184980e81beb674713ca478867745a6b054ea80595bc8824ac9697302df31'
    data = pinned('aggregate.safe.json', 'd8bc3fcc1a9f728b32e7919fe153424da2e200c1644bd3ce2f6f92f3ceb2bb46')
    acquisition = pinned('transport.safe.json', acquisition_pin)
    assert data['transport_receipt_sha256'] == acquisition_pin
    assert data['confirmation_sha256'] == data['source_sha256_expected'] == acquisition['confirmation_sha256']
    assert data['rows'] == 31909 and data['outside_numeric_type_rows'] == 7
    assert data['eligible_numeric_type_rows_before_stripes_and_suffix'] == 18271
    assert data['excluded_shared_name_components'] == 380 and not data['mapping_authorized_by_this_receipt']
    assert data['two_native_responses_byte_equal'] and data['independent_projection_passed']
    assert data['independent_ranking_passed'] and data['roster_admitted'] and not acquisition['roster_admitted']
    assert set(data['cohorts']) == {'development', 'confirmation'}
    for counts in data['cohorts'].values():
        assert counts['admitted_primary_components'] == counts['admitted_homonym_components'] + counts['admitted_singleton_components'] == 10
        assert 2 * counts['admitted_homonym_components'] + counts['admitted_singleton_components'] == counts['admitted_rows'] == 16
        assert sum(counts['admitted_rows_by_state'].values()) == counts['admitted_rows']
    for row in (data, acquisition):
        assert row['new_get_attempts'] == 1 and row['new_head_attempts'] == row['wikidata_requests'] == 0
        assert row['declared_bytes'] == row['observed_body_bytes'] == 1206088
        assert row['population_values_read'] == 0 and not row['record_ids_or_text_emitted']
    print('Verified both Census transport and geography-only 16+16 aggregate receipts.')
