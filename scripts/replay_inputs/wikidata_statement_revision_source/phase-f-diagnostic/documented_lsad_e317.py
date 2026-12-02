"""Count the official alphanumeric place-code projection offline."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys


ZIP_PIN = '6e5745b3e1adf7a1e024a988301d484697e2a0f25b3cf10114eef676f09d5c18'
DIAGNOSTIC_PIN = '47c51f885ff9e8c5df164650484282cbbe2f9b29060fcabcbd266f7ea2dc3fb9'
SOURCE_DESIGN = '633682e6c542241d2a7959ea93a1d5ecbf12bf0f054432af0d8e58defd1f1ec9'
PARSER_PIN = '0de71e4200d74b9fb0c0b6f3778faac15642fa964bc0bcbe56767ea1f6f5f766'
AUTHORITY_TABLE = 'https://www2.census.gov/geo/pdfs/reference/LSADCodes.pdf'
# All alphabetic rows whose associated geographic entity includes Incorporated Place.
PUBLISHED_PLACE_TYPES = frozenset(('BL', 'CB', 'CN', 'MB', 'MG', 'UB', 'UC', 'UG'))
# These entries include Consolidated City and omit Incorporated Place. Keep
# them as a separate diagnostic count, outside the proposed eligibility rule.
OTHER_CONSOLIDATED_TYPES = frozenset(('CG', 'MT'))


def read_pinned(path, cap, expected):
    with path.open('rb') as stream:
        content = stream.read(cap + 1)
    if len(content) > cap or sha256(content).hexdigest() != expected:
        raise ValueError('sealed local artifact did not match the permitted projection')
    return content


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--recovery', required=True, type=Path)
    parser.add_argument('--transport', required=True, type=Path)
    args = parser.parse_args()
    recovery = args.recovery.resolve()
    read_pinned(recovery / 'parse_recovery_e317.py', 32_000, PARSER_PIN)
    plan = json.loads(read_pinned(recovery / 'v1-reference/SOURCE_DESIGN_E317.json', 32_000, SOURCE_DESIGN))
    current = json.loads(read_pinned(args.transport / 'diagnostic.safe.json', 16_000, DIAGNOSTIC_PIN))
    blob = read_pinned(args.transport / 'owner-only/census-gazetteer.owner-only.zip', 1_206_088, ZIP_PIN)
    sys.path.insert(0, str(recovery))
    from parse_recovery_e317 import inspect_twice, member_bytes

    frame = plan['frame']
    member = member_bytes(blob, frame, plan['caps']['census_member_max_decoded_bytes'])
    assert sha256(member).hexdigest() == current['member_sha256']
    exact_old = inspect_twice(member, frame)
    for key, value in exact_old.safe.items():
        assert current[key] == value
    candidate = inspect_twice(member, frame, documented_noncohort_lsad=PUBLISHED_PLACE_TYPES)
    sensitivity = inspect_twice(member, frame, documented_noncohort_lsad=PUBLISHED_PLACE_TYPES | OTHER_CONSOLIDATED_TYPES)
    frozen = set(frame['legal_suffix_by_lsad'])
    numeric_before = tuple(row for row in exact_old.projected if row[3] in frozen)
    numeric_after = tuple(row for row in candidate.projected if row[3] in frozen)
    assert numeric_before == numeric_after
    assert numeric_before == tuple(row for row in sensitivity.projected if row[3] in frozen)
    typed_counts = candidate.safe['structurally_wide_row_type_counts']
    authorized = {role: group['documented_out_of_target_exception'] for role, group in typed_counts.items()}
    assert sum(authorized.values()) + candidate.safe['fatal_rows'] == exact_old.safe['fatal_rows']
    print(json.dumps({'study': 'kam-e317-phase-f-documented-lsad-check', 'diagnostic_sha256': DIAGNOSTIC_PIN,
                      'sealed_zip_sha256': ZIP_PIN, 'public_code_table': AUTHORITY_TABLE,
                      'physical_data_rows': candidate.safe['physical_data_rows'],
                      'remaining_row_failures': candidate.safe['fatal_rows'],
                      'separate_sensitivity_remaining_failures_with_other_consolidated_types': sensitivity.safe['fatal_rows'],
                      'documented_out_of_target_count_by_role': authorized,
                      'frozen_eligible_legal_types_equal_as_exact_ordered_rows': True,
                      'frozen_eligible_legal_type_count_across_all_states': len(numeric_before),
                      'published_counts_only': True, 'native_requests': 0, 'roster_admitted': False,
                      'wikidata_requests': 0}, sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
