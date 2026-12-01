"""Check the sealed MDN source-only alias receipt without publisher files."""
from hashlib import sha256
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[2]
RESULTS = ROOT / 'results/general_benchmarks_evidence_loss'
PLAN_SHA = 'b02204008ad57d4b8b6ee9671c87a313fc17140cb0a8f9019df8ea9d03d9c246'
RESULT_SHA = 'bb53b67bc901196ce87985c995fe5aeff5e7d9ad598ae637e4c700a60be94b9a'
COUNTS = {'explicit_alternative_name': (189, 8), 'explicit_or_prefix': (209, 13)}


def read(path, expected):
    payload = path.read_bytes()
    assert sha256(payload).hexdigest() == expected, path.name
    return payload


def verify():
    plan = json.loads(read(PACKAGE / 'plan.json', PLAN_SHA))
    outcome = json.loads(read(RESULTS / 'ld-bcd-development-alias-source.json', RESULT_SHA))
    read(PACKAGE / 'source_capacity.py', outcome['audit_code_sha256'])
    read(RESULTS / 'ld-bcd-revision-expansion-plan.json', plan['archive_plan_sha256'])
    source = PACKAGE.parent / 'bcd_revision_expansion'
    read(source / 'basic_qualification.py', plan['existing_package_integrity_parser_sha256'])
    read(source / 'metadata_qualification.py', plan['existing_metadata_grouping_sha256'])
    assert outcome['plan_sha256'] == PLAN_SHA and outcome['development_only_packages_verified'] == plan['development_release_count'] == 32
    assert outcome['adjacent_publication_blocks'] == 31 and outcome['no_transfer_bytes_and_no_heldout_sources_opened']
    for lane, (changes, blocks) in COUNTS.items():
        data = outcome['source_capacity_bounds'][lane]
        counts = data['per_adjacent_block']
        assert len(counts) == 31
        assert sum(row['alias_statement_set_changes'] for row in counts) == changes
        assert sum(bool(row['alias_statement_set_changes']) for row in counts) == blocks
        for row in counts:
            assert row['changed_alias_rows_with_two_distinct_corrected_families'] == 0
            assert row['literal_owner_set_singleton_pair_changes'] == 0
            assert row['literal_owner_set_singleton_pair_changes_fixed_role_paths'] == 0
            assert row['optimistic_per_edge_family_ceiling'] == 0
        assert data['across_development']['independent_cue_and_family_upper_bound'] == 0
        assert data['highest_optimistic_upper_bound_across_any_capture_disjoint_pair'] == 0
        assert data['largest_optimistic_per_block_minimum_across_disjoint_pairs'] == 0
        assert data['source_capacity_proven_insufficient']
    print('MDN alias-source scope, integrity pins and zero family-capacity decision verified.')


if __name__ == '__main__':
    verify()
