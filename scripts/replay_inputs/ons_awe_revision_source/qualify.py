"""Derive the fixed E178 chronology and series-admission disposition from captured metadata."""
from argparse import ArgumentParser
from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
PINS = {
    'initial': 'eab54b4baf86392c62ba60cb1c6b980b6184c981f7918dcb9fc64566ebd7e3e3',
    'completion': '9e42f70116a244a4966faaf5c75eafbc2d9dfdbe6c67c4859f69720ebd409346',
}
TITLE = re.compile(r'^AWE:\s*(.+?)\s+Level\s*\(£\):\s*(?:Non[- ]Seasonally Adjusted|NSA)\s+Total Pay(.*)$', re.I)

# Generic dimensions/aggregates excluded from the title-level sensitivity.
# A narrower ambiguous alias remains a single family in the optimistic capacity bound.
NO_INDUSTRY_FAMILY = {
    'services', 'manufacturing', 'whole economy', 'distribution, hotels and restaurants',
    'finance and business services', 'public sector', 'private sector', 'private sector services',
    'public sector excluding financial services', 'public sector education', 'public sector public administration',
    'public sector arts, entertainment and recreation', 'public sector health & social work',
}


def read_pinned(path, sha):
    payload = path.read_bytes()
    assert sha256(payload).hexdigest() == sha
    return json.loads(payload)


def num_months(d):
    year, month = map(int, d.split('-'))
    return 12 * year + month


def chronology(source, cfg):
    clocks = {}
    for phase, rows in source['scoped_chronology'].items():
        phase_plan = cfg['panels'][phase]
        pairs = [phase_plan['predecessor'], *phase_plan['births'], phase_plan['closing_successor']]
        assert len(pairs) == len(rows) == 7
        ref_census = 0
        dated_clock_census = 0
        archive_clock_census = Counter()
        native_census = 0
        full_links = 0
        output = []
        for j, row in enumerate(rows):
            day, expected_ref = pairs[j]
            assert (day, expected_ref) == (row['publication_date'], row['expected_reference_month'])
            if j > 0:
                assert num_months(expected_ref) == num_months(pairs[j-1][1]) + 1
            verdict = {'issue_day': day, 'expected_latest_provisional_month': expected_ref,
                       'publisher_local': row['local'], 'on_clock_utc': row['utc']}
            for name, binding in row['archive_boundary'].items():
                if binding and binding['clock'] == cfg['scheduled_wall_time']:
                    archive_clock_census[name] += 1
            general = row['issue_metadata']['general_release']
            article = row['issue_metadata']['awe_bulletin']
            dated_clock_census += bool(general)
            ref_census += bool(article and article['latest_reference_month'] == expected_ref)
            verdict['dated_release_clock_corrobated'] = bool(general)
            verdict['reference_month_extracted_from_dated_heading'] = article['latest_reference_month'] if article else None
            verdict['native_closed_EMP_version_bound'] = bool(row.get(
                'archive_native_version_born_at_this_boundary', {}).get('emp'))
            native_census += verdict['native_closed_EMP_version_bound'] and (0 < j < 6)
            if j + 1 < len(rows) and general and article:
                next_day = pairs[j+1][0]
                full_links += (general['prospective_successor_day'] == article['declared_successor_day'] == next_day)
            output.append(verdict)
        clocks[phase] = {
            'planned_boundaries_including_predecessor_and_closing_successor': len(rows),
            'archive_scheduled_0700_by_source': dict(archive_clock_census),
            'independent_dated_release_clock_count': dated_clock_census,
            'dated_bulletin_reference_heading_match_count': ref_census,
            'declared_next_date_matching_two_dated_sources_count': full_links,
            'complete_closed_native_EMP_version_identities_bound': native_census,
            'clock_rows': output,
        }
    return clocks


def qualify(initial, final, cfg):
    assert initial['native_observation_routes_opened'] == final['native_observation_routes_opened'] == 0
    assert final['prior_capture_sha256'] == PINS['initial']
    assert final['prior_requests'] == initial['transport_request_count'] == 40
    assert final['total_requests'] == cfg['maximum_metadata_requests'] == 42
    assert final['total_bytes'] <= cfg['total_metadata_byte_cap']
    all_rows = final['search_projected_titles']
    assert len(all_rows) == len({x['cdid'] for x in all_rows}) == final['search_advertised_count'] == 458
    assert all(r['dataset_id'] == 'EMP' and r['type'] == 'timeseries' for r in all_rows)
    arrears = Counter()
    including_families = Counter()
    excluding_families = Counter()
    conflict = Counter()
    for r in all_rows:
        text = ' '.join(r['title'].split())
        found = TITLE.fullmatch(text)
        if found is None:
            continue
        category = found[2].strip().casefold() or 'silent'
        family = found[1].casefold()
        assert category in ('including arrears', 'excluding arrears', 'silent')
        arrears[category] += 1
        if category == 'including arrears':
            if family in NO_INDUSTRY_FAMILY:
                conflict['aggregate_or_ownership'] += 1
            else:
                including_families[family] += 1
        if category == 'excluding arrears' and family not in NO_INDUSTRY_FAMILY:
            excluding_families[family] += 1
    assert len(including_families) < cfg['minimum_same_type_cdids_per_phase'] * 2
    equal = len(including_families) // 2
    n_primary = cfg['primary_candidate_birth_count']
    upper = equal * n_primary
    floor = cfg['future_floor_per_class_per_phase'] * 2
    assert upper < floor
    clocks = chronology(initial, cfg)
    correction = [entry for row in initial['scoped_chronology']['development'] for entry in
                  row.get('window_non_scheduled_archive_rows', {}).get('emp', [])]
    assert len(correction) == 1 and correction[0]['date'] == '2023-09-12' and correction[0]['clock'] == '11:15'
    assert correction[0]['reason'].startswith('Correction') and 'July 2020' in correction[0]['reason']
    assert 'exact-archive-links' in final['errors']
    return {
        'study': cfg['study'], 'native_observation_file_or_endpoint_requests': 0,
        'hpg_gpu_work': 0, 'fit_or_native_model_scores': 0, 'native_rows_admitted': 0,
        'combined_successful_and_attempted_metadata_transport_requests': final['total_requests'],
        'metadata_transport_body_bytes': final['total_bytes'], 'metadata_transport_declared_hard_limit_bytes': cfg['total_metadata_byte_cap'],
        'official_current_search_api': {
            'single_response_advertised_count': final['search_advertised_count'],
            'single_response_distinct_EMP_CDIDs': len(all_rows),
            'initial_pagination_distinct_CDIDs': [len({x['cdid'] for x in q['metadata_candidates']}) for q in initial['index_metadata']],
            'initial_two_query_union_distinct_CDIDs': len({x['cdid'] for q in initial['index_metadata'] for x in q['metadata_candidates']}),
            'nominal_NSA_GBP_total_pay_level_titles_explicit_excluding_arrears': arrears['excluding arrears'],
            'nominal_NSA_GBP_total_pay_level_titles_explicit_including_arrears': arrears['including arrears'],
            'nominal_NSA_GBP_total_pay_level_titles_undefined_arrears': arrears['silent'],
            'tier': 'current publisher index metadata. Dated native archive knowledge remains separate.',
        },
        'chronology': clocks,
        'documented_development_intraday_correction': {'issue_day': correction[0]['date'], 'local_time': correction[0]['clock'],
            'one_prior_reference_month_only': '2020-07', 'locked_reference_months_affected': 0},
        'registered_metadata_roster': {'qualified_industry_families_at_required_type': len(excluding_families),
            'minimum_per_phase': cfg['minimum_same_type_cdids_per_phase'],
            'preferred_per_phase': cfg['preferred_same_type_cdids_per_phase'], 'passes': False},
        'descriptive_including_arrears_same_type_upper_bound': {'explicit_including_arrears_titles': arrears['including arrears'],
            'aggregate_or_ownership_titles_excluded': conflict['aggregate_or_ownership'],
            'same_family_duplicate_groups': sum(n > 1 for n in including_families.values()),
            'strict_unambiguous_title_families': sum(n == 1 for n in including_families.values()),
            'optimistic_family_capacity_after_collapsing_aliases': len(including_families),
            'optimistic_equal_disjoint_roster_per_phase': equal, 'optimistic_primary_cases_per_phase': upper,
            'combined_stable_and_revised_floor_per_phase': floor,
            'passes_before_reading_any_earnings_values': False},
        'retried_emp_html_archive_bytes_match': False,
        'disposition': 'no native body acquisition. Registered title and archival custody gates unmet.',
        'inputs_sha256': PINS,
    }


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for name in ('initial', 'completion', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads((ROOT / 'metadata-plan.json').read_bytes())
    summary = qualify(read_pinned(args.initial, PINS['initial']), read_pinned(args.completion, PINS['completion']), cfg)
    with args.output.open('x') as out:
        json.dump(summary, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')
