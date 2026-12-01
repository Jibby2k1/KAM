"""Verify the locked BLS metadata stop and Federal Reserve date/clock arithmetic offline."""
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def digest(name):
    return sha256((ROOT / name).read_bytes()).hexdigest()


def utc(day, wall, tz):
    local = datetime.fromisoformat(f'{day}T{wall}').replace(tzinfo=ZoneInfo(tz))
    return local.astimezone(timezone.utc).isoformat(timespec='minutes')


def verify():
    plan = read('metadata-plan.json')
    data = read('metadata-projection.json')
    facts = read('publisher-excerpt-facts.json')
    extra = read('documented-route-extension.json')
    expected = {**plan['licensed_routes'], **extra['urls']}
    routes = data['routes']
    assert len(routes) == len({r['url'] for r in routes}) == 8
    assert all(r['status'] == 403 and r['opened'] is True and r['body_bytes'] == 0 for r in routes)
    assert all(expected[r['key']] == r['url'] for r in routes)
    forbidden = expected['restricted_native_archive_href_already_403']
    assert all(r['url'] != forbidden for r in routes)
    assert (data['numeric_vintage_observation_requests'] == data['prior_restricted_archive_rerequests'] ==
            data['acquired_raw_payload_bytes'] == 0)
    assert data['projection'] == {}
    assert facts['bls_source_vintage_type']['only_official_advertised_industry_bundle_relevant_to_scope'] == forbidden
    assert not facts['bls_source_vintage_type']['distinct_per_industry_direct_href_found']
    observed_schedule = {r['target_reference_month']: r for r in facts['bls_schedule_positive_matches']}
    confirmed, expected_dates = [], []
    examples = facts['bls_exact_three_digit_metadata_examples']
    assert len(set(examples)) == len(examples) and all(len(c) == 3 and c.isascii() and c.isdigit() for c in examples)
    for phase, chain in plan['target_month_birth_chains'].items():
        paired = [chain['predecessor']] + chain['publication_chain']
        assert len(paired) == 6
        for j, (ref, released) in enumerate(paired):
            date.fromisoformat(released)
            evidence = observed_schedule.get(ref)
            if evidence:
                assert evidence['date'] == released and evidence['wall'] == plan['clock_wall']
                confirmed.append(ref)
            if j < len(paired) - 1:
                assert released < paired[j + 1][1]
                old_i = 12 * int(ref[:4]) + int(ref[-2:])
                new = paired[j + 1][0]
                new_i = 12 * int(new[:4]) + int(new[-2:])
                assert new_i == old_i + 1
            expected_dates.append({'phase':phase,'reference_month':ref,'registered_expected_issue_date': released,
                                   'registered_expected_utc': utc(released,plan['clock_wall'],plan['zone']),
                                   'available_excerpt_exact_schedule': bool(evidence),
                                   'archived_publisher_and_exact_clock_pair_bound': False})
    assert len(confirmed) == 4
    fed = facts['federal_reserve_candidate']
    alternatives = {phase:[utc(day,fed['wall_time'],fed['timezone']) for day in dates]
                    for phase,dates in fed['dates_documented_independently_by_release_archive_and_historical_calendar'].items()}
    assert fed['annual_revision_rows_in_candidate_span'] == fed['observations_opened'] == 0
    assert all(len(v) == 5 and all(t.endswith('T13:15+00:00') for t in v) for v in alternatives.values())
    return {'study':plan['study'],'direct_metadata_requests':len(routes),'http_403_direct_metadata_responses':len(routes),
            'direct_metadata_payload_bytes':0,'restricted_archive_requests_this_study':0,'vintage_observations_opened':0,
            'hpg_jobs':0,'official_separate_historical_NSA_three_digit_route_discovered':False,
            'full_ce_three_digit_dictionary_bound':False,'official_dictionary_examples_exact_three_digit_count':len(examples),
            'historically_admitted_NSA_three_digit_industry_count':0,
            'official_scheduled_bls_clock_agreements_in_available_excerpts':len(confirmed),
            'required_publication_boundaries':len(expected_dates),'complete_BLS_chronologies_admitted':0,
            'bls_prespecified_dates':expected_dates,'fed_g17_alternative_publisher_issue_clocks':alternatives,
            'fed_g17_alternative_detailed_roster_unqualified':True,
            'disposition':'BLS source gate remains closed; no vintages or benchmark outcomes captured.',
            'source_metadata_raw_projection_sha256':digest('metadata-projection.json'),
            'publisher_excerpt_facts_sha256':digest('publisher-excerpt-facts.json')}


if __name__ == '__main__':
    print(json.dumps(verify(),sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False))
