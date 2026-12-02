"""Offline G.17 archive qualification. Export aggregate counts and digest commitments."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from email.utils import parsedate_to_datetime
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PHASES = ('development', 'held')
NATIVE = re.compile(r'https://www\.federalreserve\.gov/releases/g17/\d{8}/ipdisk/ip_sa\.txt')
DISPLAY_CODE = r'[A-Z][A-Z0-9@]+'
FIXED_SCALE = re.compile(r'([+-]?)([0-9]+)\.([0-9]{4})')
NATIVE_NAICS = re.compile(r'\bNAICS=([0-9]{4})\b')
NATIVE_HEADER = re.compile(r'^"([A-Z][A-Z0-9@]+):\s+(.*?)"\s*$')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + '\n').encode()


def read(path, pin=None):
    raw = path.read_bytes()
    require(pin is None or digest(raw) == pin, 'input digest mismatch: ' + path.name)
    return json.loads(raw)


def seal(path, obj):
    with path.open('xb') as stream:
        stream.write(encode(obj))


def words(text):
    return ' '.join(re.findall('[a-z0-9]+', text.casefold()))


def metadata_schema(doc):
    require('Group and Series' in doc and 'Value added in 2017' in doc, 'industry schema headers missing')
    candidates = defaultdict(list)
    for line in doc.splitlines():
        cells = re.split(r'[ \t]{2,}', line.lstrip(), maxsplit=3)
        if len(cells) < 4:
            continue
        name, code, naics = cells[:3]
        if re.fullmatch(DISPLAY_CODE, code) and re.fullmatch('[0-9]{4}', naics):
            candidates[naics].append((' '.join(name.split()), code))
    exact = {(naics, *rows[0]) for naics, rows in candidates.items() if len(rows) == 1}
    require(len(exact) == len({row[2] for row in exact}), 'industry metadata code is ambiguous')
    return exact


def rank(plan, *parts):
    return digest('\x1f'.join([plan['hash_domain'], *parts]).encode())


def choose_fresh(common, old_roster, plan):
    used_exact = {r['documented_ip_code'] for rows in old_roster.values() for r in rows}
    previous_parents = {p: {r['naics'][:3] for r in old_roster[p]} for p in PHASES}
    remaining = defaultdict(list)
    for naics, title, code in common:
        if code not in used_exact:
            remaining[naics[:3]].append((naics, title, code))

    def rank_row(item):
        return rank(plan, 'child', item[0], item[2]), item[2]

    limit = plan['maximum_child_series_per_parent']
    n = plan['series_per_phase']
    capped = {p: sorted(rows, key=rank_row)[:limit] for p, rows in remaining.items()}
    free = sorted(set(capped) - set.union(*previous_parents.values()), key=lambda p: (rank(plan, 'parent', p), p))
    feasible = []
    for roles in product(PHASES, repeat=len(free)):
        assignment = dict(zip(free, roles, strict=True))
        grouped = {phase: [row for p, rows in capped.items()
                           if p in previous_parents[phase] or assignment.get(p) == phase for row in rows]
                   for phase in PHASES}
        if all(len(rows) >= n for rows in grouped.values()):
            order = rank(plan, 'partition', *[p + '=' + assignment[p] for p in free]), roles
            feasible.append((order, grouped))
    require(feasible, 'unused exact codes cannot furnish the locked family-disjoint roster')
    chosen = min(feasible, key=lambda item: item[0])[1]
    selection = {phase: [{'naics': ncs, 'title': title, 'code': code}
                         for ncs, title, code in sorted(rows, key=rank_row)[:n]]
                 for phase, rows in chosen.items()}
    parents = {p: {row['naics'][:3] for row in rows} for p, rows in selection.items()}
    selected_codes = {row['code'] for rows in selection.values() for row in rows}
    require(len(selected_codes) == 2*n and used_exact.isdisjoint(selected_codes), 'prior or cross-phase code collision')
    require(parents['development'].isdisjoint(parents['held']) and
            all(parents[p].isdisjoint(previous_parents[other]) for p, other in (PHASES, PHASES[::-1])),
            'parent groups cross phases')
    return selection, {
        'common_exact_schema_codes': len(common), 'prior_exact_codes_excluded': len(used_exact),
        'remaining_exact_codes': sum(len(rows) for rows in remaining.values()), 'remaining_parents': len(remaining),
        'capped_remaining_series_capacity': sum(map(len, capped.values())),
        'selected_industries_per_phase': {p: len(rows) for p, rows in selection.items()},
        'selected_parents_per_phase': {p: len(ps) for p, ps in parents.items()},
        'retained_prior_same_phase_parent_counts': {p: len(parents[p] & previous_parents[p]) for p in PHASES},
        'shared_exact_codes_with_prior_study': 0, 'shared_current_phase_parent_count': 0,
        'prior_parent_moves_across_phases': 0,
    }


def archived_object(archive, name, suffix):
    candidates = [Path(f'native-validation-v{version}') / 'native-private' / (name + suffix)
                  for version in (1, 2, 3)]
    paths = [path for path in candidates if (archive / path).is_file()]
    require(len(paths) == 1, 'expected exactly one archived source object')
    return paths[0]


def verify_raw(archive, obj):
    raw = (archive / obj['relative_path']).read_bytes()
    require(len(raw) == obj['bytes'] and digest(raw) == obj['body_sha256'], 'archival body commitment mismatch')
    return raw


def freeze_intake(archive, plan):
    upstream = {key: read(archive / key, pin) for key, pin in plan['upstream'].items()}
    meta = upstream['captured-metadata-v2/receipt.json']
    first = upstream['locked-metadata-v1/preexecution-metadata-seal.json']
    intake = upstream['narrow-native-intake-v1/native-intake-seal.json']
    scored = upstream['native-validation-v3/source-validation.json']
    old_roster = upstream['locked-metadata-v1/fixed-industry-roster.json']
    require(scored['exact_type_and_whole_component_gate_passed'] is False and not scored['errors']
            and scored['two_exact_readers_assessed_editions'] == 10 and intake['sealed_native_readiness'],
            'expected authenticated E187 evidence and negative class gate')
    require(first['fixed_roster_sha256'] == intake['fixed_roster_sha256'] == scored['fixed_roster_sha256']
            == plan['upstream']['locked-metadata-v1/fixed-industry-roster.json'], 'E187 roster lineage mismatch')
    require(scored['archive_native_readiness_sha256'] == plan['upstream']['narrow-native-intake-v1/native-intake-seal.json'],
            'E187 source custody lineage mismatch')
    source_rows = {r['object']: r for r in scored['native_transport']}
    require(len(source_rows) == len(scored['native_transport']) == 12, 'unexpected native transport object roster')
    schemas = []
    for day, row in sorted(meta['dated_documentation'].items()):
        path = archive / 'captured-metadata-v2' / (day + '-series-metadata.txt')
        raw = path.read_bytes()
        require(digest(raw) == row['detailed_industry_schema_sha256'], 'dated dictionary digest mismatch')
        schemas.append(metadata_schema(raw.decode('utf-8')))
    common = set.intersection(*schemas)
    require(len(schemas) == 10 and len(common) == 74 and set.union(*schemas) == common,
            'actual source metadata differs from the universe used for capacity')
    roster, census = choose_fresh(common, old_roster, plan)
    editions = {}
    heading_verification = {}
    archive_headers = {}
    for phase in PHASES:
        heading = scored['publisher_unit_checks'][phase]
        require(heading['published_seasonally_adjusted_base_2017_equals_100'] and heading['expected_issue_date_confirmed']
                and heading['explicit_unique_preliminary_month_heading'] == ['april']
                and heading['heading_only_table_observations_extracted'] == 0, 'locked explicit unit attestations missing')
        heading_name = phase + '-unit-heading'
        row = source_rows[heading_name]
        heading_path = archived_object(archive, heading_name, '.html')
        heading_verification[phase] = {'relative_path': str(heading_path), 'bytes': row['bytes_read'],
                                       'body_sha256': row['body_sha256']}
        verify_raw(archive, heading_verification[phase])
        dates = sorted((row for row in intake['narrow_sa_data_routes'].values() if row['phase'] == phase),
                       key=lambda r: r['cutoff_reference_month'])
        require(len(dates) == 5 and [x['cutoff_reference_month'][-2:] for x in dates] == ['04','05','06','07','08'],
                'issue coverage changed')
        editions[phase] = []
        comparable = []
        for route in dates[:plan['current_reference_count_per_phase']+1]:
            day, ref = route['issue_day'], route['cutoff_reference_month']
            observation = source_rows[day]
            require(route['pinned_url'] == observation['url'] and NATIVE.fullmatch(observation['url'])
                    and date_url_match(day, observation['url']) and observation['kind'] == 'SA-observation'
                    and observation['status'] == 200, 'SA publisher-route binding mismatch')
            heads = route['expected_headers']
            last_delta = (parsedate_to_datetime(heads['last-modified']) - datetime.fromisoformat(route['issue_utc'])).total_seconds()
            require(re.fullmatch(r'"[^"\r\n]+"', heads['etag']) and 0 <= last_delta < 60
                    and int(heads['content-length']) == observation['bytes_read'], 'source ETag, clock or length mismatch')
            edition = {'relative_path': str(archived_object(archive, day, '.txt')), 'day': day,
                       'reference_month': ref, 'release_utc': route['issue_utc'], 'url': observation['url'],
                       'strong_etag': heads['etag'], 'origin_last_modified_seconds_after_release': int(last_delta),
                       'bytes': observation['bytes_read'], 'body_sha256': observation['body_sha256']}
            raw = verify_raw(archive, edition)
            header_map = native_headings(raw, {row['code'] for row in roster[phase]})
            validate_headers(roster[phase], header_map)
            comparable.append(header_map)
            editions[phase].append(edition)
        require(all(h == comparable[0] for h in comparable), 'native industry heading changed over measured editions')
        archive_headers[phase] = {
            'exact_naics_header_matches': sum(len(h) for h in comparable),
            'documentary_title_substring_mismatch_series': sum(words(r['title']) not in words(comparable[0][r['code']])
                                                              for r in roster[phase]),
            'native_headings_commitment': digest(encode(comparable[0])),
            'stable_native_header_identity_per_series': True,
        }
    require(len({x['strong_etag'] for xs in editions.values() for x in xs}) == 8,
            'distinct release custody identity is missing')
    return {'plan_sha256': digest((HERE/'design.json').read_bytes()),
            'runner_sha256': digest(Path(__file__).read_bytes()), 'protocol_sha256': digest((HERE/'PROTOCOL.md').read_bytes()),
            'upstream_receipts_sha256': plan['upstream'], 'exact_private_roster': roster,
            'exact_private_roster_sha256': digest(encode(roster)), 'source_counts': census,
            'edition_custody': editions, 'heading_custody': heading_verification, 'archive_header_checks': archive_headers,
            'fixture_counts': fixture(), 'native_observation_slots_decoded_at_lock': 0, 'network_calls': 0}


def date_url_match(day, url):
    return '/' + day.replace('-', '') + '/ipdisk/ip_sa.txt' in url


def month_coordinates(ref):
    year, month = ref.split('-')
    return int(year), int(month)


def earlier_year(ref, months):
    year, month = month_coordinates(ref)
    require(months == 12, 'mature older-year lock changed')
    return f'{year-1:04d}-{month:02d}'


def selected_slots(edition, requested_refs):
    end_year, end_month = month_coordinates(edition['reference_month'])
    result = defaultdict(dict)
    for ref in requested_refs:
        year, month = month_coordinates(ref)
        require((year, month) <= (end_year, end_month), 'requested reference is future to edition')
        result[str(year)][month] = end_month if year == end_year else 12
    return result


def decimal_lexeme(token):
    if token.casefold() in {'', 'na', 'n.a.', '.', '--'}:
        return None
    require(re.fullmatch(r'[+-]?[0-9]+\.[0-9]{4}', token), 'lexical reader saw invalid monthly representation')
    return Decimal(token)


def integer_lexeme(token):
    if token.casefold() in {'', 'na', 'n.a.', '.', '--'}:
        return None
    matched = FIXED_SCALE.fullmatch(token)
    require(matched, 'fixed-column reader saw invalid monthly representation')
    sign, whole, fraction = matched.groups()
    return (-1 if sign == '-' else 1) * (10_000 * int(whole) + int(fraction))


def native_headings(body, codes):
    titles = {}
    for line in body.decode('utf-8-sig').splitlines():
        h = NATIVE_HEADER.fullmatch(line)
        if h and h[1] in codes:
            require(h[1] not in titles, 'duplicate lexical series header')
            titles[h[1]] = h[2]
    return titles


def validate_headers(roster, titles):
    require({r['code'] for r in roster} == set(titles), 'native title code coverage differs from dated catalog')
    for row in roster:
        title = titles[row['code']]
        normalized = words(title)
        claims = set(re.findall(r'\b(20\d{2})\s*=\s*100\b', title))
        require(NATIVE_NAICS.findall(title) == [row['naics']], 'four-digit NAICS of native title differs from dated catalog')
        require(not any(x in normalized for x in ('not seasonally adjusted', 'capacity utilization', 'percent change'))
                and (not claims or claims == {'2017'}), 'typed archive season, level or base descriptor mismatch')


def lex_read(body, codes, slots):
    values, titles = {}, {}
    numeric = re.compile(r'^"([A-Z][A-Z0-9@]+)"\s+(\d{4})\s+(.+)$')
    for line in body.decode('utf-8-sig').splitlines():
        h = NATIVE_HEADER.fullmatch(line)
        if h and h[1] in codes:
            require(h[1] not in titles, 'duplicate lexical series header')
            titles[h[1]] = h[2]
        n = numeric.fullmatch(line)
        if n and n[1] in codes and n[2] in slots:
            code, year, tail = n.groups()
            tokens = tail.split()
            for month, length in slots[year].items():
                key = (code, year, month)
                require(len(tokens) == length and key not in values, 'unexpected lexical year width or duplicate row')
                values[key] = decimal_lexeme(tokens[month-1])
    return titles, values


def fixed_read(body, codes, slots):
    values, titles = {}, {}
    for line in body.decode('utf-8-sig').splitlines():
        if not line.startswith('"'):
            continue
        end = line.find('"', 1)
        part = line[1:end]
        label, sep, desc = part.partition(': ')
        if sep and label in codes:
            require(label not in titles, 'duplicate fixed-width series header')
            titles[label] = desc
        year = line[16:20]
        if part in codes and year in slots:
            require(line[:16].strip() == f'"{part}"' and not line[20:25].strip(), 'bad fixed-width native row layout')
            tail = line[25:]
            for month, length in slots[year].items():
                key = (part, year, month)
                require(10*(length-1) < len(tail) <= 10*length and key not in values,
                        'unexpected fixed-width year width or duplicate row')
                values[key] = integer_lexeme(tail[10*(month-1):10*month].strip())
    return titles, values


def exact_values(body, roster, slots):
    codes = {r['code']: r['title'] for r in roster}
    titles, lexical = lex_read(body, codes, slots)
    titles_b, fixed = fixed_read(body, codes, slots)
    require(titles == titles_b and set(codes) == set(titles), 'documented native series headings missing or disagree')
    validate_headers(roster, titles)
    expected = {(code, year, month) for code in codes for year, months in slots.items() for month in months}
    require(set(lexical) == set(fixed) == expected, 'restricted slot coverage mismatch')
    for k in expected:
        a, b = lexical[k], fixed[k]
        require((a is None and b is None) or (a is not None and b is not None and a.scaleb(4) == b),
                'independent native value readers disagree')
    return lexical, fixed


@dataclass(frozen=True)
class Address:
    series: str
    reference: str
    source: str = 'federal-reserve-g17-ip'
    season: str = 'SA'
    unit: str = '2017=100'


@dataclass(frozen=True)
class Publication:
    release: datetime
    strong_etag: str
    body_sha256: str
    url: str


@dataclass(frozen=True)
class Version:
    address: Address
    publication: Publication
    value: Decimal


class TypedIndex:
    def __init__(self, writes):
        grouped = defaultdict(dict)
        for record in writes:
            clock = record.publication.release
            require(clock not in grouped[record.address], 'duplicate address at a single declared release')
            grouped[record.address][clock] = record
        self.histories = {}
        for address, history in grouped.items():
            moments = sorted(history)
            self.histories[address] = (moments, [history[clock] for clock in moments])

    def lookup(self, address, as_of):
        moments, versions = self.histories.get(address, ((), ()))
        at = bisect_right(moments, as_of)
        return versions[at-1] if at else None


def publisher(edition):
    return Publication(datetime.fromisoformat(edition['release_utc']), edition['strong_etag'],
                       edition['body_sha256'], edition['url'])


def fixture():
    record_id = '"G1234"'.ljust(16)
    doc = ('"G1234: Fictional fabricated industry 2017=100 NAICS=1234"\n'
           + record_id + '2025' + ' '*5
           + ''.join(f'{v:>10}' for v in ['1.2500','-0.0000','+3.0001','2.0000']) + '\n').encode()
    roster = [{'code': 'G1234', 'title': 'Fictional fabricated industry', 'naics': '1234'}]
    values, fixed = exact_values(doc, roster, {'2025': {1:4, 2:4, 3:4}})
    require(len(values) == 3 and sum(fixed.values()) == 42501, 'generated numeric fixture disagreement')
    a = Address('IP.G1234.S', '2025-04')
    old_pub = Publication(datetime.fromisoformat('2025-05-15T13:15:00+00:00'), '"old"', 'a'*64, 'old')
    new_pub = Publication(datetime.fromisoformat('2025-06-17T13:15:00+00:00'), '"new"', 'b'*64, 'new')
    old = Version(a, old_pub, Decimal('7.5000'))
    new = Version(a, new_pub, Decimal('7.5000'))
    wrong_unit = Version(Address(a.series, a.reference, unit='2012=100'), new_pub, Decimal('13.0000'))
    wrong_season = Version(Address(a.series, a.reference, season='NSA'), new_pub, Decimal('15.0000'))
    index = TypedIndex([wrong_unit, new, wrong_season, old])
    checks = [index.lookup(a, new_pub.release-timedelta(seconds=1)) == old,
              index.lookup(a, new_pub.release) == new,
              index.lookup(a, new_pub.release+timedelta(seconds=60)) == new,
              index.lookup(Address(a.series, '2025-05'), new_pub.release) is None,
              index.lookup(wrong_unit.address, new_pub.release) == wrong_unit,
              index.lookup(wrong_season.address, new_pub.release) == wrong_season,
              old.value == new.value and old.publication != new.publication]
    require(all(checks), 'generated typed custody fixture failed')
    try:
        TypedIndex([old, old])
    except ValueError:
        return {'generated_cutoff_key_and_custody_checks': len(checks) + 1, 'generated_exact_reader_cells': len(values)}
    raise ValueError('duplicate generated release address was not rejected')


def summarize(archive, plan, locking):
    result = {}
    decoded = 0
    for phase in PHASES:
        rows = locking['exact_private_roster'][phase]
        editions = locking['edition_custody'][phase]
        histories = range(plan['current_reference_count_per_phase'])
        wanted = defaultdict(set)
        for i in histories:
            ref = editions[i]['reference_month']
            refs = {ref, earlier_year(ref, plan['mature_month_offset'])}
            wanted[i].update(refs)
            wanted[i+1].update(refs)
        sources = []
        for i, edition in enumerate(editions):
            raw = verify_raw(archive, edition)
            sources.append((*exact_values(raw, rows, selected_slots(edition, wanted[i])), publisher(edition)))
            decoded += len(sources[-1][0])
        witnesses = defaultdict(lambda: (set(), set(), set()))
        counts, by_boundary = Counter(), defaultdict(Counter)
        addresses, indexed = set(), []
        possible = []
        for i in histories:
            ref = editions[i]['reference_month']
            for role, point in [('current_first_issue', ref), ('mature_twelve_months_older', earlier_year(ref, plan['mature_month_offset']))]:
                y, m = month_coordinates(point)
                for row in rows:
                    address = Address(f"IP.{row['code']}.S", point)
                    require(address not in addresses, 'a native component entered multiple episode roles')
                    addresses.add(address)
                    key = (row['code'], str(y), m)
                    vals = [source[0][key] for source in sources[i:i+2]]
                    fixed = [source[1][key] for source in sources[i:i+2]]
                    pubs = [source[2] for source in sources[i:i+2]]
                    subtitle = 'missing' if None in vals else 'unchanged' if vals[0] == vals[1] else 'changed'
                    flag = role + '/' + subtitle
                    counts[flag] += 1
                    by_boundary[editions[i+1]['day']][flag] += 1
                    series, parents, dates = witnesses[flag]
                    series.add(address.series)
                    parents.add(row['naics'][:3])
                    dates.add(editions[i+1]['day'])
                    if subtitle != 'missing':
                        for pub, value in zip(pubs, vals, strict=True):
                            indexed.append(Version(address, pub, value))
                        possible.append((address, pubs, fixed, subtitle))
        chronological = TypedIndex(indexed)
        shuffled = TypedIndex(reversed(indexed))
        checks, unchanged_source_advances, unchanged_cutoff_checks = 0, 0, 0
        for address, pubs, fixed, status in possible:
            before, after = pubs
            require(before.release < after.release, 'edition times overlap or invert')
            for offset in plan['query_seconds_relative_to_declared_second_issue']:
                as_of = after.release + timedelta(seconds=offset)
                expected_index = 0 if as_of < after.release else 1
                a = chronological.lookup(address, as_of)
                b = shuffled.lookup(address, as_of)
                # The native oracle uses fixed columns/integer values and direct two-branch edition selection.
                require(a == b and a is not None and a.address == address
                        and a.publication == pubs[expected_index] and a.value.scaleb(4) == fixed[expected_index],
                        'typed state and exact native value/custody oracle disagree')
                checks += 1
                if status == 'unchanged':
                    unchanged_cutoff_checks += 1
            if status == 'unchanged':
                require(before != after, 'same-valued control requires distinct winning release custody')
                unchanged_source_advances += 1
        supports = {flag: {'series': len(series), 'parents': len(parents), 'boundaries': len(dates)}
                    for flag, (series, parents, dates) in witnesses.items()}
        gates = {}
        for flag in ('current_first_issue/changed', 'mature_twelve_months_older/unchanged'):
            w = supports.get(flag, {'series': 0, 'parents': 0, 'boundaries': 0})
            gates[flag] = (counts[flag] >= plan['minimum_cases_per_class_per_phase']
                           and w['series'] >= plan['minimum_series_per_class_per_phase']
                           and w['parents'] >= plan['minimum_parents_per_class_per_phase']
                           and w['boundaries'] >= plan['minimum_boundaries_per_class_per_phase'])
        result[phase] = {'distinct_components': len(addresses), 'counts': dict(counts), 'by_second_issue': dict(by_boundary),
                         'coverage': supports, 'gates': gates, 'passed': all(gates.values()),
                         'typed_value_and_custody_checks': checks, 'typed_custody_mismatches': 0,
                         'unchanged_value_components_with_advanced_custody': unchanged_source_advances,
                         'unchanged_value_cutoff_checks': unchanged_cutoff_checks,
                         'typed_available_write_events': len(indexed)}
    return {'study': plan['study'], 'source_lock_sha256': digest(encode(locking)),
            'exact_roster_commitment': locking['exact_private_roster_sha256'], 'source_counts': locking['source_counts'],
            'decoded_physical_observation_slots': decoded, 'full_native_observations_exported': 0,
            'authenticated_historical_edition_bodies': 8, 'authenticated_historical_heading_bodies': 2,
            'historically_acquired_native_observation_bytes_used': sum(x['bytes'] for xs in locking['edition_custody'].values() for x in xs),
            'origin_last_modified_seconds_after_release_range': [min(x['origin_last_modified_seconds_after_release'] for xs in locking['edition_custody'].values() for x in xs),
                                                                  max(x['origin_last_modified_seconds_after_release'] for xs in locking['edition_custody'].values() for x in xs)],
            'native_cutoffs_scheduled_utc_seconds_offsets': plan['query_seconds_relative_to_declared_second_issue'],
            'native_slots_verified_by_two_readers': True, 'archive_header_checks': locking['archive_header_checks'], 'phases': result,
            'typed_feasibility_gate_passed': all(row['passed'] for row in result.values()),
            'source_values_are_index_points_using_SA_2017_equals_100': True,
            'age_is_confounded_with_required_class': True, 'e187_registered_same_age_gate_remains_failed': True,
            'fixture_counts': locking['fixture_counts'],
            'new_network_transfers': 0, 'model_inputs_or_outputs_created': 0, 'cluster_jobs': 0}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--lock', type=Path)
    parser.add_argument('--lock-pin')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--fixture', action='store_true')
    args = parser.parse_args()
    if args.fixture:
        print(encode(fixture()).decode(), end='')
        return
    require(args.archive and args.lock, 'an archive and lock argument are required')
    plan = read(HERE/'design.json')
    computed = freeze_intake(args.archive, plan)
    if not args.lock_pin:
        require(args.output is None, 'cannot score a fresh lock')
        seal(args.lock, computed)
        print(encode({'lock_sha256': digest(encode(computed)), 'source_counts': computed['source_counts'],
                      'fixture_counts': computed['fixture_counts'], 'archive_header_checks': computed['archive_header_checks'], 'native_slots_decoded': 0}).decode(), end='')
        return
    existing = read(args.lock, args.lock_pin)
    require(encode(existing) == encode(computed), 'input and code fences differ from the locked source plan')
    result = summarize(args.archive, plan, existing)
    if args.output:
        seal(args.output, result)
    else:
        print(encode(result).decode(), end='')


if __name__ == '__main__':
    main()
