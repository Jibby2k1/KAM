"""Count E208 five-digit source capacity from existing sealed Fed archive dictionaries only."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

HERE = Path(__file__).resolve().parent
IDENTIFIER = re.compile(r'[A-Za-z][A-Za-z0-9@]+\Z')
FIVE = re.compile(r'[0-9]{5}\Z')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_json(records):
    return (json.dumps(records, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)+'\n').encode()


def fingerprint(blob):
    return sha256(blob).hexdigest()


def sealed_bytes(path, digest):
    payload = path.read_bytes()
    check(fingerprint(payload) == digest, 'publisher/archive metadata pin changed: '+path.name)
    return payload


def sealed_json(path, digest):
    return json.loads(sealed_bytes(path, digest))


def normalized(text):
    return ' '.join(re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',text).casefold(),flags=re.UNICODE))


def dated_metadata(payload):
    title_header, weight_header = 'Group and Series', 'Value added in 2017'
    text = payload.decode('utf-8-sig')
    check(title_header in text and weight_header in text, 'unexpected publisher metadata columns')
    exact, titles = set(), set()
    for raw in text.splitlines():
        cells = re.split(r'[ \t]{2,}',raw.lstrip(),maxsplit=3)
        if len(cells)<4:
            continue
        display, ip, naics = cells[:3]
        if IDENTIFIER.fullmatch(ip) and re.match(r'[0-9]',naics):
            captions = normalized(display)
            titles.add(captions)
            if FIVE.fullmatch(naics):
                exact.add((naics,ip,' '.join(display.split())))
    check(exact and titles,'no exact five-digit observations metadata found')
    return exact,titles


def acquire_metadata(args, spec):
    source_dir = args.e187/'captured-metadata-v2'
    metadata = sealed_json(source_dir/'receipt.json',spec['fed_metadata_receipt_sha256'])
    old187 = sealed_json(args.e187/'locked-metadata-v1'/'fixed-industry-roster.json',spec['prior_187_industry_roster_sha256'])
    lock194 = sealed_json(args.e194/'intake-private-v2.json',spec['prior_194_private_source_lock_sha256'])
    old194 = lock194['exact_private_roster']
    prior206 = sealed_json(args.e206/'gate-a.json',spec['prior_206_aggregate_sha256'])
    bank206 = sealed_json(args.e206/'private-input'/'g17-metadata-bank.json',spec['prior_206_private_capacity_bank_sha256'])
    check(prior206['gate_a_passed'] is False and prior206['private_bank_sha256']==fingerprint(canonical_json(bank206['assigned'])),
          'original E206 stop or source reservations changed')
    reserved_codes = {r['documented_ip_code'].casefold() for xs in old187.values() for r in xs}
    reserved_codes.update(r['code'].casefold() for xs in old194.values() for r in xs)
    reserved_captions = {normalized(r['title']) for study in (old187,old194) for xs in study.values() for r in xs}
    prior_roles = {phase: {r['naics'][:3] for study in (old187,old194) for r in study[phase]} for phase in spec['phases']}
    check(prior_roles['development'].isdisjoint(prior_roles['held']) and len(reserved_codes)==64,
          'existing reservations change the preregistered split')
    old_code_count=len(reserved_codes)
    reserved_codes.update(r['ip'].casefold() for rows in bank206['assigned'].values() for r in rows)
    reserved_captions.update(normalized(r['title']) for rows in bank206['assigned'].values() for r in rows)
    for parent,phase in bank206['phase_by_parent'].items():
        check(all(parent not in ps or other==phase for other,ps in prior_roles.items()), 'earlier family role changed in E206')
        prior_roles[phase].add(parent)
    sources = []
    all_titles = set()
    commits = {}
    for day, row in sorted(metadata['dated_documentation'].items()):
        check(day < '2025-11-24', 'an edition used post-conversion NAICS')
        pin = row['detailed_industry_schema_sha256']
        source = sealed_bytes(source_dir/(day+'-series-metadata.txt'),pin)
        coded, titles = dated_metadata(source)
        sources.append(coded)
        all_titles |= titles
        commits[day] = pin
    check(len(sources)==spec['expected_fed_editions'],'publisher edition coverage changed')
    all_exact = set.union(*sources)
    stable = set.intersection(*sources)
    mappings = defaultdict(set)
    ip_owners = defaultdict(set)
    for naics, ip, title in all_exact:
        mappings[naics].add((ip.casefold(),normalized(title)))
        ip_owners[ip.casefold()].add(naics)
    exclusions = Counter()
    eligible = defaultdict(list)
    for naics, ip, title in sorted(stable):
        if ip.casefold() in reserved_codes or normalized(title) in reserved_captions:
            exclusions['prior_exact_code_or_normalized_title'] += 1
        elif len(mappings[naics])!=1 or len(ip_owners[ip.casefold()])!=1:
            exclusions['multiple_publisher_exact_code_owners_in_archive_union'] += 1
        else:
            eligible[naics[:3]].append({'naics':naics,'ip':ip,'title':title})
    duplicate_titles=Counter(normalized(r['title']) for rows in eligible.values() for r in rows)
    for p,group in eligible.items():
        eligible[p]=[r for r in group if duplicate_titles[normalized(r['title'])]==1]
        exclusions['duplicate_normalized_five_digit_bank_heading']+=len(group)-len(eligible[p])
    eligible={p:group for p,group in eligible.items() if group}
    new_parents=set(eligible)-prior_roles['development']-prior_roles['held']
    in_order=sorted(new_parents,key=lambda p:(fingerprint((spec['new_family_assignment_domain']+'\x1f'+p).encode()),p))
    roles={p:spec['phases'][i%2] for i,p in enumerate(in_order)}
    for phase,parents in prior_roles.items():
        roles.update((p,phase) for p in parents)
    assigned={phase:[r for p,rows in sorted(eligible.items()) if roles[p]==phase for r in rows] for phase in spec['phases']}
    check(len(assigned['development'])+len(assigned['held'])==sum(map(len,eligible.values())), 'phase assignment collision')
    capacity = {}
    for phase, rows in assigned.items():
        parents={r['naics'][:3] for r in rows}
        capacity[phase]={'exact_unique_candidate_codes':len(rows),'parents':len(parents),
                         'same_role_prior_parent_groups':len(parents & prior_roles[phase]),
                         'new_parent_groups':len(parents & new_parents)}
        capacity[phase]['gate_a_passed']=len(rows)>=spec['required_candidates_per_phase_to_fetch_taxonomy'] and \
                                          len(parents)>=spec['required_distinct_parents_per_phase_to_fetch_taxonomy']
    result={'study':spec['study'],'metadata_file_sha256':commits,'original_reservations_replayed':True,
            'reserved_exact_fed_codes':len(reserved_codes),'reserved_normalized_titles':len(reserved_captions),
            'reserved_prior_measured_exact_codes':old_code_count, 'protected_e206_exact_capacity_roster_codes':len(reserved_codes)-old_code_count,
            'prior_parent_group_counts':{p:len(ps) for p,ps in prior_roles.items()},
            'exact_five_digit_coded_headings_in_archive_union':len(all_exact),
            'exact_five_digit_naics_codes_in_archive_union':len(mappings),
            'stable_exact_code_heading_rows_all_ten_issues':len(stable),'stable_eligible_families_union':len(eligible),
            'normalized_fed_title_bank_union_count':len(all_titles),'exclusions':dict(exclusions),'capacity':capacity,
            'exact_codes_shared_across_current_phases':0,'family_roles_reassigned_from_prior':0,
            'gate_a_passed':all(r['gate_a_passed'] for r in capacity.values()),
            'census_workbooks_fetched':0,'production_value_bodies_opened':0,'held_model_outcome_files_opened':0,
            'private_bank_sha256':fingerprint(canonical_json(assigned))}
    data={'assigned':assigned,'fed_exact_union_codes':sorted(mappings),'all_fed_captions':sorted(all_titles),
          'protected_fed_captions':sorted(reserved_captions),'phase_by_parent':roles}
    with args.output.open('xb') as f:
        f.write(canonical_json(result))
    if args.private_output is not None:
        check(args.private_output.parent.stat().st_mode & 0o077 == 0, 'private metadata directory is not owner-only')
        with args.private_output.open('xb') as f:
            f.write(canonical_json(data))
    return result


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('e187','e194','e206','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--private-output',type=Path)
    args=parser.parse_args()
    print(canonical_json(acquire_metadata(args,json.loads((HERE/'metadata-plan.json').read_bytes()))).decode(),end='')
