"""Independent integer fixed-scale replay of E187 archival component labels."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent


def check(path,sha):
    page=path.read_bytes()
    assert sha256(page).hexdigest()==sha, path.name
    return page


def load(path):
    return json.loads(path.read_bytes())


def exact_index(s):
    substantial=re.fullmatch(r'([+-]?)(\d+)\.(\d{4})',s)
    assert substantial is not None
    sign,whole,fraction=substantial.groups()
    magnitude=10000*int(whole)+int(fraction)
    return -magnitude if sign=='-' else magnitude


def values(body,year,codes):
    selected={}
    for line in body.decode('utf-8-sig').splitlines():
        pieces=line.split()
        if len(pieces)<3 or pieces[1]!=year:
            continue
        key=pieces[0].strip('"')
        if key not in codes:
            continue
        assert pieces[0]==f'"{key}"' and key not in selected
        selected[key]=[exact_index(value) for value in pieces[2:]]
    assert set(selected)==set(codes)
    return selected


def independent(archive):
    case_report=load(archive/'native-validation-v3/source-validation.json')
    admission_pin=(archive/'narrow-native-intake-v1/native-intake-seal.json').read_bytes()
    assert sha256(admission_pin).hexdigest()==case_report['archive_native_readiness_sha256']
    admission=json.loads(admission_pin)
    assert not admission['errors'] and admission['sealed_native_readiness']
    roots=[]
    for i in range(1,4):
        roots.append(archive/f'native-validation-v{i}'/'native-private')
    plan=load(archive/'metadata-plan.json')
    roster=json.loads(check(archive/'locked-metadata-v1/fixed-industry-roster.json',case_report['fixed_roster_sha256']))
    transport={x['object']:x for x in case_report['native_transport']}
    assert len(transport)==len(case_report['native_transport'])==12
    assert sum(x['bytes_read'] for x in transport.values())==case_report['native_bytes_total']==26723989
    for key,row in transport.items():
        suffix='.txt' if row['kind']=='SA-observation' else '.html'
        paths=[directory/(key+suffix) for directory in roots if (directory/(key+suffix)).exists()]
        doc,=paths
        # Verify both first publisher heading pages in this replay without interpreting any values.
        assert doc.stat().st_size==row['bytes_read']
        check(doc,row['body_sha256'])
    counts={}
    for phase, roster_rows in roster.items():
        codes={r['documented_ip_code'] for r in roster_rows}
        sources=[]
        for ref,day in plan['issue_paths'][phase]:
            p=admission['narrow_sa_data_routes'][day]
            assert transport[day]['url']==p['pinned_url'] and p['phase']==phase
            assert p['cutoff_reference_month']==ref and p['expected_headers']['content-length']==str(transport[day]['bytes_read'])
            source,=[d/(day+'.txt') for d in roots if (d/(day+'.txt')).exists()]
            data=values(check(source,transport[day]['body_sha256']),ref[:4],codes)
            assert all(len(v)==int(ref[-2:]) for v in data.values())
            sources.append((ref,day,data))
        group=Counter()
        age=defaultdict(Counter)
        groups=defaultdict(set)
        issue_boundaries=defaultdict(set)
        for code in codes:
            for i in range(3):
                ref=sources[i][0]
                slot=int(ref[-2:])-1
                first, second, third = (item[2][code][slot] for item in sources[i:i+3])
                if first==second:
                    flag='stable' if second==third else 'second_revision_first_change'
                elif second==third:
                    flag='revised_with_confirmation'
                else:
                    flag='reversal' if first==third else 'continued_change'
                group[flag]+=1
                age[ref][flag]+=1
                groups[flag].add(code)
                issue_boundaries[flag].add(sources[i+1][1])
        actual=case_report['findings'][phase]
        supports={flag:{'industries':len(families),'boundaries':len(issue_boundaries[flag])}
                  for flag,families in groups.items()}
        assert actual['counts']==group and actual['per_reference_month']==dict(age) and actual['distinct_supports']==supports
        assert sum(group.values())==48 and not actual['passed']
        counts[phase]=dict(group)
    assert case_report['two_exact_readers_assessed_editions']==10 and case_report['no_retries'] is True
    assert case_report['exact_type_and_whole_component_gate_passed'] is False and not case_report['errors']
    return {'body_hashes_verified':12,'native_text_edition_hashes_verified':10,
            'total_acquired_bytes_verified':case_report['native_bytes_total'],
            'whole_component_outcomes':counts,'independent_fixed_scale_integer_reader':True,
            'site_or_cluster_actions':0,'private_observation_values_exported':0,
            'registered_source_gate_passed':False}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(independent(a.archive),sort_keys=True,indent=2,allow_nan=False))
