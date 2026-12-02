"""Seal the fixed industry roster and issue clocks from exact publisher metadata only."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROW = re.compile(r'^\s*(.+?)[ \t]{2,}([A-Z][A-Z0-9@]+)[ \t]{2,}(\d{4})[ \t]+$')


def sha(raw):
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open('x') as out:
        json.dump(value,out,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)
        out.write('\n')


def lookup(doc):
    # Only the three columns announced as Group and Series, IP Code, and NAICS.
    assert 'Group and Series' in doc and 'Value added in 2017' in doc
    out = defaultdict(list)
    for line in doc.splitlines():
        fields=re.split(r'[ \t]{2,}',line.lstrip(),maxsplit=3)
        if len(fields)<4:
            continue
        name, code, naics = fields[:3]
        if re.fullmatch(r'\d{4}',naics) and re.fullmatch('[A-Z][A-Z0-9@]+',code):
            out[naics].append((' '.join(name.split()), code))
    # Force unambiguous correspondence.
    result = {(naics, *value[0]) for naics,value in out.items() if len(value)==1}
    assert len(result)==len({row[2] for row in result})
    return result


def hashed(domain, *parts):
    return sha('\x1f'.join([domain,*parts]).encode())


def fixed_partition(rows, plans):
    domain=plans['roster_hash_domain']
    maximum=plans['maximum_exact_industries_per_parent']
    required=plans['required_exact_industries_per_phase']
    grouped=defaultdict(list)
    for naics,name,code in rows:
        grouped[naics[:3]].append((naics,name,code))
    sort_row=lambda row:(hashed(domain,'child',row[0],row[2]),row[2])
    family_order=sorted(grouped,key=lambda p:(hashed(domain,'parent',p),p))
    children = [sorted(grouped[p],key=sort_row)[:maximum] for p in family_order]
    cap=list(map(len,children))

    @lru_cache(maxsize=None)
    def feasible(i, dev, held):
        if i==len(cap):
            return dev==held==0
        return feasible(i+1,max(0,dev-cap[i]),held) or feasible(i+1,dev,max(0,held-cap[i]))

    assert feasible(0,required,required), 'no such 16/16 source-only family partition'
    cohorts=[[],[]]
    dev=held=required
    for i,k in enumerate(cap):
        if feasible(i+1,max(0,dev-k),held):
            cohorts[0].extend(children[i]); dev=max(0,dev-k)
        else:
            cohorts[1].extend(children[i]); held=max(0,held-k)
    result={phase:[{'naics':n,'title':t,'documented_ip_code':c,'expected_native_sa_series_id':f'IP.{c}.S'}
                   for n,t,c in sorted(source,key=sort_row)[:required]]
            for phase,source in zip(('development','held'),cohorts,strict=True)}
    counts = {phase:Counter(row['naics'][:3] for row in kids) for phase,kids in result.items()}
    assert not set(counts['development']).intersection(counts['held'])
    assert all(len(kids)==required and len(counts[phase])>=plans['required_distinct_NAICS_3digit_parents_per_phase']
               and max(counts[phase].values())<=maximum for phase,kids in result.items())
    return result,{phase:len(rows) for phase,rows in counts.items()}


def qualify(main, methods, two, out):
    plan=read(HERE/'metadata-plan.json')
    primary=read(main/'receipt.json')
    method=read(methods/'receipt.json')
    sampled=read(two)
    expected_main=sha((main/'receipt.json').read_bytes())
    expected_method=sha((methods/'receipt.json').read_bytes())
    assert method['previous_transport_receipt_sha256']==expected_main
    assert sampled['inputs_sha256']=={'main':expected_main,'supplement':expected_method}
    assert primary['native_value_bodies_opened']==method['native_value_bodies_opened']==sampled['native_value_bodies_opened']==0
    assert sampled['total_metadata_requests']==40 and sampled['total_metadata_bytes']<=plan['caps']['maximum_total_metadata_bytes']
    assert not primary['errors'] and not method['errors'] and not sampled['errors']
    assert method['methods_metadata']['MethIP.htm']['successive_5_months_revision']
    assert method['methods_metadata']['revhist.htm']['sample_revision_clock_map_explicit']
    assert method['methods_metadata']['data_format.htm']['structured_monthly_data_format_documented']
    native_edition={}
    schema=[]
    cutoffs = {'development':{},'held':{}}
    publication_delay=[]
    for phase,pairs in plan['issue_paths'].items():
        for ref,day in pairs:
            series=primary['dated_documentation'][day]
            assert primary['archive'][day]['annual_revision_links_this_day']==0
            assert primary['historical_calendar'][day]
            assert series['latest_reference_month_attested_by_coverage_label']==ref
            assert series['issue_date_attested_by_last_update']==day
            native=series['native_bodyless_metadata']
            head=native['headers']
            assert native['method']=='HEAD' and native['status']==200 and native['bytes_read']==0
            assert re.fullmatch(r'"[^\"]+"',head['etag']) and int(head['content-length'])>0
            instant=datetime.fromisoformat(day+'T'+plan['publisher_local_wall']).replace(
              tzinfo=ZoneInfo(plan['clock_zone'])).astimezone(timezone.utc)
            delta=(parsedate_to_datetime(head['last-modified'])-instant).total_seconds()
            assert 0<=delta<60
            publication_delay.append(delta)
            cutoffs[phase][ref]={'publisher_issue_utc':instant.isoformat(),'issue':day}
            native_edition[day]={**head, 'archive_url':native['url'], 'catalog_url':primary['archive'][day]['data_and_documentation'],
                'cutoff_reference_month':ref,'publisher_issue_utc':instant.isoformat()}
            private_doc=(main/(day+'-series-metadata.txt')).read_bytes()
            assert sha(private_doc)==series['detailed_industry_schema_sha256']
            schema.append(lookup(private_doc.decode('utf-8')))
    assert len({r['etag'] for r in native_edition.values()})==len(schema)==10
    common=set.intersection(*schema)
    assert len(common)==len(set.union(*schema))==74 and len({r[0][:3] for r in common})==21
    roster, parent_counts = fixed_partition(common,plan)
    out.mkdir(mode=0o700)
    save(out/'fixed-industry-roster.json',roster)
    save(out/'exact-dated-custody-metadata.json',native_edition)
    save(out/'preexecution-metadata-seal.json',{
        'plan_sha256':sha((HERE/'metadata-plan.json').read_bytes()),'primary_metadata_receipt_sha256':expected_main,
        'methods_receipt_sha256':expected_method,'narrow_two_native_heads_sha256':sha(two.read_bytes()),
        'fixed_roster_sha256':sha((out/'fixed-industry-roster.json').read_bytes()),
        'exact_dated_custody_sha256':sha((out/'exact-dated-custody-metadata.json').read_bytes()),
        'matched_exact_IP_code_industry_name_NAICS_candidates':len(common),
        'matched_candidate_3digit_parents':len({r[0][:3] for r in common}),
        'fixed_industries_per_phase':{a:len(xs) for a,xs in roster.items()},
        'selected_disjoint_parent_groups_per_phase':parent_counts,
        'cutoff_dates':cutoffs,'publisher_documented_generic_revision_age_rule':True,
        'catalog_explicit_latest_months_verified':10,'individual_provisional_native_values_opened':0,
        'native_file_dates_and_strong_etags_count':10,'native_file_last_modified_seconds_after_declared_clock_range':[int(min(publication_delay)),int(max(publication_delay))],
        'archive_unit_positive_attestation_in_native_schema_pending':True,
        'native_measure_cells_positive_attestation_pending':True,
        'narrow_SA_bundle_confirmed_one_date_per_phase':len(sampled['narrow_exact_sa_bodyless_receipts']),
        'full_all_tables_href_advertised_content_bytes':sum(int(x['content-length']) for x in native_edition.values()),
        'metadata_total_calls':sampled['total_metadata_requests'],'metadata_body_bytes':sampled['total_metadata_bytes'],
        'meta_stage_admits_narrow_native_readiness_only':True,
        'count_scope':'Monthly industrial production observation values have not been acquired. The schema documentation includes static annual benchmark value-added and weight columns, discarded during industry selection.',
    })


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('main','methods','narrow-two-heads','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    qualify(a.main,a.methods,a.narrow_two_heads,a.output)
