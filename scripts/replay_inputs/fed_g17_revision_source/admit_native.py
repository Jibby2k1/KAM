"""Pin only the additional narrow SA and two dated heading resources; body GET disabled here."""
from argparse import ArgumentParser
import calendar
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
import re

from capture_metadata import HERE, Official, digest, href, html, need, read, tidy, write


def checked(file, expected):
    payload=file.read_bytes()
    need(digest(payload)==expected, 'prior source bytes differ')
    return read(file)


def exact_head(pin, day, cutoff, issue):
    heads=pin['headers']
    need(pin['status']==200 and pin['method']=='HEAD' and pin['bytes_read']==0,'bodyless native status missing')
    need(re.fullmatch(r'"[^\"]+"',heads['etag']) and int(heads['content-length'])>0,'weak native edition validator')
    converted=parsedate_to_datetime(heads['last-modified'])
    issued=datetime.fromisoformat(issue)
    need(0<=(converted-issued).total_seconds()<60 and converted.date().isoformat()==day,'archive clock changed')
    return {'issue_day':day,'cutoff_reference_month':cutoff,'issue_utc':issue,
            'pinned_url':pin['url'],'expected_headers':heads}


def run(out):
    orig=read(HERE/'metadata-plan.json')
    strict=read(HERE/'native-v1-plan.json')
    metadata=checked(HERE/'locked-metadata-v1/preexecution-metadata-seal.json',strict['source_metadata_seal_sha256'])
    assert metadata['fixed_roster_sha256']==strict['fixed_roster_sha256']
    new=Official({**orig,'caps':strict['intake_metadata_caps']})
    prior=checked(HERE/'captured-metadata-v2/receipt.json',metadata['primary_metadata_receipt_sha256'])
    custody=checked(HERE/'locked-metadata-v1/exact-dated-custody-metadata.json',metadata['exact_dated_custody_sha256'])
    sample=checked(HERE/'narrow-two-heads-v1.json',strict['earlier_native_heads_sha256'])
    result={}
    unit={}
    errors={}
    out.mkdir(mode=0o700)
    try:
        for phase,pairs in orig['issue_paths'].items():
            for ref,day in pairs:
                publication=custody[day]
                if day in sample['narrow_exact_sa_bodyless_receipts']:
                    known=sample['narrow_exact_sa_bodyless_receipts'][day]
                    index_url=known['source_catalog_url']
                    document_sha=known['source_catalog_sha256']
                    pin=known['native_edition']
                else:
                    capsule=prior['dated_documentation'][day]
                    stored=(HERE/'captured-metadata-v2'/(day+'-source-catalog.html')).read_bytes()
                    root_pin=next(r for r in prior['transport_requests'] if r['name']==day+'-catalog')
                    need(root_pin['body_sha256']==digest(stored) and root_pin['url']==publication['catalog_url'],
                         'attested primary data and documentation changed')
                    next_links=[href(publication['catalog_url'],a['href']) for a in html(stored).select('a[href]')
                                if tidy(a.get_text(' ',strip=True))=='Tables 1, 2 and 10']
                    need(len(next_links)==1 and next_links[0].endswith('/ipdisk/table1_2.htm'),'narrow publisher catalog missing')
                    index_url,=next_links
                    index=new.request(day+'-narrow-catalog',index_url,'subcatalog',day)
                    document_sha=digest(index)
                    catalog=html(index)
                    m=re.search(r'Data for Tables 1, 2, and 10 \(to ([A-Z][a-z]+) (20\d{2})\)',
                                tidy(catalog.get_text(' ',strip=True)))
                    need(m and f'{m[2]}-{list(calendar.month_name).index(m[1]):02}'==ref,'narrow catalogue cutoff differs')
                    links=[href(index_url,a['href']) for a in catalog.select('a[href]')
                                if tidy(a.get_text(' ',strip=True))=='Seasonally Adjusted']
                    need(len(links)==1 and links[0].endswith('/ipdisk/ip_sa.txt'),'SA body href unresolved')
                    pin=new.request(day+'-narrow-SA-HEAD',links[0],'native-head',day,'HEAD')
                outrow=exact_head(pin,day,ref,publication['publisher_issue_utc'])
                outrow.update(narrow_catalog_url=index_url,narrow_catalog_sha256=document_sha,phase=phase)
                result[day]=outrow
            first_ref,first_day=pairs[0]
            links=[url for kind,url in prior['archive'][first_day]['monthly_release_links'] if kind=='HTML']
            need(len(links)==1 and links[0].endswith('/'),'first issue exact published HTML missing')
            release_url,=links
            stamp=new.request(first_day+'-first-release-HEAD',release_url,'native-head',first_day,'HEAD')
            need(stamp['headers']['content-type'].split(';')[0]=='text/html','first issue HTML type unresolved')
            unit[phase]={'issue_day':first_day,'cutoff_reference_month':first_ref,'pinned_url':release_url,
                         'expected_headers':stamp['headers'],'method':'HEAD'}
    except (ValueError,TypeError,TimeoutError,KeyError) as err:
        errors['readiness']=str(err)
    body_limits=strict['native_stage_caps']
    advertised=sum(int(row['expected_headers']['content-length']) for row in result.values())
    within_all=all(0<int(row['expected_headers']['content-length'])<=body_limits['per_observation_body_bytes'] for row in result.values())
    unit_fair=all(int(h['expected_headers'].get('content-length',body_limits['per_unit_header_body_bytes']))<=
                  body_limits['per_unit_header_body_bytes'] for h in unit.values())
    size=advertised+2*body_limits['per_unit_header_body_bytes']
    sealed=len(result)==10 and len(unit)==2 and not errors and within_all and unit_fair and size<=body_limits['maximum_total_body_bytes']
    write(out/'native-intake-seal.json',{'sealed_native_readiness':sealed,'preregistered_metadata_stage_calls':40,
          'additional_metadata_stage_calls':len(new.cases),'additional_metadata_bytes':new.bytes,
          'advertised_primary_SA_bytes':advertised,'conservative_total_body_budget_bytes':size,
          'private_observations_or_corpus_bodies_opened':0,'unit_heading_routes':unit,'narrow_sa_data_routes':result,
          'transport_metadata_only':new.cases,'errors':errors,
          'native_plan_sha256':digest((HERE/'native-v1-plan.json').read_bytes()),
          'fixed_roster_sha256':strict['fixed_roster_sha256'],'meta_stage_seal_sha256':strict['source_metadata_seal_sha256']})
    print('Narrow archive readiness', sealed, 'native bytes announced', advertised, 'metadata calls', len(new.cases))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
