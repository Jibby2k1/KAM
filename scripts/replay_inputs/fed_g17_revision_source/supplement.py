"""Use remaining metadata calls for method documentation and two narrow HEAD probes."""
from argparse import ArgumentParser
import re
from pathlib import Path

from capture_metadata import HERE, Official, digest, href, html, need, read, tidy, write


def run(prior, out):
    plan=read(HERE/'metadata-plan.json')
    spec=read(HERE/'supplementary-routes.json')
    previous=read(prior/'receipt.json')
    need(len(previous['transport_requests'])==32 and not previous['errors'] and previous['native_value_bodies_opened']==0,
         'unsupported earlier acquisition scope')
    official=Official(plan)
    official.cases=previous['transport_requests'].copy()
    official.bytes=previous['metadata_bytes']
    errors={}
    docs={}
    narrow={}
    out.mkdir(mode=0o700)
    def tryit(key, task):
        try:
            return task()
        except (ValueError,TimeoutError,KeyError) as err:
            errors[key]=str(err)
            return None
    for path in spec['method_only']:
        if official.blocked:
            break
        leaf=path.split('/')[-1]
        meta=tryit(leaf,lambda:official.request(leaf,official.publisher+path,'methodology'))
        if meta:
            doc=tidy(html(meta).get_text(' ',strip=True))
            docs[leaf]={'bytes':len(meta),'sha256':digest(meta),'title':html(meta).title.get_text(' ',strip=True),
               'preliminary_estimates_around_15_days':bool(re.search(r'(?:Preliminary estimates of industrial production are published about 15 days|first estimate of a production index for a month is published around the 15)',doc,re.I)),
               'successive_5_months_revision':bool(re.search(r'(?:successive five months after the preliminary estimate|revision in each of the subsequent five months)',doc,re.I)),
               'structured_monthly_data_format_documented':bool(re.search(r'12 months of data',doc,re.I)),
               'sample_revision_clock_map_explicit':bool(re.search(r'first revision of IP is available for April; the second revision is available for March',doc,re.I)),
               'explicit_retained_index_base_unit_2017':bool(re.search(r'2017\s*=\s*100',doc,re.I))}
            (out/leaf).write_bytes(meta)
    for day in spec['narrow_catalog_probes']:
        if official.blocked:
            break
        src=(prior/(day+'-source-catalog.html')).read_bytes()
        p=next(r for r in previous['transport_requests'] if r['name']==day+'-catalog')
        need(digest(src)==p['body_sha256'],'archive metadata hash changed')
        choices=[href(p['url'],a['href']) for a in html(src).select('a[href]')
                if tidy(a.get_text(' ',strip=True))==spec['narrow_catalog_label']]
        if not (len(choices)==1 and choices[0].endswith('/ipdisk/table1_2.htm')):
            errors[day]='narrow historical catalog link unresolved'
            continue
        url,=choices
        page=tryit(day+'-narrow-catalog',lambda:official.request(day+'-narrow-catalog',url,'subcatalog',day))
        if page:
            doc=html(page)
            native=[href(url,a['href']) for a in doc.select('a[href]')
                    if tidy(a.get_text(' ',strip=True))==spec['narrow_native_link_label']]
            narrow[day]={'catalog_sha256':digest(page),'catalog_url':url,'separate_native_candidates':len(native)}
            (out/(day+'-narrow-catalog.html')).write_bytes(page)
            if len(native)==1:
                head=tryit(day+'-narrow-head',lambda:official.request(day+'-narrow-head',native[0],'native-head',day,'HEAD'))
                if head:
                    narrow[day]['headers']=head
    write(out/'receipt.json',{'previous_transport_receipt_sha256':digest((prior/'receipt.json').read_bytes()),
      'total_metadata_bytes':official.bytes,'total_official_requests':len(official.cases),
      'additional_requests':official.cases[32:],'methods_metadata':docs,
      'narrow_archive_overhead_probes':narrow,'native_value_bodies_opened':official.opened_body,'errors':errors})


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.prior,a.out)
