"""Derive exact storm and advisory requests from locked publisher index metadata."""
import argparse
from collections import Counter
from datetime import datetime,timedelta,timezone
from pathlib import Path
import re
from urllib.parse import urljoin,urlsplit,urlunsplit

from bs4 import BeautifulSoup,Comment,NavigableString
from fetch import HERE,LOCK,allowed,load,save,sha


def content(work,phase,row):
    raw=(work/phase/(row['key']+'.html')).read_bytes()
    if sha(raw)!=row['sha256'] or len(raw)!=row['bytes']:
        raise ValueError('Index bytes differ from acquired evidence')
    return BeautifulSoup(raw,'html.parser')


def norm(text):
    return ' '.join(text.split())


def href_of(page,anchor):
    url=urlsplit(urljoin(page,anchor['href']))
    if url.query or url.fragment:
        raise ValueError('Archive link has unexpected query or fragment')
    result=urlunsplit(url)
    if not allowed(result):
        raise ValueError('Index link left the frozen official scope')
    return result


def basin_links(soup,row):
    heads=[h for h in soup.find_all('th') if norm(h.get_text(' ',strip=True)) in row['accepted_column_labels']]
    if len(heads)!=1 or not heads[0].get('id'):
        raise ValueError('Unable to identify unique fixed basin column')
    key=heads[0]['id']
    cells=[td for td in soup.find_all('td') if key in td.get('headers',[])]
    if len(cells)!=1:
        raise ValueError('Unable to identify exact basin member cell')
    used_urls,used_ids=set(),set()
    selected=[]
    for anchor in cells[0].find_all('a',href=True):
        url=href_of(row['url'],anchor)
        link=anchor.previous_sibling
        while isinstance(link,NavigableString) and not isinstance(link,Comment) and not str(link).strip():
            link=link.previous_sibling
        found=re.fullmatch(r'\s*atcf_index=([a-z]{2}\d{2})\s*',str(link) if isinstance(link,Comment) else '')
        if not found or found[1][:2] not in ('al','ep','cp'):
            raise ValueError('Storm link lacks publisher identity comment')
        atcf=found[1].upper()+str(row['year'])
        if url in used_urls or atcf in used_ids:
            continue
        used_urls.add(url); used_ids.add(atcf)
        selected.append({'key':atcf.lower(),'atcf':atcf,'block':row['key'],'year':row['year'],'block_basin_prefix':row['atcf_prefix'],'phase':row['phase'],'url':url})
        if len(selected)==row['max_storms']:
            break
    return selected


def plan_storm(work):
    src=work/'season-fetch.json'
    receipt=load(src)
    diagnostics={}
    pending=[]
    for row in receipt['responses']:
        if row['status']!='ok':
            diagnostics[row['key']]=row['status']
            continue
        try:
            selected=basin_links(content(work,'season',row),row)
        except ValueError:
            diagnostics[row['key']]='fixed basin metadata not parseable'
            continue
        diagnostics[row['key']]={'distinct_storm_links_selected':len(selected)}
        pending+=selected
    return {'phase':'storm','scope_lock_sha256':LOCK,'earlier_metadata_sha256':{'season':sha(src.read_bytes())},
            'diagnostics':diagnostics,'requests':pending}


def cell_links(soup,row):
    title=[t for t in soup.find_all('th') if norm(t.get_text(' ',strip=True)) in ('Forecast Advisory','Forecast Advisories')]
    if len(title)!=1 or not title[0].get('id'):
        raise ValueError('Missing unique forecast-advisory column')
    candidates={}
    for cell in soup.find_all('td'):
        if title[0]['id'] not in cell.get('headers',[]):
            continue
        for anchor in cell.find_all('a',href=True):
            if '.fstadv.' not in anchor['href']:
                continue
            pattern=rf'/archive/{row["year"]}/{row["atcf"][:4].lower()}/{row["key"]}\.fstadv\.(\d{{3}})\.shtml'
            url=href_of(row['url'],anchor)
            canonical=re.fullmatch(pattern,urlsplit(url).path)
            pair=re.fullmatch(r'(\d{1,3}):\s*(\d{4})\s+UTC',norm(anchor.get_text(' ',strip=True)))
            link=anchor.previous_sibling
            while isinstance(link,NavigableString) and not isinstance(link,Comment) and not str(link).strip():
                link=link.previous_sibling
            comment=re.fullmatch(r'\s*(\d{8})\s+(\d{4})\s*',str(link) if isinstance(link,Comment) else '')
            note=anchor.next_sibling
            flagged=isinstance(note,NavigableString) and bool(re.search(r'correc|special',str(note),re.I))
            if not (canonical and pair and comment) or flagged or pair[2] not in ('0300','0900','1500','2100'):
                continue
            if int(canonical[1])!=int(pair[1]) or comment[2]!=pair[2]:
                raise ValueError('Publisher index visible and metadata schedule differ')
            stamp=datetime.strptime(comment[1]+comment[2],'%Y%m%d%H%M').replace(tzinfo=timezone.utc)
            number=int(canonical[1])
            if (stamp,number) in candidates:
                raise ValueError('Ambiguous duplicate index entry')
            candidates[stamp,number]=url
    for (a,n),first in sorted(candidates.items()):
        b=a+timedelta(hours=12)
        if (b,n+2) not in candidates:
            continue
        return [{k:row[k] for k in ('atcf','block','year','block_basin_prefix','phase')} | dict(key=f'{row["key"]}-{num:03d}',url=url,side=side,issue_utc=stamp.isoformat(),advisory_number=num)
                for side,num,stamp,url in [('older',n,a,first),('newer',n+2,b,candidates[b,n+2])]]
    return []


def plan_advisory(work):
    src=work/'storm-fetch.json'
    receipt=load(src)
    spec=load(HERE/'selection-lock.json',LOCK)
    counts={f'{row["year"]}-{row["atcf_prefix"].lower()}':Counter() for row in spec['index_roster']}
    requests=[]
    for row in receipt['responses']:
        flags=counts[row['block']]
        flags['storm_index_attempts']+=1
        if row['status']!='ok':
            flags['storm_index_transport_failed']+=1
            continue
        if row['atcf'][:2]!=row['block_basin_prefix']:
            flags['storm_index_cross_basin_lineage_excluded_without_replacement']+=1
            continue
        try:
            links=cell_links(content(work,'storm',row),row)
        except ValueError:
            flags['storm_index_parser_failed']+=1
            continue
        if not links:
            flags['storm_no_regular_pair']+=1
            continue
        requests.extend(links)
        flags['storm_forecast_pair_selected']+=1
    return {'phase':'advisory','scope_lock_sha256':LOCK,'diagnostics':{k:dict(v) for k,v in counts.items()},
            'earlier_metadata_sha256':{p:sha((work/f'{p}-fetch.json').read_bytes()) for p in ('season','storm')},
            'requests':requests}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('storm','advisory'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    chosen=(plan_storm if a.phase=='storm' else plan_advisory)(a.work)
    save(a.out,chosen)
    print(a.phase,len(chosen['requests']),chosen['diagnostics'],sha(a.out.read_bytes()))
