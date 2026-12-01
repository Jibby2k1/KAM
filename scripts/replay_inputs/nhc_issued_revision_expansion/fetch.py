"""Fetch frozen official NHC archive phases with moderate bounded concurrency."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.error import HTTPError,URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler,Request,build_opener

HERE=Path(__file__).resolve().parent
LOCK='7a0da752acdfdc99740af86b3b72c4b6c74d0a44ccc40f656eb9bc5243c1e82a'
PAGE=re.compile(r'/archive/(?:2009|201[0-9]|2020)/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?\Z')
KEY=re.compile(r'[a-z0-9_-]+\Z')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


def sha(value):
    return sha256(value).hexdigest()


def load(path,expected=None):
    raw=path.read_bytes()
    if expected is not None and sha(raw)!=expected:
        raise ValueError('Manifest, artifact or scope pin differs')
    return json.loads(raw)


def save(path,value):
    with path.open('x') as f:
        f.write(json.dumps(value,indent=2,sort_keys=True)+'\n')


def allowed(url):
    info=urlsplit(url)
    return (info.scheme,info.netloc,info.query,info.fragment)==('https','www.nhc.noaa.gov','','') and PAGE.fullmatch(info.path) and '..' not in info.path


def fetch_one(folder,unit,cap,timeout):
    out=dict(unit,bytes=0)
    req=Request(unit['url'],headers={'User-Agent':'KAM bounded historical source qualification (count-only research)','Accept-Encoding':'identity'})
    client=build_opener(NoRedirect())
    consumed=bytearray()
    try:
        with client.open(req,timeout=timeout) as response:
            mime=response.headers.get_content_type()
            header_bytes=response.headers.get('Content-Length')
            known=int(header_bytes) if header_bytes is not None else None
            meta={k.lower():response.headers.get(k) for k in ('Date','Last-Modified','ETag','Content-Length')}
            out['http_metadata']={k:v for k,v in meta.items() if v is not None}
            if response.url!=unit['url'] or response.status!=200 or mime not in ('text/html','text/plain'):
                out['status']='HTTP schema mismatch'
            elif known is not None and known>cap:
                out['status']='advertised byte cap'
            else:
                while len(consumed)<cap:
                    chunk=response.read(min(16384,cap-len(consumed)))
                    if not chunk:
                        break
                    consumed.extend(chunk)
                if (known is None and len(consumed)>=cap) or (known is not None and len(consumed)!=known):
                    out['status']='bounded body incomplete'
                elif not consumed:
                    out['status']='empty body'
                else:
                    out.update(status='ok',sha256=sha(consumed),content_type=mime)
                    with (folder/(unit['key']+'.html')).open('xb') as f:
                        f.write(consumed)
    except HTTPError as exc:
        out['status']=f'HTTP {exc.code}'
    except (URLError,TimeoutError,OSError):
        out['status']='network transport unavailable'
    out['bytes']=len(consumed)
    return out


def fetch_batch(work,phase,plan,previous):
    limits=load(HERE/'selection-lock.json',LOCK)['acquisition']
    bound=limits[{'season':'season_pages','storm':'storm_pages','advisory':'advisory_bodies'}[phase]]
    urls={v['url'] for v in plan}
    if len(plan)>bound or len(urls)!=len(plan) or any(not allowed(v['url']) or not KEY.fullmatch(v['key']) for v in plan):
        raise ValueError('Requested paths escape exact publisher scope or count')
    if urls & {v['url'] for r in previous for v in r['responses']}:
        raise ValueError('Repeated source URL gives an unregistered retry')
    if len({v['key'] for v in plan})!=len(plan):
        raise ValueError('Duplicate local source key')
    initial=sum(r['body_bytes'] for r in previous)
    total=initial
    folder=work/phase
    folder.mkdir(mode=0o700)
    responses=[]
    with ThreadPoolExecutor(max_workers=limits['workers']) as pool:
        while len(responses)<len(plan):
            remaining=limits['maximum_all_response_bytes']-total
            next_items=plan[len(responses):]
            if remaining<=0:
                responses.extend(dict(item,bytes=0,status='aggregate byte cap') for item in next_items)
                break
            work_count=min(len(next_items),limits['workers']) if remaining>=limits['workers']*limits['maximum_response_bytes'] else 1
            body_cap=min(remaining//work_count,limits['maximum_response_bytes'])
            futures=[pool.submit(fetch_one,folder,unit,body_cap,limits['request_timeout_seconds']) for unit in next_items[:work_count]]
            group=[task.result() for task in futures]
            responses.extend(group)
            total+=sum(row['bytes'] for row in group)
    assert total<=limits['maximum_all_response_bytes']
    record={'phase':phase,'responses':responses,'body_bytes':total-initial,'prior_body_bytes':initial,'total_body_bytes':total,
            'scope_lock_sha256':LOCK,'maximum_parallel_requests':limits['workers'],'http_metadata_dates_are_not_publication_evidence':True}
    path=work/f'{phase}-fetch.json'
    save(path,record)
    print(phase,len(responses),sum(row['status']=='ok' for row in responses),total,sha(path.read_bytes()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('season','storm','advisory'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--plan',type=Path)
    p.add_argument('--plan-sha256')
    a=p.parse_args()
    spec=load(HERE/'selection-lock.json',LOCK)
    if a.phase=='season':
        a.work.mkdir(mode=0o700)
        plan=[dict(row,key=f'{row["year"]}-{row["atcf_prefix"].lower()}') for row in spec['index_roster']]
        prior=()
    else:
        parsed=load(a.plan,a.plan_sha256)
        if not a.plan_sha256 or (parsed['phase'],parsed['scope_lock_sha256'])!=(a.phase,LOCK):
            raise ValueError('No phase-specific pinned metadata plan')
        if a.phase=='advisory':
            seal=load(HERE/'execution-lock.json')
            assert seal['advisory_plan_sha256']==a.plan_sha256
            for field,name in (('transport_sha256','fetch.py'),('metadata_sha256','metadata.py'),('outcome_parser_sha256','qualification.py'),('prior_parser_sha256','prior_parser.py'),('expanded_parser_sha256','expanded_parser.py')):
                assert seal[field]==sha((HERE/name).read_bytes())
        plan=parsed['requests']
        names=('season',) if a.phase=='storm' else ('season','storm')
        prior=tuple(load(a.work/f'{n}-fetch.json',parsed['earlier_metadata_sha256'][n]) for n in names)
    fetch_batch(a.work,a.phase,plan,prior)


if __name__=='__main__':
    main()
