"""Bounded publisher-only transport for the preregistered NHC source audit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.error import HTTPError,URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler,Request,build_opener

HERE=Path(__file__).resolve().parent
LOCK='89401ec0155560bb748311db12da63f9d1e790ad6ae785e917d87de30b7bdc8f'
PAGE=re.compile(r'/(?:archive/(?:2021|2022|2023|2024)/)[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?\Z')
KEY=re.compile(r'[a-z0-9_-]+\Z')

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


def sha(value):
    return sha256(value).hexdigest()


def load(path, expected=None):
    raw=path.read_bytes()
    if expected is not None and sha(raw)!=expected:
        raise ValueError('Source or transport manifest pin differs')
    return json.loads(raw)


def save(path,value):
    with path.open('x') as f:
        f.write(json.dumps(value,indent=2,sort_keys=True)+'\n')


def allowed(url):
    info=urlsplit(url)
    return (info.scheme,info.netloc,info.query,info.fragment)==('https','www.nhc.noaa.gov','','') and PAGE.fullmatch(info.path) and '..' not in info.path


def fetch_batch(work,phase,plan,expected_prior):
    policy=load(HERE/'selection-lock.json',LOCK)['acquisition']
    name={'season':'season_pages','storm':'storm_pages','advisory':'advisory_bodies'}[phase]
    if len(plan)>policy[name] or len({v['url'] for v in plan})!=len(plan):
        raise ValueError('Frozen URL request count or uniqueness differs')
    if not all(allowed(item['url']) and KEY.fullmatch(item['key']) for item in plan):
        raise ValueError('URL path or destination outside fixed publisher scope')
    observed=sum(receipt['body_bytes'] for receipt in expected_prior)
    previous_urls={row['url'] for receipt in expected_prior for row in receipt['responses']}
    if any(v['url'] in previous_urls for v in plan):
        raise ValueError('No retry or repeated URL permitted')
    folder=work/phase
    folder.mkdir(mode=0o700)
    changed=[]
    client=build_opener(NoRedirect())
    for unit in plan:
        out=dict(unit,bytes=0)
        left=min(policy['maximum_response_bytes'],policy['maximum_all_response_bytes']-observed)
        if left<=0:
            out['status']='aggregate byte cap'
            changed.append(out)
            continue
        req=Request(unit['url'],headers={'User-Agent':'KAM bounded archive source research (counts only)','Accept-Encoding':'identity'})
        try:
            with client.open(req,timeout=policy['request_timeout_seconds']) as response:
                mime=response.headers.get_content_type()
                known=response.headers.get('Content-Length')
                meta={k.lower():response.headers.get(k) for k in ('Date','Last-Modified','ETag','Content-Length')}
                out['http_metadata']={k:v for k,v in meta.items() if v is not None}
                if response.url!=unit['url'] or response.status!=200 or mime not in ('text/html','text/plain'):
                    out['status']='HTTP schema mismatch'
                elif known is not None and int(known)>left:
                    out['status']='advertised byte cap'
                else:
                    raw=response.read(left)
                    observed+=len(raw)
                    out['bytes']=len(raw)
                    if (known is None and len(raw)>=left) or (known is not None and len(raw)!=int(known)):
                        out['status']='bounded body incomplete'
                    elif not raw:
                        out['status']='empty body'
                    else:
                        out.update(status='ok',sha256=sha(raw),content_type=mime)
                        with (folder/(unit['key']+'.html')).open('xb') as f:
                            f.write(raw)
        except HTTPError as exc:
            out['status']=f'HTTP {exc.code}'
        except (URLError,TimeoutError,OSError):
            out['status']='network transport unavailable'
        changed.append(out)
    receipt={'phase':phase,'responses':changed,'body_bytes':sum(v['bytes'] for v in changed),
             'prior_body_bytes':sum(v['body_bytes'] for v in expected_prior),'total_body_bytes':observed,
             'scope_lock_sha256':LOCK,'http_metadata_dates_are_not_publication_evidence':True}
    save(work/f'{phase}-fetch.json',receipt)
    print(phase,len(changed),sum(v['status']=='ok' for v in changed),observed,sha((work/f'{phase}-fetch.json').read_bytes()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('season','storm','advisory'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--plan',type=Path)
    p.add_argument('--plan-sha256')
    args=p.parse_args()
    spec=load(HERE/'selection-lock.json',LOCK)
    if args.phase=='season':
        args.work.mkdir(mode=0o700)
        plan=[dict(row,key=f'{row["year"]}-{row["atcf_prefix"].lower()}') for row in spec['index_roster']]
        prior=()
    else:
        item=load(args.plan,args.plan_sha256)
        if not args.plan_sha256 or item['phase']!=args.phase or item['scope_lock_sha256']!=LOCK:
            raise ValueError('Wrong stage or missing frozen input digest')
        if args.phase=='advisory':
            fixed=load(HERE/'execution-lock.json')
            if fixed['advisory_plan_sha256']!=args.plan_sha256 or sha(Path(__file__).read_bytes())!=fixed['transport_sha256'] or sha((HERE/'qualify.py').read_bytes())!=fixed['parser_sha256']:
                raise ValueError('Body acquisition requires sealed parser and selection')
        plan=item['requests']
        stages=('season',) if args.phase=='storm' else ('season','storm')
        prior=tuple(load(args.work/f'{name}-fetch.json',item['earlier_metadata_sha256'][name]) for name in stages)
    fetch_batch(args.work,args.phase,plan,prior)


if __name__=='__main__':
    main()
