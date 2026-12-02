"""Prospective official arXiv metadata HEAD runner. Invoked only after scope review."""
from argparse import ArgumentParser
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import signal
from time import monotonic,sleep
from urllib.error import HTTPError,URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler,ProxyHandler,Request,build_opener

HERE=Path(__file__).resolve().parent
CONTROL='70dfa344581f9e339dc676217b21ba4c2c22dfa670ef446f825458cbc5f6c7c7'
AGENT='KAM-arXiv-Revision-Research/1.0 (+https://github.com/Jibby2k1/KAM)'
ATOM='https://export.arxiv.org/api/query'
OAIPMH='https://oaipmh.arxiv.org/oai'
HTML='https://arxiv.org/abs/'


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def pin(raw):
    return sha256(raw).hexdigest()


def packed(data):
    return (json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=True)+'\n').encode()


def controls(path):
    data=path.read_bytes()
    require(pin(data)==CONTROL,'fixed prospective documentation controls changed')
    lock=json.loads(data)
    require(lock['study']=='kam-e313-arxiv-native-revision-scout-v1' and lock['native_control_text_opened']==0 and
            lock['heads_or_bodies_require_separate_review'] and lock['head_max_requests']==7 and
            lock['start_spacing_seconds_min']==4 and lock['total_head_body_ceiling']==0,'control scope differs')
    names=tuple(x['base'] for x in lock['control_sources'])
    require(len(names)==2 and all(re.fullmatch(r'(?:[A-Za-z.-]+/[0-9]{7}|[0-9]{4}\.[0-9]{4,5})',x) for x in names)
            and all(row['versions']==[1,2] for row in lock['control_sources']),'invalid fixed documentation identities')
    return names


def routes(items):
    require(len(items)==2 and len(set(items))==2,'wrong control identities')
    atom=tuple((f'atom_{v or "latest"}',ATOM+'?'+urlencode({'id_list':','.join(x+v for x in items),'start':0,'max_results':2}),
                'xml') for v in ('v1','v2',''))
    oai=tuple((f'oai_raw_{i+1}',OAIPMH+'?'+urlencode({'verb':'GetRecord','identifier':'oai:arXiv.org:'+x,
                                                    'metadataPrefix':'arXivRaw'}),'xml') for i,x in enumerate(items))
    page=tuple((f'html_modern_v{i}',HTML+items[1]+f'v{i}','html') for i in (1,2))
    return atom+oai+page


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


def alarm(*_):
    raise TimeoutError('bounded metadata request wallclock exceeded')


def only(headers,field):
    match=headers.get_all(field,[])
    require(len(match)<=1,'duplicate framing header')
    return match[0] if match else None


def receipt(response,target,mode):
    require(response.status==200 and response.geturl()==target,'exact authority/status changed')
    h=response.headers
    ctype=only(h,'Content-Type')
    size=only(h,'Content-Length')
    encoding=only(h,'Content-Encoding')
    tag=only(h,'ETag')
    modified=only(h,'Last-Modified')
    want={'text/html'} if mode=='html' else {'application/xml','application/atom+xml','text/xml'}
    require(encoding in (None,'identity') and (ctype is None or h.get_content_type() in want),
            'unsupported documented media type or nonidentity encoding')
    cap=(256 if mode=='html' else 128)<<10
    if size is not None:
        require(bool(re.fullmatch(r'[0-9]{1,9}',size)) and 0<int(size)<=cap,'advertised metadata body length out of scope')
    try:
        aware=modified is not None and parsedate_to_datetime(modified).utcoffset() is not None
    except (AttributeError,IndexError,TypeError,ValueError):
        aware=False
    return {'media_type_present':ctype is not None,'length_present':size is not None,'allowed_media_type':True,
            'full_strong_etag_present':tag is not None and bool(re.fullmatch(r'"[!#-~]+"',tag)),
            'aware_last_modified_is_transport_only':aware,'identity_transfer':True}


def run(args):
    names=controls(args.controls)
    require(args.output.parent.stat().st_mode&0o077==0 and not args.output.exists(),'fresh owner-local safe header receipt expected')
    client=build_opener(ProxyHandler({}),RejectRedirect())
    start=monotonic()
    previous=None
    history=[]
    error=None
    for phase,url,mode in routes(names):
        if previous is not None:
            sleep(max(0,4-(monotonic()-previous)))
        remaining=110-(monotonic()-start)
        if remaining<=0:
            error='total_seconds_bound'
            break
        window=min(10,remaining)
        row={'route':phase,'declared_response_shape':mode}
        history.append(row)
        previous=monotonic()
        prev=signal.signal(signal.SIGALRM,alarm)
        signal.setitimer(signal.ITIMER_REAL,window)
        try:
            req=Request(url,method='HEAD',headers={'User-Agent':AGENT,'Accept-Encoding':'identity'})
            with client.open(req,timeout=window) as seen:
                row['http_status']=seen.status
                row['header_scope']=receipt(seen,url,mode)
        except HTTPError as e:
            row['http_status']=e.code
            e.close()
            error='head_method_unsupported' if e.code in (405,501) else 'official_http_scope_stop'
            break
        except (OSError,URLError,ValueError,TimeoutError) as e:
            row['safe_error_class']=type(e).__name__
            error='metadata_transport_or_framing_stop'
            break
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,prev)
    result={'status':'only_head_routes_qualified' if error is None else 'metadata_head_stop','failure':error,
            'requests':history,'control_source_sha256':CONTROL,'head_requests':len(history),'native_body_requests':0,
            'body_application_bytes_read':0,'papers_or_native_fields_opened':0,
            'historical_wording_or_publication_semantics_certified':False}
    raw=packed(result)
    with args.output.open('xb') as f:
        f.write(raw)
    args.output.chmod(0o600)
    print(packed({'status':result['status'],'head_requests':len(history),'safe_sha256':pin(raw)}).decode(),end='')


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--controls',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())


if __name__=='__main__':
    main()
