"""Acquire one exact 2017 Census manual with intermediate HEAD pin and bounded GET."""
from argparse import ArgumentParser
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

HERE=Path(__file__).resolve().parent
CENSUS='https://www.census.gov/naics/reference_files_tools/2017_NAICS_Manual.pdf'
UA='KAM public taxonomy research (https://github.com/Jibby2k1/KAM)'


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def stable_json(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=True,allow_nan=False)+'\n').encode()


def seal(path,obj):
    with path.open('xb') as f:
        f.write(stable_json(obj))


def exact_headers(response):
    return {n:response.headers.get(n) for n in ('content-length','content-type','content-encoding','etag','last-modified')}


def require_pdf(headers):
    require((headers['content-type'] or '').split(';')[0].casefold()=='application/pdf' and
            headers['content-encoding'] in (None,'identity'), 'response MIME or identity encoding is not a PDF file')


def bounded_read(response,cap):
    data=bytearray()
    while len(data)<cap:
        part=response.read(min(65536,cap-len(data)))
        if not part:
            return data,False
        data.extend(part)
    return data,True


def acquire(out):
    spec=json.loads((HERE/'design.json').read_bytes())
    require(spec['publisher_url']==CENSUS and out.stat().st_mode&0o077==0 and not list(out.iterdir()),
            'not the fixed official object or a fresh owner-only cache')
    cap=spec['network']['maximum_bytes']
    headers={'User-Agent':UA,'Accept':'application/pdf','Accept-Encoding':'identity'}
    opener=build_opener(NoRedirect())
    result={'study':spec['study'],'route':CENSUS,'head_requests':0,'get_requests':0,'action':'HEAD',
            'head_admitted':False,'get_admitted':False,'body_bytes_read':0,'maximum_bytes':cap,'retries':0}
    request_start=monotonic()
    try:
        result['head_requests']=1
        with opener.open(Request(CENSUS,method='HEAD',headers=headers),timeout=15) as h:
            observed=exact_headers(h)
            result['head']=observed
            require(h.status==200 and h.geturl()==CENSUS,'HEAD status or request URL changed')
            require_pdf(observed)
            length=int(observed['content-length'] or '0')
            require(0<length<cap,'official HEAD length absent or above the fixed cap')
            strong=observed['etag'] is not None and re.fullmatch(r'"[^"\r\n]+"',observed['etag']) is not None
            if strong:
                validator='etag'
                headers['If-Match']=observed['etag']
            else:
                require(observed['last-modified'] is not None,'no stable publisher validator')
                parsedate_to_datetime(observed['last-modified'])
                validator='last-modified'
                headers['If-Unmodified-Since']=observed['last-modified']
            result['selected_identity_validator']=validator
            result['head_admitted']=True
        seal(out/'head.json',result)
        delay=spec['network']['minimum_serial_seconds_between_requests']-(monotonic()-request_start)
        if delay>0:
            sleep(delay)
        result['action']='GET'
        result['get_requests']=1
        with opener.open(Request(CENSUS,method='GET',headers=headers),timeout=22) as g:
            seen=exact_headers(g)
            result['get']=seen
            require(g.status==200 and g.geturl()==CENSUS,'GET status or request URL changed')
            require_pdf(seen)
            require(seen[validator]==observed[validator],'HEAD/GET validator differs on the official object')
            stamped=seen['content-length']
            require(stamped is None or int(stamped)==length,'GET length is inconsistent with admitted HEAD')
            body,over=bounded_read(g,min(cap,length+1))
            result['body_bytes_read']=len(body)
            require(not over and len(body)==length and body.startswith(b'%PDF-') and b'%%EOF' in body[-4096:],
                    'streamed length, PDF magic or terminal record mismatches the admitted file')
            result['body_sha256']=sha256(body).hexdigest()
            with (out/'census-2017-manual.pdf').open('xb') as f:
                f.write(body)
        result['get_admitted']=True
        result['action']='publisher_bytes_verified_for_internal_edition_check'
    except (HTTPError,URLError,ValueError,OSError) as e:
        result['stop_reason']=str(e)[:240]
        result['error_type']=type(e).__name__
        result['http_status']=getattr(e,'code',None)
    seal(out/'transport.json',result)
    return result


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('--output',type=Path,required=True)
    args=a.parse_args()
    print(stable_json(acquire(args.output)).decode(),end='')
