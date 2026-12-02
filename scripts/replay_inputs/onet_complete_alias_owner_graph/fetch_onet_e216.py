"""E216 exactly two sealed conditional publisher text captures, with no ZIP or alternate route."""
from argparse import ArgumentParser
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
import re
from time import monotonic,sleep
from urllib.error import HTTPError,URLError
from urllib.request import Request,build_opener,HTTPRedirectHandler

ROOT=Path(__file__).resolve().parent
PATHS={'Job Titles.txt':'https://www.onetcenter.org/dl_files/database/db_30_3_text/Job%20Titles.txt',
       'Occupation Data.txt':'https://www.onetcenter.org/dl_files/database/db_30_3_text/Occupation%20Data.txt'}
PIN='6c60e28e6aa1ba01e57da374362502125762b6f500956db1c8a20b405604cdb3'
UA='KAM public occupational taxonomy research (https://github.com/Jibby2k1/KAM)'


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None


def require(ok,note):
    if not ok:
        raise ValueError(note)


def sha(raw):
    return sha256(raw).hexdigest()


def frozen_json(path,pin=None):
    raw=path.read_bytes()
    require(pin is None or sha(raw)==pin,'unexpected input pin')
    return json.loads(raw)


def encode(data):
    return (json.dumps(data,indent=2,sort_keys=True,ensure_ascii=True,allow_nan=False)+'\n').encode()


def save(path,data):
    with path.open('xb') as f:
        f.write(encode(data))


def read_counted(stream,cap):
    data=bytearray()
    while len(data)<cap:
        chunk=stream.read(min(65536,cap-len(data)))
        if not chunk:
            return data,False
        data.extend(chunk)
    return data,True


def acquire(dest):
    plan=frozen_json(ROOT/'design.json')
    pre=frozen_json(ROOT/'dedicated-schema-preflight.json',PIN)
    require(pre['admitted_for_future_bounded_body_review'] and pre['data_bytes']==0 and
            plan['preflight_sha256']==PIN and set(pre['dataset_heads'])==set(PATHS),'metadata or route boundary differs')
    cap=plan['network']['maximum_total_bytes']
    require(0<pre['future_pending_exact_text_bytes']+2<cap==5*1024*1024 and
            dest.stat().st_mode&0o077==0 and not list(dest.iterdir()),'unexpected scope or output boundary')
    receipt={'study':plan['study'],'preflight_sha256':PIN,'maximum_bytes':cap,'get_attempts':0,'body_bytes_read':0,
             'bulk_archives':0,'retries':0,'objects':{},'errors':[],'transport_complete':False,
             'model_rows_or_outcomes_opened':0,'data_affiliation':'USDOL/ETA O*NET 30.3 CC BY 4.0'}
    last=-1000.
    opener=build_opener(NoRedirect())
    for name,url in PATHS.items():
        stamped=pre['dataset_heads'][name]
        expected=stamped['headers']
        n=int(expected['content-length'])
        etag=expected['etag']
        require(stamped['url']==url and stamped['validator']=='etag' and re.fullmatch(r'"[^"\r\n]+"',etag)
                and 0<n+1<cap-receipt['body_bytes_read'],'required exact source ETag, URL or size absent')
        headers={'User-Agent':UA,'Accept-Encoding':'identity','Accept':'text/plain','If-Match':etag}
        delay=plan['network']['minimum_seconds_between_requests']-(monotonic()-last)
        if delay>0:
            sleep(delay)
        last=monotonic()
        receipt['get_attempts']+=1
        observed={}
        status=None
        try:
            with opener.open(Request(url,method='GET',headers=headers),timeout=22) as response:
                status=response.status
                observed={k:response.headers.get(k) for k in ('etag','content-type','content-length','content-encoding','last-modified')}
                declared=observed['content-length']
                require(response.geturl()==url and status==200 and observed['etag']==etag
                        and observed['content-encoding'] in (None,'identity')
                        and response.headers.get_content_type()=='text/plain'
                        and (declared is None or int(declared)==n),'publisher response ETag, size, scope or type differs')
                raw,over=read_counted(response,n+1)
                receipt['body_bytes_read']+=len(raw)
                require(not over and len(raw)==n,'exact streamed identity size changed')
                receipt['objects'][name]={'url':url,'strong_etag':etag,'headers':observed,'status':status,
                                          'size':len(raw),'sha256':sha(raw)}
                with (dest/name).open('xb') as sink:
                    sink.write(raw)
        except(HTTPError,URLError,HTTPException,ValueError,OSError) as error:
            receipt['errors'].append({'artifact':name,'http_status':getattr(error,'code',status),'observed':observed,
                                      'issue':str(error)[:220],'type':type(error).__name__})
            break
    receipt['transport_complete']=set(receipt['objects'])==set(PATHS) and not receipt['errors']
    save(dest/'transport.json',receipt)
    return receipt


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    print(encode(acquire(a.output)).decode(),end='')
