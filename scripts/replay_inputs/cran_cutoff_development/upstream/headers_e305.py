"""Bounded exact header-only CRAN aggregate metadata preflight."""
from argparse import ArgumentParser
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import signal
from time import monotonic,sleep
from urllib.error import HTTPError,URLError
from urllib.request import HTTPRedirectHandler,ProxyHandler,Request,build_opener

STUDY='kam-e305-cran-aggregate-membership-feasibility-v1'
PROTOCOL='0966199b1ec1d2faab6f83b58ab684358d2d8501df2ed13e76356ae5e40ad1fd'
PREFIX='https://cran.r-project.org/src/contrib/Meta/'
CAP={'archive':8<<20,'current':3<<20}
NAMES=('archive','current')
MEDIA={'text/plain','application/octet-stream','application/x-r-data','application/x-rds','application/gzip',
       'application/x-gzip','application/x-xz','application/x-bzip2'}
AGENT='KAM-CRAN-Bulk-Membership/1.0 (+https://github.com/Jibby2k1/KAM)'


def digest(raw):
    return sha256(raw).hexdigest()


def pack(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True)+'\n').encode()


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def url(file):
    require(file in NAMES,'only exact R Core member routes')
    return PREFIX+file+'.rds'


def scope():
    require(digest(Path(__file__).with_name('PROTOCOL_E305.md').read_bytes())==PROTOCOL,'frozen transport protocol changed')


def awake(*_):
    raise TimeoutError('bounded official request time')


def only_header(headers,key):
    fields=headers.get_all(key,[])
    require(len(fields)<=1,'repeated transport header')
    return fields[0] if fields else None


def project(headers):
    keys=('Content-Length','ETag','Last-Modified','Content-Encoding','Content-Type')
    v={key:only_header(headers,key) for key in keys}
    raw_len=v['Content-Length']
    sane=isinstance(raw_len,str) and bool(re.fullmatch(r'[0-9]{1,8}',raw_len))
    return {'length':int(raw_len) if sane else None,'etag':v['ETag'],'last_modified':v['Last-Modified'],
            'encoding':v['Content-Encoding'] or 'identity','type':headers.get_content_type() if v['Content-Type'] else None}


def qualified(body,file):
    t=body['projection']
    try:
        stamp=parsedate_to_datetime(t['last_modified'])
        aware=stamp.utcoffset() is not None
    except (AttributeError,IndexError,TypeError,ValueError):
        aware=False
    return body['status']==200 and body['exact_url'] and type(t['length']) is int and 0<t['length']<=CAP[file] and (
        t['type'] is None or t['type'] in MEDIA) and t['encoding']=='identity' and aware and isinstance(t['etag'],str) and (
        re.fullmatch(r'"[!#-~]+"',t['etag']) is not None)


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):
        return None


class Client:
    def __init__(self,maximum,seconds):
        self.started=monotonic()
        self.last=None
        self.seconds=seconds
        self.max=maximum
        self.rows=[]
        self.client=build_opener(ProxyHandler({}),RejectRedirect())

    def fetch(self,role,method,writer,fields=None):
        if self.last is not None:
            sleep(max(0,1-(monotonic()-self.last)))
        now=monotonic()
        maximum=60 if method=='HEAD' else 90
        bound=min(self.seconds,maximum-(now-self.started))
        require(len(self.rows)<self.max and bound>0,'fixed request and elapsed limit')
        row={'object_role':role,'method':method}
        self.rows.append(row)
        self.last=now
        req=Request(url(role),method=method,headers={'User-Agent':AGENT,'Accept-Encoding':'identity',**(fields or {})})
        prior=signal.signal(signal.SIGALRM,awake)
        signal.setitimer(signal.ITIMER_REAL,bound)
        try:
            with self.client.open(req,timeout=bound) as got:
                row.update({'status':got.status,'exact_url':got.geturl()==url(role),'projection':project(got.headers)})
                return writer(row,got)
        except HTTPError as err:
            row['status']=err.code
            err.close()
            raise ValueError('official_http_status_stop') from None
        except (URLError,TimeoutError,OSError) as exc:
            row['network_exception_class']=type(exc).__name__
            raise ValueError('bounded_official_network_stop') from None
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,prior)

    def head(self,role):
        return self.fetch(role,'HEAD',lambda row,_:row)


def run(a):
    scope()
    require(a.output.parent.stat().st_mode&0o077==0 and not a.output.exists(),'fresh owner-only output required')
    client=Client(4,12)
    eligible={}
    error=None
    try:
        for role in NAMES:
            first=client.head(role)
            require(qualified(first,role),'initial HEAD does not admit representation')
            second=client.head(role)
            require(qualified(second,role) and first['projection']==second['projection'],'independent HEAD identity differs')
            eligible[role]=first['projection']
    except ValueError as e:
        error=e.args[0]
    safe={'study':STUDY,'phase':'HEAD_only','protocol_sha256':PROTOCOL,
          'status':'aggregate_header_scope_qualified' if error is None else 'aggregate_header_scope_stop',
          'failure':error,'requests':client.rows,'pins':eligible,'body_requests':0,'body_bytes':0,
          'distribution_bytes':0,'metadata_body_caps':CAP,'action_body_reads':0,'native_rows_opened':0}
    raw=pack(safe)
    with a.output.open('xb') as out:
        out.write(raw)
    a.output.chmod(0o600)
    print(pack({'status':safe['status'],'safe_sha256':digest(raw),'calls':len(client.rows),'qualified_roles':len(eligible)}).decode(),end='')


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())


if __name__=='__main__':
    main()
