"""Read the two bounded, frozen official action object heads without reading a body."""

from argparse import ArgumentParser
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import signal
from time import monotonic,sleep
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

STUDY='kam-e295-official-cran-actions-headers-v1'
URL='https://www.R-project.org/nosvn/actions/actions.rds'
PROTOCOL='9aa70dd839603d69c27230062133b72dbb5b3b38c97cc964dfdbba62e5b53733'
MAX_SIZE=8*1024*1024
ALLOW_TYPES={'text/plain','application/octet-stream','application/x-r-data','application/x-rds',
             'application/gzip','application/x-gzip','application/x-xz'}
AGENT='KAM-CRAN-Publish-Clock/1.0 (+https://github.com/Jibby2k1/KAM)'


def pin(raw):
    return sha256(raw).hexdigest()


def pack(report):
    return (json.dumps(report,sort_keys=True,separators=(',',':'),ensure_ascii=True)+'\n').encode()


def need(ok,message):
    if not ok:
        raise ValueError(message)


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kw):
        return None


def stopped(*_):
    raise TimeoutError('head wall deadline')


def parsed(fields,key):
    values=fields.get_all(key,[])
    return values[0] if len(values)==1 else None


def header_subset(fields):
    out={k:parsed(fields,k) for k in ('Content-Type','Content-Length','ETag','Last-Modified','Content-Encoding')}
    return {'mime':fields.get_content_type() if out['Content-Type'] else None,'length':out['Content-Length'],
            'etag':out['ETag'],'last_modified':out['Last-Modified'],
            'encoding':out['Content-Encoding'] if fields.get_all('Content-Encoding') else 'identity'}


def admissible(src):
    size=src['length']
    try:
        stamp=parsedate_to_datetime(src['last_modified'])
        dated=stamp.utcoffset() is not None
    except (AttributeError,IndexError,TypeError,ValueError):
        dated=False
    return (src['encoding']=='identity' and src['mime'] in ALLOW_TYPES and isinstance(size,str) and
            bool(re.fullmatch(r'[0-9]{1,8}',size)) and 0<int(size)<=MAX_SIZE and
            isinstance(src['etag'],str) and bool(re.fullmatch(r'"[!#-~]+"',src['etag'])) and dated)


def status(rows):
    same=len(rows)==2 and all(row.get('status')==200 and row.get('exact_url') is True and 'headers' in row
                          for row in rows) and rows[0]['headers']==rows[1]['headers'] and admissible(rows[0]['headers'])
    return bool(same)


def ask(client,timeout):
    request=Request(URL,method='HEAD',headers={'Accept-Encoding':'identity','User-Agent':AGENT})
    old=signal.signal(signal.SIGALRM,stopped)
    signal.setitimer(signal.ITIMER_REAL,timeout)
    try:
        with client.open(request,timeout=timeout) as got:
            return {'status':got.status,'exact_url':got.geturl()==URL,'headers':header_subset(got.headers)}
    except HTTPError as err:
        code=err.code
        err.close()
        return {'status':code,'exact_url':False}
    except (URLError,OSError,TimeoutError) as err:
        return {'error_class':type(err).__name__}
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old)


def run(output):
    plan=Path(__file__).with_name('PROTOCOL_E295.md')
    need(pin(plan.read_bytes())==PROTOCOL,'E295 preregistration changed')
    need(output.parent.stat().st_mode&0o077==0 and not output.exists(),'expected fresh owner-local receipt')
    client=build_opener(ProxyHandler({}),RejectRedirect())
    started=monotonic()
    rows=[ask(client,10)]
    if rows[0].get('status')==200 and rows[0].get('exact_url') and admissible(rows[0]['headers']):
        sleep(2)
        remain=28-(monotonic()-started)
        if remain>0:
            rows.append(ask(client,min(remain,10)))
    okay=status(rows)
    acceptance={'study':STUDY,'source_url':URL,'status':'head_candidate_qualified' if okay else 'head_candidate_stop',
                'head_requests':len(rows),'head_receipts':rows,'head_protocol_sha256':PROTOCOL,
                'publisher_version_retrieval_committed':None,'publish_semantics_documented':True,
                'action_clock_timezone_status':'requires_independent_source_or_native_explicit_epoch_or_offset',
                'native_time_extent_status':'cannot_infer_from_headers',
                'body_gets':0,'body_bytes_read':0,'native_row_reads':0,'distribution_bytes_opened':0}
    receipt=pack(acceptance)
    with output.open('xb') as f:
        f.write(receipt)
    output.chmod(0o600)
    print(pack({'status':acceptance['status'],'heads':len(rows),'safe_sha256':pin(receipt)}).decode(),end='')


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)


if __name__=='__main__':
    main()
