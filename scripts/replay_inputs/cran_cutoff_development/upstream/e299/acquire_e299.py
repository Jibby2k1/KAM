"""Verify pinned official CRAN action RDS twice and report only aggregate source evidence."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from hashlib import sha256
from pathlib import Path
import re
import signal
from time import monotonic,sleep
from urllib.error import HTTPError,URLError
from urllib.request import HTTPRedirectHandler,ProxyHandler,Request,build_opener

from action_census_e299 import project
from xdr_e299 import Unsupported

STUDY='kam-e299-cran-native-actions-aggregate-v1'
PROTOCOL='100f2b070f8b2c54ff5b8d26f0260591ba0b4a010dd2d7a7997c9aa79b76f9bf'
E296='97a6d7b2400fe55ae4cb79ea2899053bd64913711dbe3b64b9d0276a1ab697d3'
URL='https://www.R-project.org/nosvn/actions/actions.rds'
EXPECTED=2340748
CAP=8<<20
MAX_SECONDS=45
GET_SECONDS=18
MIME={'text/plain','application/octet-stream','application/x-r-data','application/x-rds','application/gzip',
      'application/x-gzip','application/x-xz','application/x-bzip2'}
AGENT='KAM-CRAN-Native-Actions/1.0 (+https://github.com/Jibby2k1/KAM)'


class Stop(Exception):
    pass


def need(ok, reason):
    if not ok:
        raise Stop(reason)


def pin(raw):
    return sha256(raw).hexdigest()


def packed(obj):
    return (json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=True)+'\n').encode()


@dataclass(frozen=True)
class Expect:
    length: int
    etag: str
    last_modified: str


def read_expect(path):
    raw=path.read_bytes()
    need(len(raw)<=8192 and pin(raw)==E296,'prior_head_receipt_identity_changed')
    paper=json.loads(raw)
    need(paper['study']=='kam-e296-cran-exact-head-recheck-v1' and paper['source_url']==URL and
         paper['qualified_two_head_representation_candidate'] is True and paper['head_requests']==2 and
         paper['body_bytes']==paper['body_requests']==paper['native_rows']==0 and len(paper['observations'])==2,
         'E296_not_two_independent_header_pins')
    projections=[entry['header_projection'] for entry in paper['observations']
                 if entry['status']==200 and entry['exact_url'] is True and entry['header_projection']['admitted'] is True]
    need(len(projections)==2 and projections[0]==projections[1],'E296_response_representations_differ')
    h=projections[0]
    need(h['length']==EXPECTED and h['encoding']=='identity' and h['media_type'] is None and
         bool(re.fullmatch(r'"[!#-~]+"',h['etag'])) and bool(h['last_modified']) and 2*(h['length']+1)<=CAP,
         'prior_head_pin_outside_E299_transport_envelope')
    return Expect(h['length'],h['etag'],h['last_modified'])


def selected(h,key,optional=False,default=None):
    vals=h.get_all(key,[])
    need(len(vals)==1 or optional and not vals,'ambiguous_or_missing_required_GET_header')
    return vals[0] if vals else default


def admit(got,wanted):
    need(got.status==200 and got.geturl()==URL,'unexpected_GET_status_or_redirect')
    h=got.headers
    need(selected(h,'ETag')==wanted.etag and selected(h,'Last-Modified')==wanted.last_modified and
         selected(h,'Content-Encoding',optional=True,default='identity')=='identity',
         'GET_validator_or_encoding_differs')
    length=selected(h,'Content-Length',optional=True)
    need(length is None or length==str(wanted.length),'GET_declared_length_conflicts')
    media=selected(h,'Content-Type',optional=True)
    need(media is None or h.get_content_type() in MIME,'unexpected_GET_media_type')
    return {'content_length_header_present':length is not None,'content_type_header_present':media is not None,
            'strong_validator_and_last_modified_equal':True,'encoding_identity':True}


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


def expired(*unused):
    raise TimeoutError('bounded request elapsed')


def body_exact(stream,wanted,receipt):
    data=bytearray()
    while len(data)<=wanted:
        fragment=stream.read(min(65536,wanted+1-len(data)))
        receipt['body_bytes']+=len(fragment)
        if not fragment:
            break
        data.extend(fragment)
    need(len(data)==wanted,'GET_streamed_length_differs')
    return data


def one(client,wanted,receipts,remaining):
    cap=min(GET_SECONDS,remaining)
    need(cap>0,'wall_clock_cap_before_next_request')
    row={'request_number':len(receipts)+1,'body_bytes':0}
    receipts.append(row)
    old=signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,cap)
    try:
        req=Request(URL,method='GET',headers={'Accept-Encoding':'identity','If-Match':wanted.etag,'User-Agent':AGENT})
        with client.open(req,timeout=cap) as got:
            row['status']=got.status
            row['head_identity_checks']=admit(got,wanted)
            raw=body_exact(got,wanted.length,row)
            row['sha256']=pin(raw)
            return raw
    except HTTPError as err:
        row['status']=err.code
        err.close()
        raise Stop('publisher_precondition_rejected' if err.code==412 else 'official_HTTP_transport_stop') from None
    except (URLError,TimeoutError,OSError) as err:
        row['transport_exception_class']=type(err).__name__
        raise Stop('bounded_GET_network_stop') from None
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old)


def capture(wanted,receipts):
    client=build_opener(ProxyHandler({}),RejectRedirect())
    start=monotonic()
    first=one(client,wanted,receipts,MAX_SECONDS)
    sleep(max(0,2-(monotonic()-start)))
    second=one(client,wanted,receipts,MAX_SECONDS-(monotonic()-start))
    need(receipts[0]['sha256']==receipts[1]['sha256'] and first==second and
         sum(r['body_bytes'] for r in receipts)==2*wanted.length,'independent_GET_bodies_differ')
    return first


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--head-receipt',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args()
    need(pin(Path(__file__).with_name('PROTOCOL_E299.md').read_bytes())==PROTOCOL,'registered_protocol_changed')
    need(a.output.parent.stat().st_mode&0o077==0 and not a.output.exists(),'new_owner_only_receipt_required')
    wanted=read_expect(a.head_receipt)
    calls=[]
    data=None
    state=None
    err=None
    matched=False
    try:
        data=capture(wanted,calls)
        matched=True
    except Stop as exc:
        err=exc.args[0]
    if matched:
        try:
            state=project(data)
        except (Unsupported,ValueError,MemoryError,OverflowError,EOFError,OSError) as exc:
            # Only the exception class and a generic scope label may cross the boundary.
            err='unsupported_inert_source_or_projection_shape'
            shape_error_class=type(exc).__name__
        else:
            shape_error_class=None
    else:
        shape_error_class=None
    del data
    result={'study':STUDY,'status':'official_action_source_census_complete' if state is not None else 'official_action_source_stop',
            'failure':err,'safe_parser_exception_class':shape_error_class,'transport_receipts':calls,
            'network_GETs':len(calls),'received_bytes':sum(x['body_bytes'] for x in calls),
            'two_exact_GET_bodies_match':matched,'native_projection':state,'source_url':URL,
            'e296_receipt_sha256':E296,'protocol_sha256':PROTOCOL,'raw_or_decoded_native_payloads_written':0,
            'distribution_bytes_opened':0,'source_packages_executed':0,'typed_cutoff_pairs':0,
            'test_or_model_runs':0,'cluster_transfers':0}
    byte_result=packed(result)
    with a.output.open('xb') as stream:
        stream.write(byte_result)
    a.output.chmod(0o600)
    print(packed({'status':result['status'],'sha256':pin(byte_result),'failure':err}).decode(),end='')


if __name__=='__main__':
    main()
