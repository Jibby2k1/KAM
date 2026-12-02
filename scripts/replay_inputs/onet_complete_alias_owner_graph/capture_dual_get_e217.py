"""E217 two ordinary HTTPS requests per exact named source, without interpreting any row values."""
from argparse import ArgumentParser
from http.client import HTTPException
from pathlib import Path
from time import monotonic,sleep
from urllib.error import HTTPError,URLError
from urllib.request import Request,build_opener

from fetch_onet_e216 import NoRedirect, PATHS, PIN, ROOT, UA, encode, frozen_json, require, save, sha
from qualify_onet_e216 import HEADERS

STOP_PIN='eeaf28ae0ba01bbbd6caa13147ba4a251de5eb2af9553d91cea5f6daac6cb1a3'


def header_and_physical_count(payload,label):
    newline=payload.find(b'\n')
    require(0<newline<4096,'invalid publisher TSV header extent')
    header=payload[:newline].removesuffix(b'\r').removeprefix(b'\xef\xbb\xbf')
    require(header==b'\t'.join(x.encode('ascii') for x in HEADERS[label]),'published header differs')
    return payload.count(b'\n')-1+int(not payload.endswith(b'\n'))


def body_under_cap(response,ceiling,receipt):
    payload=bytearray()
    while len(payload)<ceiling:
        allowed=min(65536,ceiling-len(payload))
        chunk=response.read(allowed)
        if not chunk:
            return payload,False
        receipt['body_bytes']+=len(chunk)
        payload.extend(chunk)
    return payload,True


def capture(dest):
    lock=frozen_json(ROOT/'dual_get_plan.json')
    policy=frozen_json(ROOT/'design.json')
    pre=frozen_json(ROOT/'dedicated-schema-preflight.json',PIN)
    stop=frozen_json(ROOT/'preserved-e216-stop.json',STOP_PIN)
    require(sha((ROOT/'SOURCE_EXECUTION.sha256').read_bytes())==lock['e216_original_execution_manifest_sha256']
            and stop['body_bytes_read']==0 and stop['errors'][0]['http_status']==412
            and lock['e216_transport_stop_sha256']==STOP_PIN and policy['preflight_sha256']==PIN
            and pre['admitted_for_future_bounded_body_review'] and pre['data_bytes']==0,
            'original frozen source basis changed')
    require(lock['maximum_total_bytes']==6*1024*1024 and lock['pass_count']==2 and
            lock['maximum_requests']==4 and set(lock['maximum_bytes_per_response'])==set(PATHS)
            and 2*sum(lock['maximum_bytes_per_response'].values())<lock['maximum_total_bytes'],
            'new public source budget differs from the bounded scope')
    require(dest.stat().st_mode&0o077==0 and not list(dest.iterdir()),'need a new owner-only transport destination')
    record={'study':lock['study'],'literal_e216_precondition_stop_sha256':STOP_PIN,'get_requests':0,
            'body_cap_bytes':lock['maximum_total_bytes'],'body_bytes':0,'passes':{'1':{},'2':{}},
            'body_decoded_values_before_both_byte_matches':0,'retries':0,'errors':[],
            'exact_named_official_sources_both_repeated_bytes':False,'no_other_routes_attempted':True}
    last=-1000.
    stopped=False
    for attempt in (1,2):
        for label,url in PATHS.items():
            require(pre['dataset_heads'][label]['url']==url and lock['get_preconditions']==0,
                    'unexpected named publisher endpoint or residual precondition')
            delay=lock['minimum_seconds_between_requests']-(monotonic()-last)
            if delay>0:
                sleep(delay)
            last=monotonic()
            record['get_requests']+=1
            cap=min(lock['maximum_bytes_per_response'][label],lock['maximum_total_bytes']-record['body_bytes'])
            headers={'User-Agent':UA,'Accept-Encoding':'identity','Accept':'text/plain','Connection':'close',
                     'Cache-Control':'no-cache'}
            status=None
            try:
                # New opener and connection per request. The response origin can use a publisher cache.
                with build_opener(NoRedirect()).open(Request(url,method='GET',headers=headers),timeout=22) as response:
                    status=response.status
                    names=('etag','last-modified','content-length','content-type','content-encoding','age','date')
                    h={k:response.headers.get(k) for k in names}
                    require(response.geturl()==url and status==200 and response.headers.get_content_type()=='text/plain'
                            and h['content-encoding'] in (None,'identity'),'same named official text endpoint failed')
                    length=int(h['content-length']) if h['content-length'] is not None else None
                    require(cap>0 and (length is None or 0<length<cap),'announced body too large or empty')
                    raw,cap_reached=body_under_cap(response,cap,record)
                    require(not cap_reached and raw and (length is None or length==len(raw)),'decoded body too large, empty or mismatched')
                    digest=sha(raw)
                    rows=header_and_physical_count(raw,label)
                    require(rows==policy['expected_source_rows'][label],'official row count differs')
                    result={'url':url,'status':status,'headers':h,'observed_bytes':len(raw),'sha256':digest,
                            'expected_ordered_tsv_header':True,'physical_rows_excluding_header':rows}
                    record['passes'][str(attempt)][label]=result
                    if attempt==1:
                        with (dest/label).open('xb') as out:
                            out.write(raw)
                    else:
                        first=record['passes']['1'][label]
                        require(first['sha256']==digest and first['observed_bytes']==len(raw) and
                                (dest/label).read_bytes()==raw,'two separate official responses differ by content')
            except(HTTPError,URLError,HTTPException,ValueError,OSError) as error:
                record['errors'].append({'pass':attempt,'artifact':label,'status':getattr(error,'code',status),
                                         'type':type(error).__name__,'reason':str(error)[:190]})
                stopped=True
                break
        if stopped:
            break
    record['exact_named_official_sources_both_repeated_bytes']=not stopped and all(set(x)==set(PATHS) for x in record['passes'].values())
    save(dest/'transport.json',record)
    return record


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    print(encode(capture(a.output)).decode(),end='')
