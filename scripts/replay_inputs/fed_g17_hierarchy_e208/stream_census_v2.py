"""Bounded E208 transport amendment for the exact original two official metadata XLSX paths."""
from argparse import ArgumentParser
from email.utils import parsedate_to_datetime
import io
import json
from pathlib import Path
from http.client import HTTPException
import re
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener
from zipfile import BadZipFile

from census_transport import NoRedirect, USER_AGENT, WORKBOOK_MIME, response_headers, validate_zip
from inspect_five_digit_archive import HERE, canonical_json, check, fingerprint, sealed_json

HEAD_PIN='246a64243d73af02661ec5d8f6a2596cd0fb721a7517490b0efa3336e0aae1e7'
AMENDMENT_PIN='b3639b0611f0bc19767f5d57bc106cdf03270814adc07546b7f3df0e4a7ca43b'
CORRECTION_PIN='0d9ddcc4fc2f25659701e2e24b2ac4097dfce62614b0715e5dcac782ecc39946'
PREVIOUS_PIN='31aeae38ad8b73f4bd633b16dfa9d655a5ed0896ba2a59332c393f7977ae08a2'
INDEX='official_2017_us_alphabetic_index'
STRUCTURE='official_2017_us_complete_structure'


def metadata(h,cap):
    check((h['content-type'] or '').split(';')[0].casefold()==WORKBOOK_MIME and h['content-encoding'] in (None,'identity'),
          'official response MIME differs or is not byte-identical identity encoding')
    announced=h['content-length']
    check(announced is None or re.fullmatch(r'[0-9]+',announced) and int(announced)<cap,
          'announced publisher file length is invalid or over cap')
    if h['last-modified']:
        parsedate_to_datetime(h['last-modified'])
    return int(announced) if announced and int(announced)>0 else None


def bounded_read(response, cap):
    raw=io.BytesIO()
    while raw.tell()<cap:
        chunk=response.read(min(65536,cap-raw.tell()))
        if not chunk:
            return raw.getvalue(),False
        raw.write(chunk)
    return raw.getvalue(),True


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--stage',type=Path,required=True)
    a=p.parse_args()
    spec=json.loads((HERE/'metadata-plan.json').read_bytes())
    check(fingerprint((HERE/'STREAMING_AMENDMENT_DESIGN.sha256').read_bytes())==AMENDMENT_PIN,'unexpected amendment lock')
    check(a.stage.stat().st_mode&0o077==0 and set(spec['census_xlsx_paths'])=={INDEX,STRUCTURE},'bad source or scratch boundary')
    prior=sealed_json(a.stage/'headers.json',HEAD_PIN)
    check(not prior['complete'] and prior['attempts']==2 and prior['new_read_bytes']==0 and set(prior['rows'])=={INDEX}
          and len(prior['errors'])==1 and prior['errors'][0]['artifact']==STRUCTURE and
          prior['errors'][0]['type']=='ValueError' and prior['errors'][0]['http_status'] is None,
          'unexpected admission stop, including publisher denial')
    check(fingerprint((HERE/'INDEX_LENGTH_CORRECTION_DESIGN.sha256').read_bytes())==CORRECTION_PIN,'unexpected index admission correction')
    failed=sealed_json(a.stage/'streamed-intake.json',PREVIOUS_PIN)
    check(not failed['complete'] and failed['body_attempts']==1 and failed['bytes_read']==0 and
          len(failed['errors'])==1 and failed['errors'][0]['artifact']==INDEX and failed['errors'][0]['received_status']==200
          and failed['errors'][0]['observed_headers']['content-length'] is None,'previous state forbids one bounded reattempt')
    original_index=prior['rows'][INDEX]['headers']
    cap=spec['network']
    receipt={'correction_sha256':CORRECTION_PIN,'previous_no_body_get_sha256':PREVIOUS_PIN,'previous_get_count':1,
             'amendment_sha256':AMENDMENT_PIN,'original_head_receipt_sha256':HEAD_PIN,'body_attempts':0,'bytes_read':0,
             'maximum_compressed_body_bytes':cap['total_max_bytes'],'maximum_compressed_per_body_bytes':cap['per_source_max_bytes'],
             'new_routes':0,'authorized_one_bounded_reattempt':True,'further_retries':0,'production_value_bodies_opened':0,'model_outputs_opened':0,'errors':[],
             'objects':{},'complete':False}
    with (a.stage/'streamed-intake-v2.json').open('xb') as result:
        last=-1000.
        opener=build_opener(NoRedirect())
        for id in (INDEX,STRUCTURE):
            url=spec['census_xlsx_paths'][id]
            check(url.startswith('https://www.census.gov/naics/2017NAICS/') and url.endswith('.xlsx'),'unexpected original route')
            remaining=min(cap['total_max_bytes']-receipt['bytes_read'],cap['per_source_max_bytes'])
            headers={'User-Agent':USER_AGENT,'Accept':WORKBOOK_MIME,'Accept-Encoding':'identity'}
            if id==INDEX:
                headers['If-Unmodified-Since']=original_index['last-modified']
            delay=cap['minimum_serial_seconds_between_requests']-(monotonic()-last)
            if delay>0:
                sleep(delay)
            last=monotonic()
            receipt['body_attempts']+=1
            observed={}
            status=None
            try:
                with opener.open(Request(url,headers=headers,method='GET'),timeout=12) as response:
                    status=response.status
                    check(response.geturl()==url and status==200,'wrong origin or non-200 status')
                    observed=response_headers(response)
                    known=metadata(observed,remaining)
                    if id==INDEX:
                        expected_index_size=int(original_index['content-length'])
                        check((known is None or known==expected_index_size) and observed['last-modified']==original_index['last-modified'],
                              'index GET differs from admitted fixed HEAD')
                    data,full=bounded_read(response,remaining)
                    receipt['bytes_read']+=len(data)
                    check(not full and data.startswith(b'PK\x03\x04') and (known is None or len(data)==known)
                          and (id!=INDEX or len(data)==expected_index_size),
                          'body cap exceeded, header/body length disagreement or invalid workbook signature')
                    path=a.stage/(id+'.xlsx')
                    with path.open('xb') as out:
                        out.write(data)
                    validate_zip(path,cap['uncompressed_cap_bytes'])
                    receipt['objects'][id]={'url':url,'status':status,'response_headers':observed,
                                           'announced_valid_length_in_get':known,'observed_bytes':len(data),
                                           'sha256':fingerprint(data)}
            except (HTTPError, URLError, OSError, ValueError, BadZipFile, HTTPException) as error:
                receipt['errors'].append({'artifact':id,'received_status':getattr(error,'code',status),
                                          'observed_headers':observed,'type':type(error).__name__,'detail':str(error)[:200]})
                break
        receipt['complete']=len(receipt['objects'])==2 and not receipt['errors']
        result.write(canonical_json(receipt))
    print(canonical_json(receipt).decode(),end='')


if __name__=='__main__':
    main()
