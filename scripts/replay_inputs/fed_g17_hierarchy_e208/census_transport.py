"""Bounded transport for the two locked official 2017 Census taxonomic workbooks."""
from argparse import ArgumentParser
from email.utils import parsedate_to_datetime
from pathlib import Path
import re
import ssl
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile

from inspect_five_digit_archive import HERE, canonical_json, check, fingerprint, sealed_json

GATE_PIN='0a7a23f833a5a0ab36675a167dd0c4d5ddef63efc28d7c0edbb4616b65c833fb'
WORKBOOK_MIME='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
USER_AGENT='KAM public taxonomy research (https://github.com/Jibby2k1/KAM)'


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def response_headers(res):
    selected=('content-type','content-length','etag','last-modified','content-encoding')
    return {k:res.headers.get(k) for k in selected}


def validate_heads(headers, limit):
    check((headers['content-type'] or '').split(';')[0].casefold()==WORKBOOK_MIME, 'publisher MIME is not exact XLSX metadata')
    count=int(headers['content-length'] or '0')
    check(0<count<=limit and headers['content-encoding'] in (None,'identity'), 'publisher length or transfer encoding unavailable or over cap')
    validator=headers['etag']
    if not validator or not re.fullmatch(r'"[^"\r\n]+"',validator):
        check(headers['last-modified'] is not None, 'publisher gave no strong ETag or last-modified validator')
        parsedate_to_datetime(headers['last-modified'])
    return count


def validate_zip(path, cap):
    with ZipFile(path) as z:
        entries=z.infolist()
        check(len(entries)<=100 and sum(item.file_size for item in entries)<=cap,'OOXML expanded entry ceiling exceeded')
        for entry in entries:
            name=entry.filename
            check(not name.startswith('/') and '..' not in Path(name).parts and '\\' not in name
                  and 'externallinks' not in name.casefold() and 'vbaproject' not in name.casefold()
                  and entry.flag_bits&1==0,'unsupported workbook external references, paths or encryption')
        check('xl/workbook.xml' in z.namelist() and 'xl/_rels/workbook.xml.rels' in z.namelist(),'invalid workbook files')


def main():
    import json
    a=ArgumentParser(description=__doc__)
    a.add_argument('--step',choices=('heads','bodies'),required=True)
    a.add_argument('--stage',type=Path,required=True)
    a.add_argument('--head-pin')
    args=a.parse_args()
    spec=json.loads((HERE/'metadata-plan.json').read_bytes())
    gate=sealed_json(HERE/'gate-a.json',GATE_PIN)
    check(gate['gate_a_passed'] and gate['census_workbooks_fetched']==0,'Fed metadata did not admit publisher taxonomy')
    cap=spec['network']
    check(len(spec['census_xlsx_paths'])==2 and args.stage.stat().st_mode&0o077==0,'unlocked route list or public scratch')
    previous=None
    if args.step=='bodies':
        check(args.head_pin is not None,'body reads require explicit HEAD receipt pin')
        previous=sealed_json(args.stage/'headers.json',args.head_pin)
        check(previous['complete'] and previous['attempts']==2 and not previous['errors'],'required bounded HEAD stage failed')
    out={'step':args.step,'attempts':0,'maximum_requests':2,'maximum_new_read_bytes':(0 if args.step=='heads' else cap['total_max_bytes']),
         'new_read_bytes':0,'rows':{},'errors':[],'complete':False,'private_original_values_opened':0,'retries':0}
    receipt=args.stage/('headers.json' if args.step=='heads' else 'workbook-intake.json')
    with receipt.open('xb') as f:
        opener=build_opener(NoRedirect())
        last=-1000.
        for id,url in spec['census_xlsx_paths'].items():
            locked_prefix='https://www.census.gov/naics/2017NAICS/'
            check(url.startswith(locked_prefix) and not url[len(locked_prefix):].startswith('/') and url.endswith('.xlsx'),
                  'unexpected network origin or non-taxonomic route')
            delay=cap['minimum_serial_seconds_between_requests']-(monotonic()-last)
            if delay>0:
                sleep(delay)
            last=monotonic()
            out['attempts']+=1
            method='HEAD' if args.step=='heads' else 'GET'
            req_heads={'User-Agent':USER_AGENT,'Accept':WORKBOOK_MIME,'Accept-Encoding':'identity'}
            if previous is not None:
                committed=previous['rows'][id]
                h=committed['headers']
                if h['etag'] and not h['etag'].startswith('W/'):
                    req_heads['If-Match']=h['etag']
                else:
                    req_heads['If-Unmodified-Since']=h['last-modified']
            try:
                with opener.open(Request(url,headers=req_heads,method=method),timeout=12) as response:
                    check(response.geturl()==url and response.status==200,'origin URL, response or redirect changed')
                    headers=response_headers(response)
                    length=validate_heads(headers,cap['per_source_max_bytes'])
                    result={'method':method,'url':url,'status':response.status,'headers':headers,'bytes_read':0}
                    if args.step=='bodies':
                        check(headers==committed['headers'] and out['new_read_bytes']+length<=cap['total_max_bytes'],
                              'publisher response metadata changed or acquisition budget exceeded')
                        raw=response.read(length+1)
                        out['new_read_bytes']+=len(raw)
                        check(len(raw)==length,'body length does not match source pin')
                        target=args.stage/(id+'.xlsx')
                        with target.open('xb') as data:
                            data.write(raw)
                        validate_zip(target,cap['uncompressed_cap_bytes'])
                        result.update(bytes_read=len(raw),sha256=fingerprint(raw))
                    out['rows'][id]=result
            except (HTTPError, URLError, OSError, ValueError, ssl.SSLError) as exc:
                out['errors'].append({'artifact':id,'type':type(exc).__name__,
                                      'detail':str(exc)[:200],'http_status':getattr(exc,'code',None)})
                break
        out['complete']=len(out['rows'])==2 and not out['errors']
        f.write(canonical_json(out))
    print(canonical_json(out).decode(),end='')


if __name__=='__main__':
    main()
