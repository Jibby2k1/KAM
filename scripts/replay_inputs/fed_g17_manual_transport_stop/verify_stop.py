"""Audit the immutable zero-byte E213 official PDF stop and prior bank custody."""
from argparse import ArgumentParser
from email.utils import parsedate_to_datetime
from hashlib import sha256
import io
import json
from pathlib import Path

from fetch_manual import bounded_read, stable_json

FINAL_PIN='afdb77102ad3f45786e44355212fa58691cd2197c2205ea0b8fb8ac50bc409f6'


def verified(path,pin):
    data=path.read_bytes()
    if sha256(data).hexdigest()!=pin:
        raise ValueError('Metadata or study custody digest differs')
    return data


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--e208',type=Path,required=True)
    a=p.parse_args()
    spec=json.loads((a.root/'design.json').read_bytes())
    terminal=json.loads(verified(a.root/'private-source'/'transport.json',FINAL_PIN))
    head=json.loads((a.root/'private-source'/'head.json').read_bytes())
    gate=json.loads(verified(a.e208/'gate-a.json',spec['e208_gate_a_sha256']))
    verified(a.e208/'private-input'/'five-digit-bank.json',spec['e208_preregistered_bank_sha256'])
    verified(a.e208/'verified-source-status.json',spec['e208_transport_stops_and_verified_status_sha256'])
    verified(a.e208/'public-e208'/'SHA256SUMS',spec['e208_gate_protocol_sha256'])
    assert terminal['route']==head['route']==spec['publisher_url'] and terminal['head']==head['head']
    assert terminal['head_requests']==terminal['get_requests']==1 and terminal['retries']==0
    assert terminal['stop_reason']=='HEAD/GET validator differs on the official object'
    assert terminal['head_admitted'] and not terminal['get_admitted'] and terminal['body_bytes_read']==0
    assert terminal['get']['etag'] is terminal['head']['etag'] is None
    assert terminal['get']['content-type']==terminal['head']['content-type']=='application/pdf'
    hlen=int(terminal['head']['content-length'])
    assert 0<hlen==7693624<spec['network']['maximum_bytes'] and terminal['get']['content-length'] is None
    when=[parsedate_to_datetime(terminal[k]['last-modified']) for k in ('head','get')]
    delta=abs(int((when[1]-when[0]).total_seconds()))
    assert delta==13 and not (a.root/'private-source'/'census-2017-manual.pdf').exists()
    for examples,size,cap_reached in ((b'x'*3,4,False),(b'x'*4,4,True),(b'x'*5,4,True)):
        data,over=bounded_read(io.BytesIO(examples),size)
        assert len(data)==min(len(examples),size) and over is cap_reached
    print(stable_json({'study':spec['study'],'publisher_head_advertised_bytes':hlen,'head_get_last_modified_gap_seconds':delta,
          'official_requests':2,'get_requests':1,'bytes_read':0,'retries':0,'transport_validator_match':False,
          'official_workbook_routes_reopened':0,'native_eda_rows_opened':0,
          'original_e208_code_bank_preserved':True,'prior_gate_a_candidate_phases':gate['capacity'],
          'pdf_internal_edition_parse_performed':False,'taxonomy_ownership_gate_evaluated':False,
          'generated_cap_boundary_checks':3}).decode(),end='')


if __name__=='__main__':
    main()
