"""Confirm E208 source-only capacity and two authentic zero-byte intake stops."""
from argparse import ArgumentParser
from email.utils import parsedate_to_datetime
from pathlib import Path
import json
import re

from inspect_five_digit_archive import canonical_json, fingerprint, sealed_bytes, sealed_json
from stream_census import bounded_read
from io import BytesIO

GATE_PIN='0a7a23f833a5a0ab36675a167dd0c4d5ddef63efc28d7c0edbb4616b65c833fb'
END_PIN='08d3ae2dd2c1c68df5c0b0d422b9482181b562c31f694a1f6439e128eb208b23'


def verify(root,e187):
    end=sealed_json(root/'private-input/streamed-intake-v2.json',END_PIN)
    first=sealed_json(root/'private-input/streamed-intake.json',end['previous_no_body_get_sha256'])
    head=sealed_json(root/'private-input/headers.json',end['original_head_receipt_sha256'])
    validate_gate=sealed_json(root/'gate-a.json',GATE_PIN)
    regex=re.compile(r'^\s*(.*?) {2,}([a-zA-Z][a-zA-Z0-9@]+) {2,}([0-9]{5})(?: {2,}|\t)',re.M)
    per_release=[]
    for day,pin in sorted(validate_gate['metadata_file_sha256'].items()):
        verified=sealed_bytes(e187/'captured-metadata-v2'/(day+'-series-metadata.txt'),pin).decode('utf-8-sig')
        per_release.append(set((n,ip,' '.join(name.split())) for name,ip,n in regex.findall(verified)))
    full=set.intersection(*per_release)
    assert len(per_release)==10 and len(full)==len(set.union(*per_release))==validate_gate['exact_five_digit_coded_headings_in_archive_union']==42
    assert len({n[:3] for n,_,_ in full})==17
    assert validate_gate['gate_a_passed'] and end['previous_get_count']==1 and end['body_attempts']==first['body_attempts']==1
    assert end['bytes_read']==first['bytes_read']==head['new_read_bytes']==0 and head['attempts']==2
    assert not end['complete'] and not first['complete'] and not head['complete']
    a,=first['errors']
    b,=end['errors']
    accepted=head['rows'][b['artifact']]['headers']
    early, late=a['observed_headers'],b['observed_headers']
    assert early['content-length'] is None and late['content-length']==accepted['content-length']=='509235'
    assert early['last-modified']==accepted['last-modified']!=late['last-modified']
    assert all(r['received_status']==200 for r in (a,b)) and early['etag'] is late['etag'] is accepted['etag'] is None
    changed=abs(int((parsedate_to_datetime(accepted['last-modified'])-parsedate_to_datetime(late['last-modified'])).total_seconds()))
    assert changed==48 and all(not t['objects'] for t in (end,first))
    assert bounded_read(BytesIO(b'a'*4),5)==(b'a'*4,False)
    assert bounded_read(BytesIO(b'a'*5),5)==(b'a'*5,True)
    assert bounded_read(BytesIO(b'a'*9),5)==(b'a'*5,True)
    return {'independent_exact_five_digit_stable_rows':len(full), 'independent_stable_three_digit_families':17,
            'candidate_phase_capacity':validate_gate['capacity'], 'network_requests':4,'body_get_requests':2,
            'body_reads_bytes':0,'census_workbooks_captured':0,'index_reattempt_last_modified_delta_seconds':changed,
            'authorization_status_200_without_source_identity':True,'length_sentinel_cap_fixture_checks':3,
            'exact_metadata_gate_a_passed':True,'alias_taxonomy_gate_evaluated':False,'natural_source_or_gpu_actions':0}


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('--root',type=Path,required=True)
    a.add_argument('--e187',type=Path,required=True)
    ns=a.parse_args()
    print(canonical_json(verify(ns.root,ns.e187)).decode(),end='')
