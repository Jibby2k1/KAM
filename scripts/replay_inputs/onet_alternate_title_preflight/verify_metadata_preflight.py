"""Recheck the official O*NET 30.3 dataset HEAD and schema preflight receipts offline."""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent
PINS={
    'metadata-preflight.json':'a2727c0d9c78d77272b6ed67a54428f34b90956a065a743f23d5fa9deda0939a',
    'dedicated-schema-preflight.json':'6c60e28e6aa1ba01e57da374362502125762b6f500956db1c8a20b405604cdb3',
}


if __name__=='__main__':
    outputs=[]
    for filename,pin in PINS.items():
        blob=(ROOT/filename).read_bytes()
        assert sha256(blob).hexdigest()==pin
        outputs.append(json.loads(blob))
    original,dedicated=outputs
    assert not original['admitted_for_future_bounded_body_review'] and original['dataset_head_attempts']==0
    assert original['document_attempts']==1 and original['metadata_bytes']==98304 and original['data_bytes']==0
    assert dedicated['admitted_for_future_bounded_body_review'] and dedicated['dataset_head_attempts']==2
    assert dedicated['document_attempts']==2 and dedicated['metadata_bytes']==75549 and dedicated['data_bytes']==0
    assert not dedicated['errors'] and dedicated['original_archive_html_was_not_retried']
    sources=dedicated['dataset_heads']
    assert set(sources)=={'Job Titles.txt','Occupation Data.txt'}
    hashes=set()
    for item in sources.values():
        assert item['url'].startswith('https://www.onetcenter.org/dl_files/database/db_30_3_text/')
        assert item['status']==200 and item['data_bytes_read']==0 and item['validator']=='etag'
        assert item['headers']['content-type']=='text/plain' and re.fullmatch(r'"[^"\r\n]+"',item['headers']['etag'])
        hashes.add(item['headers']['etag'])
    total=sum(int(v['headers']['content-length']) for v in sources.values())
    assert len(hashes)==2 and total==2780387<5*1024*1024
    print(json.dumps({'archived_release_metadata_passed':True,'data_object_heads_with_distinct_strong_etags':2,
                      'combined_announced_data_bytes':total,'data_bytes_opened':0,'data_rows_parsed':0,
                      'preregistered_full_alias_qualification_performed':False,'gpu_or_model_runs':0},sort_keys=True,indent=2))
