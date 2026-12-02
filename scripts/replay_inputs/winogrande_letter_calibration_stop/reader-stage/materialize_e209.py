"""Prepare only the E209 source role requested by a verified custody release."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from common import checked, require, write
from prepare_source import open_tokenizer, label_ids, render, geometry_fixture
from release_e209 import add_release, design, pins, release_args


def roles_sha(ids):
    return sha256(json.dumps(ids,ensure_ascii=True,separators=(',',':')).encode()).hexdigest()


def preparation(a):
    cfg,lock,_=design()
    release_args(a,lock)
    start=monotonic()
    scope=checked(a.source_root/'qualification.json',lock['source_qualification_sha256'])
    require(scope['status']=='qualified' and scope['study']==lock['source_study'],'invalid frozen native source release')
    p=scope['private_commitments'][a.role]
    f=checked(a.source_root/a.role/'reader-private'/'source.json',p['blind_source_sha256'])
    rows=f['records']
    n=lock['source_role_rows'][a.role]
    require(f['study']==scope['study'] and f['role']==a.role and f['rows']==len(rows)==n
            and len({r['id'] for r in rows})==n
            and Counter(r['fixed_one_pass_order'] for r in rows)=={'forward':n//2,'mirror':n//2},
            'original blind role count, roster or neutral directions differ')
    tok=open_tokenizer(a.tokenizer,cfg)
    lab=label_ids(tok,cfg)
    require(lab==[362,426] and geometry_fixture(tok,cfg)['generated_unicode_offset_and_mirror_roundtrip'],
            'original E191 tokenizer or marker geometry fixture differs')
    wire=[]; shape=Counter()
    for i,r in enumerate(rows):
        require(set(r)=={'id','snippet','spans','fixed_one_pass_order'},'reader received scorer-only metadata')
        views,_=render(r,tok,cfg,lab)
        require([v['view'] for v in views]==[0,1],'original E191 view assignment differs')
        for v in views:
            shape[str(cfg['bucket_ceilings'][bisect_left(cfg['bucket_ceilings'],len(v['context']))])]+=1
            wire.append({'id':i,**v})
    a.output.mkdir(mode=0o700)
    (a.output/'reader-private').mkdir(mode=0o700)
    context={'study':lock['study'],'role':a.role}
    wire_pin=write(a.output/'reader-private'/'wire.json',{**context,'label_ids':lab,'rows':wire},sync=True)
    seal=write(a.output/'role-source-receipt.json',{**context,'rows':n,'presentations':len(wire),'label_ids':lab,
              'frozen_protocol_pins':pins(),'source_qualification_sha256':lock['source_qualification_sha256'],
              'source_selection_readback_sha256':lock['source_readback_sha256'],'width_buckets':dict(shape),
              'reader_wire_sha256':wire_pin,'qualified_blind_source_sha256':p['blind_source_sha256'],
              'qualified_scorer_sha256':p['gold_attribution_sha256'],'blind_roster_sha256':roles_sha([r['id'] for r in rows]),
              'scorer_labels_opened':False,'offsets_sha256':a.offset_pin,'calibration_decision_sha256':a.dev_pin},sync=True)
    write(a.output/'local-preparation-timing.json',{**context,'role_source_receipt_sha256':seal,
                'source_and_tokenization_seconds':monotonic()-start},sync=True)
    print('E209 role wire receipt',a.role,seal)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=('calibration','held'),required=True)
    for name in ('source-root','tokenizer','output'):
        p.add_argument('--'+name,type=Path,required=True)
    add_release(p)
    import os
    os.umask(0o077)
    preparation(p.parse_args())
