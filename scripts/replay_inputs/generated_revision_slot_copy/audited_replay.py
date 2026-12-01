#!/usr/bin/env python3
"""Audit split calls while reproducing the sealed generated experiment."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('freeze','fit','score'));p.add_argument('work',type=Path);p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
source=Path(__file__).with_name('run_study.py')
spec=importlib.util.spec_from_file_location('frozen_slot_copy_audit',source)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
seen={}; authenticated=False
base_open=r.materialize; base_seal=r.seal_check

def authenticate(*args):
    global authenticated
    sealed=base_seal(*args)
    assert len(sealed['components'])==9
    authenticated=True
    return sealed

def audit_materialize(proto,fixture,partition,name,visits,*,approved_test=False):
    assert (a.phase=='fit' and name in ('train','development') and not approved_test) or (
        a.phase=='score' and authenticated and name=='test' and approved_test)
    assert name not in seen
    seen[name]=len(partition['episodes'])
    return base_open(proto,fixture,partition,name,visits,approved_test=approved_test)

r.materialize=audit_materialize;r.seal_check=authenticate
sys.argv=[str(source),a.phase,str(a.work),'--code-root',str(a.code_root)];r.main()
if a.phase=='fit': assert seen=={'train':32,'development':16} and not authenticated
if a.phase=='score': assert seen=={'test':32} and authenticated
if a.phase=='freeze': assert not seen and not authenticated
(a.work/f'access-{a.phase}.json').write_text(json.dumps({'phase':a.phase,'episodes':seen,'checkpoints_authenticated':authenticated},sort_keys=True)+'\n')
