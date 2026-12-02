"""Generated-only E209 checks for offset identity, logit seals and held denial."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from common import key, read, require, write
from release_e209 import design, gate, pins
import analyze_e209 as math
import materialize_e209 as material


def arithmetic(cfg,lock):
    raw=np.asarray([[3.,1.],[0.,-3.],[-1.,1.],[1.,1.],[4.,2.],[-3.,1.]])
    y=np.asarray([1.,1.,-1.,1.,1.,-1.])
    forward=np.asarray([True,False,True,False,False,True])
    b=math.means({'test':raw})['test']
    r=math.measures(raw,b,y,forward)
    require(b==7/12 and sorted(r['d'].tolist())==[-2.,-1.,0.,1.,1.,1.5],'label-free offset/gold-difference fixture moved')
    for i,(f,m) in enumerate(raw):
        old=[y[i]*f>0,-y[i]*m>0]
        fixed=[y[i]*(f-b)>0,-y[i]*(m-b)>0]
        k=0 if forward[i] else 1
        require(r['raw_assigned_one_pass'][i]==old[k] and r['corrected_assigned_one_pass'][i]==fixed[k]
                and r['raw_strict_both'][i]==all(old) and r['raw_oracle_any_order'][i]==any(old),
                'selected single-order, strict or any-order behavior diverged')
    tie=math.measures(np.asarray([[2.,0.],[1.,1.]]),2.,np.ones(2),np.asarray([True,False]))
    require(tie['corrected_random_tie'][0] and tie['pooled_tie'][1],'exact tie did not abstain')
    all_checkpoints={key(x):r for x in cfg['checkpoints']}
    match,cal=math.paired(all_checkpoints,lock)
    require(not match['strict_both_replication_passed'] and match['pooled_equal_within_practical_margin']
            and match['raw_pooled']['conditional_95']==[0.,0.] and set(cal)=={'untouched','kam','dot'},
            'paired equality or separate matched hypotheses differ')
    return True


def seal_fixture(tmp,cfg,lock,models):
    n=lock['source_role_rows']['calibration']
    a=SimpleNamespace(role='calibration',source=tmp/'receipt.json',run=tmp/'sealed',output=tmp/'derived-offsets.json')
    a.run.mkdir()
    source_tag={'study':lock['study'],'role':a.role}
    a.source_pin=write(a.source,{**source_tag,'rows':n,'presentations':2*n,'frozen_protocol_pins':pins(),
                       'source_qualification_sha256':lock['source_qualification_sha256'],
                       'source_selection_readback_sha256':lock['source_readback_sha256'],'label_ids':[362,426],
                       'width_buckets':{'192':2*n},'reader_wire_sha256':'a'*64,'blind_roster_sha256':'b'*64,
                       'qualified_blind_source_sha256':'c'*64,'qualified_scorer_sha256':'d'*64,
                       'scorer_labels_opened':False,'offsets_sha256':None,'calibration_decision_sha256':None})
    ss={}
    nums={}
    for i,(tag,model) in enumerate(models.items()):
        rows=[]
        for case in range(n):
            rows.extend(({'id':case,'view':0,'label_logits':[i+2,0]},{'id':case,'view':1,'label_logits':[i-2,0]}))
        ss[tag]=write(a.run/f'private-{tag}.json',{**source_tag,'tag':tag,'adapter_sha256':model['adapter_sha256'],
                     'score_source_pin':a.source_pin,'reader_wire_sha256':'a'*64,'by_view':rows,'peak':{'allocated':10,'reserved':11}})
        nums[tag]=float(i)
    f=dict.fromkeys(('scalar_truth_table_exact','full_stock_choice_tie_exact','masked_id_bitwise_invariant',
                     'unmasked_positive','future_causal_bitwise_invariant'),True)
    admission=write(a.run/'generated-admission.json',{**source_tag,'go':True,'wire_opened':False,'source_pin':a.source_pin,
                     'all_in_projected_seconds':140.,'peak_bytes':100,'checkpoints':{t:{'generated_e191_canary':f} for t in models}})
    a.seal=write(a.run/'score-seal.json',{**source_tag,'runtime':cfg['runtime'],'source_receipt_sha256':a.source_pin,
                 'frozen_protocol_pins':pins(),'complete':True,'scorer_labels_available':False,
                 'all_native_access_after_generated_admission':True,'reader_wire_sha256':'a'*64,
                 'offsets_sha256':None,'calibration_decision_sha256':None,'admission_sha256':admission,'scores':ss})
    a.terminal_pin=write(a.run/'terminal.json',{**source_tag,'status':'sealed-complete','score_seal_sha256':a.seal,'elapsed_seconds':5.})
    with redirect_stdout(StringIO()):
        math.fit(a,cfg,lock,models)
    out=read(a.output)
    require(out['offsets']==nums and out['labels_opened'] is False,'fit unexpectedly depended on source label information')

    from common import digest
    pin=digest(a.output)
    def decision(path,ok):
        return write(path,{**source_tag,'rows':n,'aggregate_only':True,'frozen_protocol_pins':pins(),
                     'offsets_sha256':pin,'score_seal_sha256':a.seal,'source_receipt_sha256':a.source_pin,
                     'untouched_full_pooled':.70 if ok else .59,'nearest_reference':.50,
                     'untouched_pooled_minus_nearest':.20 if ok else .09,'competence_passed':ok})
    yes=tmp/'allowed.json'
    nope=tmp/'stop.json'
    passed=decision(yes,True)
    failed=decision(nope,False)
    require(gate(a.output,pin,yes,passed,lock)[1]['competence_passed'],'synthetic valid held gate rejected')
    with patch.object(material,'checked',side_effect=AssertionError('held blind source opened before failed gate')):
        for f,p in ((None,None),(nope,failed)):
            try:
                material.preparation(SimpleNamespace(role='held',offset_file=a.output,offset_pin=pin,dev_decision=f,dev_pin=p))
            except ValueError:
                pass
            else:
                raise AssertionError('held source allowed by missing or negative competence')
    a.output=tmp/'forbidden-offset.json'
    with (a.run/f'private-{next(iter(ss))}.json').open('a') as f:
        f.write('\n')
    try:
        math.fit(a,cfg,lock,models)
    except ValueError:
        require(not a.output.exists(),'modified score wrote an offset seal')
    else:
        raise AssertionError('modified calibration score accepted')
    return True


def run(path):
    cfg,lock,models=design()
    okay=arithmetic(cfg,lock)
    with TemporaryDirectory(prefix='e209-score-fixture-') as p:
        proven=seal_fixture(Path(p),cfg,lock,models)
    print('E209 stage generated fixture',write(path,{'generated_only':True,
        'original_mirror_selection_and_shared_offset_math':okay,'all_seven_header_and_score_fixture':proven,
        'label_free_offset_fit_verified':True,'fit_rejects_modified_score':True,'held_guard_both_missing_and_negative':True,
        'frozen_protocol_pins':pins(),'no_private_native_role_or_model_access':True},sync=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
