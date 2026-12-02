"""Local generated numerical/custody checks and a label-free development shape readback."""
from argparse import ArgumentParser
from math import isclose,log
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from grade_e252 import main as grade,paired
from roles import alock,passing
from serve_e252 import batch_input,checkpoints,parity,synthetic,wire_exact
from transport import record,verified


def expect(fn,sub):
    try: fn()
    except ValueError as e:
        assert sub in str(e)
    else:
        raise AssertionError('A fail-closed fixture did not reject')


def numerical(lock,ctx,options):
    import torch

    torch.set_num_threads(1)
    class Demo:
        def __init__(self,t):
            self.torch=t

        def logits(self,batch,mode,override=None,stock=True,dense=False):
            ids=batch.ids if override is None else override
            current=ids[batch.target_rows,batch.target_positions].float()
            traced=(ids*batch.valid).cumsum(-1)[batch.target_rows,batch.target_positions].float()
            anchor=current*.0625+traced*.00390625
            return (anchor[:,None]+self.torch.arange(850).float()[None,:]*.0125).to(self.torch.bfloat16)

    for w in (64,128):
        all=synthetic(w,lock['generated_seed'])
        b=batch_input(torch,all[:3],w,0,'cpu',options['A'])
        assert b.ids.shape==(8,w) and torch.equal(b.ids[0],b.ids[7])
        note=parity(Demo(torch),0,options,ctx,lock,w,'cpu')
        assert note['future_token_isolation_bits_exact'] and note['left_padding_and_score_position_exact']


def custody(lock,cfg,pin):
    with TemporaryDirectory() as d:
        root=Path(d)
        forged=root/'weak.json'
        fake={'study':lock['study'],'status':'untouched-development-competence-pass','pass':True,
            'source_safe_sha256':lock['source_safe_sha256'],'reader_lock_sha256':pin,'nominated_model':'0-untouched-pretrained',
            'closed_role':'development','score_seals_authenticated_before_truth':True,'ordered_terminal_sha256':['1'*64],
            'no_held_truth_opened':True,'aggregate':{'questions':358,'accuracy':.39,'mean_four_way_label_nll_nats':1.2}}
        s=record(forged,fake)
        expect(lambda:passing(forged,s,lock,pin),'No matching positive')
        f=root/'almost.json'
        fake['aggregate']['accuracy']=.41; fake['aggregate']['mean_four_way_label_nll_nats']=log(4)
        s=record(f,fake)
        expect(lambda:passing(f,s,lock,pin),'No matching positive')
        good=root/'good-synthetic.json'
        fake['aggregate']['mean_four_way_label_nll_nats']=1.2
        g=record(good,fake)
        assert passing(good,g,lock,pin)['pass']
        with patch('grade_e252.alock',return_value=(lock,{},{})),patch('grade_e252.auth_role',return_value={}), \
             patch('grade_e252.checkpoints',return_value=(cfg,{})),patch('grade_e252.wire_exact',return_value=([],{})), \
             patch('grade_e252.verified',side_effect=AssertionError('Premature label or score read')):
            expect(lambda:grade(SimpleNamespace(lock_sha256='',wire=root,role='held',terminal=[('fake','f'*64)]*6,
                         truth=root/'held-truth-must-not-open.json')),'Incomplete ordered frozen checkpoint')


def pair_fixture(lock,ctx):
    labels={'A':0,'B':1,'C':2,'D':3}
    choices=list(labels)
    p=['A','B','C','D']
    truth=[{'correct_display_label':k} for k in p]
    base=[{'display_labels':choices,'label_logits':([2.,0.,0.,0.] if i<3 else [0.,0.,0.,2.])} for i in range(4)]
    good=[{'display_labels':choices,'label_logits':[2. if i==j else 0. for j in range(4)]} for i in range(4)]
    rows={}
    from common import key
    for a in ctx['checkpoints']:
        rows[key(a)]=good if a[-1]=='kam' else base
    x=paired(rows,truth,['same','same','same','other'],lock,ctx)
    assert x['independent_component_count']==2 and x['fixed_seed_mean']['accuracy_fraction']==.5
    assert isclose(x['fixed_seed_mean']['four_way_label_nll_nats'],-1,abs_tol=1e-14)
    assert x['component_bootstrap95']['accuracy_fraction'][0]==0


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('development-receipt','development-wire','out'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('lock-sha256','development-sha256'):
        p.add_argument('--'+k,required=True)
    a=p.parse_args()
    lock,_,_=alock(a.lock_sha256)
    ctx,_=checkpoints(lock)
    src=verified(a.development_receipt,a.development_sha256)
    rows,bins=wire_exact(a.development_wire,src,lock)
    assert src['truth_opened'] is False and len(rows)==358 and set(bins)=={64,128}
    numerical(lock,ctx,src['option_label_token_ids'])
    custody(lock,ctx,a.lock_sha256)
    pair_fixture(lock,ctx)
    print(record(a.out,{'status':'E252 CPU generated and blind shape checks passed',
       'development_role_receipt_sha256':a.development_sha256,'B8_actual_blind_development_widths':src['shapes'],
       'generated_future_token_and_visible_control_bits_exact':'CPU generated score fixture',
       'fixed_B8_duplicate_padding_and_role_shapes':True,'blocked_low_accuracy_and_uniform_nll_gate':True,
       'incomplete_held_checkpoint_roster_stops_before_truth_open':True,'weighted_component_bootstrap_fixture_passed':True,
       'any_native_dataset_inference_or_truth_opened':False,'GPU_admission_still_pending':True}))
