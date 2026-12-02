"""Independent exact E204 fixtures without E191-held tokens, labels or results."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from common import HERE, digest, key, read, require, write
from grade import aligned, evaluate
import order_audit as audit


def algebra():
    observed=[]; truth=[]; expected=[]
    for f,m,y in product(range(-11,12),range(-11,12),(-1,1)):
        f,m,y=Fraction(f,8),Fraction(m,8),Fraction(y)
        a,b=y*f,-y*m
        p=(a+b)/2
        r=a>0 and b>0
        w=p>0 and min(a,b)<0
        t=p>0 and min(a,b)==0
        expected.append((r,p>0,p<0,p==0,w,t,w or t))
        observed.append([float(f),float(m)])
        truth.append('A' if y>0 else 'B')
    raw=np.asarray(observed)
    y=np.asarray(truth)
    actual=audit.geometry(raw,y)
    swapped=audit.geometry(-raw,np.where(y=='A','B','A'))
    require(np.array_equal(actual['events'],np.asarray(expected))
            and np.array_equal(actual['events'],swapped['events'])
            and np.array_equal(actual['g'],swapped['g'])
            and np.array_equal(actual['c'],-swapped['c']),
            'independent rational mirror enumeration failed')
    edge=np.array([[0.,0.],[2.,0.],[1.,-1.],[-2.,1.]])
    result=audit.geometry(edge,np.asarray(['A','A','A','A']))
    pos=audit.describe_position(result)
    require(pos['all']['zero_denominator']==1 and pos['pooled_correct']['zero_denominator']==0
            and pos['pooled_correct']['normalized_abs_center_median']==.25
            and audit.point(result['events'])['robust_among_pooled_correct']=={'numerator':1,'denominator':2,'rate':.5},
            'zero-normalized ratio, threshold ties or strict conditional rates differ')
    require(audit.point(audit.geometry(np.zeros((3,2)),np.asarray(['A']*3))['events'])
            ['robust_among_pooled_correct']['rate'] is None,
            'undefined robustness conditioning did not stay null')
    require(all(map(audit.bf16_scalar,[-7.5,0,1.25,32.,1e-12*0])) and not audit.bf16_scalar(1/3),
            'lossless BF16 parser fixture failure')
    return len(expected)


def release_fixture(root,cfg,lock):
    count=8
    cfg={**cfg,'source_roles':{**cfg['source_roles'],'held':count}}
    lock={**lock,'held_rows':count,'bootstrap':{'draws':256,'seed':7}}
    run=root/'run'
    run.mkdir()
    phase=cfg['study']
    plan=digest(HERE/'plan.json')
    protocol=digest(HERE/'PROTOCOL.md')
    dev_path=root/'preapprove-dev.json'
    dev=write(dev_path,{'study':phase,'role':'dev','plan_sha256':plan,'protocol_sha256':protocol,
               'rows':cfg['source_roles']['dev'],'score_complete':True,'aggregate_only':True,
               'competence':{'passed':True,'point_full_pooled_exact':.75,'point_margin_over_nearest':.15}})
    truth=np.asarray(['A','B','A','B','A','B','A','B'])
    gold=[]
    for i,who in enumerate(truth):
        gold.append({'id':i,'winner':who,'nearest':'A','pronoun_stratum':'feminine' if i%2 else 'masculine',
                     'scope_active':i%3!=0})
    scopes={'all':np.arange(count),'masculine':np.asarray([0,2,4,6]),'feminine':np.asarray([1,3,5,7]),
            'context_control_active':np.asarray([1,2,4,5,7])}
    gpath=root/'role-protected.json'
    gold_pin=write(gpath,{'study':phase,'role':'held','rows':gold})
    source_path=root/'source-receipt.json'
    wire_pin='0'*64
    src=write(source_path,{'study':phase,'role':'held','rows':count,'presentations':2*count,
                  'source_pin':cfg['source_qualification_sha256'],'plan_sha256':plan,'protocol_sha256':protocol,
                  'wire_sha256':wire_pin,'scorer_sha256':gold_pin,'dev_decision_sha256':dev,
                  'role_private_paths_separate':True,'context_control_active_cases':5})
    model_pins=read(HERE/'checkpoints.json')['models']
    score_digests={}
    published={}
    for assignment in cfg['checkpoints']:
        tag=key(assignment)
        arm=assignment[-1]
        by={}
        orig={}
        for mode in audit.PATHS:
            scores=[]
            for i,who in enumerate(truth):
                y=1 if who=='A' else -1
                g=[2,2,-1,2,0,2,2,2][i]
                c=2 if i in (0,1) and mode=='full' and arm=='dot' else 3 if i==3 else 0
                f=y*(g+c); m=y*(c-g)
                scores.extend([{'id':i,'view':0,'label_logits':[f,0]},{'id':i,'view':1,'label_logits':[m,0]}])
            by[mode]=scores
            a=aligned(scores,count)
            orig[mode]={k:evaluate(a[j],truth[j]) for k,j in scopes.items()}
        published[tag]=orig
        score_digests[tag]=write(run/f'private-{tag}.json',{'by_mode':by,'tag':tag,'role':'held',
                                  'adapter_sha256':model_pins[tag]['adapter_sha256'],'role_wire_sha256':wire_pin})
    akeys=('scalar_truth_table_exact','full_stock_choice_tie_exact','masked_id_bitwise_invariant','unmasked_positive',
           'future_causal_bitwise_invariant')
    admitted=write(run/'generated-admission.json',{'go':True,'role_wire_opened':False,'role':'held',
                   'checkpoints':{tag:{'canary':dict.fromkeys(akeys,True)} for tag in score_digests}})
    seal=write(run/'score-seal.json',{'study':phase,'role':'held','plan_sha256':plan,'protocol_sha256':protocol,
              'source_receipt_sha256':src,'runtime':cfg['runtime'],'model_scoring_complete':True,
              'role_wire_opened_after_generated_admission':True,'labels_consumed_by_runner':False,
              'admission_sha256':admitted,'scores':score_digests})
    term=write(run/'terminal.json',{'status':'sealed-complete','role':'held','score_seal_sha256':seal})
    opath=root/'original-aggregate.json'
    old=write(opath,{'study':phase,'role':'held','rows':count,'plan_sha256':plan,'protocol_sha256':protocol,
              'source_receipt_sha256':src,'score_seal_sha256':seal,'dev_decision_sha256':dev,
              'score_complete':True,'aggregate_only':True,'by_checkpoint_context_and_strata':published})
    lock['e191_pins']={**lock['e191_pins'],'held_aggregate_sha256':old,'held_score_sha256':seal,
                      'held_source_sha256':src,'dev_gate_sha256':dev,'held_terminal_sha256':term,
                      'held_labels_sha256':gold_pin}
    args=SimpleNamespace(run=run,source=source_path,dev_gate=dev_path,gold=gpath,original_aggregate=opath,
                         output=root/'output.json')
    with patch.object(audit,'edition_lock',return_value=(cfg,lock)), redirect_stdout(StringIO()):
        audit.run(args)
    result=read(args.output)
    full=result['paired_effects']['kam_minus_dot_full']
    window=result['paired_effects']['kam_minus_dot_anchor_window']
    parity=result['original_auth_and_aggregate_parity']
    require(parity['exact_decision_metrics'] and parity['original_checkpoint_mode_stratum_view_cells']==224
            and parity['max_reconstructed_original_nll_abs_difference']==0
            and full['complete_both']['point']==.25 and full['complete_both']['per_seed_point']==[.25]*3
            and full['negative_order_loss_contribution']['point']==.25 and full['pooled_correct']['point']==0
            and window['complete_both']['point']==0
            and abs(full['robust_given_pooled_correct']['point']-1/3)<1e-15
            and full['complete_both']['finite_resamples']==lock['bootstrap']['draws'],
            'historical role seal parity, strict gain or paired conditional summaries differ in generated case')
    corrupt=run/f"private-{audit.UNT}.json"
    with corrupt.open('a') as f:
        f.write('\n')
    args.output=root/'should-not-exist.json'
    try:
        with patch.object(audit,'edition_lock',return_value=(cfg,lock)), \
             patch.object(audit,'checked',wraps=audit.checked) as reads, redirect_stdout(StringIO()):
            audit.run(args)
    except ValueError:
        require(not args.output.exists() and all(x.args[0]!=gpath for x in reads.call_args_list),
                'mismatched score hash accessed held labels or wrote an aggregate')
    else:
        raise AssertionError('modified historical logits passed the complete auth path')
    return True


def main(output):
    cfg,lock=audit.edition_lock()
    n=algebra()
    with TemporaryDirectory(prefix='e204-generated-custody-') as tmp:
        replay=release_fixture(Path(tmp),cfg,lock)
    receipt={'generated_only':True,'fraction_lattice_signed_cases':n,'original_e191_fixture_passed':True,
             'exact_ties_and_label_exchange_checked':True,'zero_denominator_guard_checked':True,
             'simulated_e191_full_and_window_readback_all_modes':replay,
             'simulated_original_score_tamper_precedes_label_access':True,
             'paired_fixed_seed_strict_effect_decomposition_checked':True,
             'study_wire_score_outcome_or_role_files_read':False,'model_or_network_called':False,
             'protocol_sha256':digest(HERE/'ORDER_AUDIT_PROTOCOL.md'),
             'lock_sha256':digest(HERE/'ORDER_AUDIT_LOCK.json')}
    print('E204 generated fixture',write(output,receipt,sync=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
