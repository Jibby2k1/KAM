"""Seal label-free calibration offsets and report authorized aggregate GAP effects."""
from argparse import ArgumentParser
from math import fsum
from pathlib import Path

import numpy as np

from common import checked, key, require, write
from grade import SEEDS, UNT
from materialize_e209 import roles_sha
from prepare_source import nearest_source
from release_e209 import add_release, design, offset_record, pins, release_args, verify_receipt


def authenticate(a,cfg,lock,models):
    src=verify_receipt(a.source,a.source_pin,a.role,cfg,lock)
    if a.role=='held':
        release_args(a,lock,src)
    term=checked(a.run/'terminal.json',a.terminal_pin)
    seal=checked(a.run/'score-seal.json',a.seal)
    limits=lock['limits']
    require(term['study']==lock['study'] and term['role']==a.role and term['status']=='sealed-complete'
            and term['score_seal_sha256']==a.seal and 0<term['elapsed_seconds']<=limits['physical_s']
            and seal['study']==lock['study'] and seal['role']==a.role and seal['runtime']==cfg['runtime']
            and seal['frozen_protocol_pins']==pins() and seal['complete'] is True
            and seal['source_receipt_sha256']==a.source_pin and seal['reader_wire_sha256']==src['reader_wire_sha256']
            and seal['offsets_sha256']==src['offsets_sha256'] and seal['calibration_decision_sha256']==src['calibration_decision_sha256']
            and seal['scorer_labels_available'] is False and seal['all_native_access_after_generated_admission'] is True,
            'role score seal did not cover the exact label-free run')
    admitted=checked(a.run/'generated-admission.json',seal['admission_sha256'])
    require(admitted['study']==lock['study'] and admitted['role']==a.role and admitted['go'] is True
            and admitted['wire_opened'] is False and admitted['source_pin']==a.source_pin
            and 0<admitted['all_in_projected_seconds']<=limits['max_projected_s']
            and 0<admitted['peak_bytes']<=limits['allocator_cap_bytes']
            and set(admitted['checkpoints'])==set(seal['scores'])==set(models),
            'projected resource limit or complete seven-checkpoint role differs')
    data={}
    for tag in models:
        fixture=admitted['checkpoints'][tag]['generated_e191_canary']
        require(all(fixture[name] for name in ('scalar_truth_table_exact','full_stock_choice_tie_exact',
            'masked_id_bitwise_invariant','unmasked_positive','future_causal_bitwise_invariant')),
            'inherited original generated view canaries did not pass')
        r=checked(a.run/f'private-{tag}.json',seal['scores'][tag])
        require(r['study']==lock['study'] and r['role']==a.role and r['tag']==tag and r['adapter_sha256']==models[tag]['adapter_sha256']
                and r['score_source_pin']==a.source_pin and r['reader_wire_sha256']==src['reader_wire_sha256']
                and max(r['peak'].values())<=limits['allocator_cap_bytes'],
                'private role checkpoint provenance differs')
        rows=r['by_view']
        require([(row['id'],row['view']) for row in rows]==[(i,v) for i in range(src['rows']) for v in (0,1)]
                and all(set(r)=={'id','view','label_logits'} and len(r['label_logits'])==2 for r in rows),
                'role logits did not preserve both view rows')
        z=np.asarray([row['label_logits'] for row in rows],dtype=float)
        require(z.shape==(2*src['rows'],2) and np.isfinite(z).all(),'nonfinite or malformed choice logits')
        data[tag]=(z[:,0]-z[:,1]).reshape(src['rows'],2)
    return src,data


def means(data):
    return {t:fsum(((z[:,0]+z[:,1])/2).tolist())/len(z) for t,z in data.items()}


def fit(a,cfg,lock,models):
    require(a.role=='calibration','held cannot derive offsets')
    src,data=authenticate(a,cfg,lock,models)
    record={'study':lock['study'],'role':a.role,'rows':src['rows'],'method':'mean raw two-order common center',
            'frozen_protocol_pins':pins(),'calibration_score_seal_sha256':a.seal,
            'calibration_source_receipt_sha256':a.source_pin,'calibration_blind_roster_sha256':src['blind_roster_sha256'],
            'offsets':means(data),'labels_opened':False}
    print('E209 calibrated offsets sealed without labels',write(a.output,record,sync=True))


def source_gold(a,src,lock):
    blind=checked(a.blind_source,src['qualified_blind_source_sha256'])
    labels=checked(a.gold,src['qualified_scorer_sha256'])
    require(blind['study']==labels['study']==lock['source_study'] and blind['role']==labels['role']==a.role
            and blind['rows']==labels['rows']==src['rows']
            and len(blind['records'])==len(labels['records'])==src['rows']
            and roles_sha([r['id'] for r in blind['records']])==src['blind_roster_sha256'],
            'assisted scorer role mapping changed')
    truth=[]; forward=[]; near=[]
    for b,g in zip(blind['records'],labels['records'],strict=True):
        require(g['id']==b['id'] and g['answer'] in ('A','B') and b['fixed_one_pass_order'] in ('forward','mirror'),
                'held source orientation or private answer join is invalid')
        truth.append(1. if g['answer']=='A' else -1.)
        forward.append(b['fixed_one_pass_order']=='forward')
        near.append(nearest_source(b)==g['answer'])
    require(sum(forward)*2==src['rows'],'prospective one-pass orientation exact balance changed')
    return np.asarray(truth),np.asarray(forward),np.asarray(near)


def measures(z,b,y,fwd):
    f,m=z.T
    c=(f+m)/2
    d=(f-m)/2
    moved=c-b
    g=y*d
    rf=y*f
    rm=-y*m
    cf=y*(f-b)
    cm=-y*(m-b)
    new_d=((f-b)-(m-b))/2
    require(np.allclose(new_d,d,atol=1e-12,rtol=0)
            and np.array_equal((rf>0)&(rm>0),g>np.abs(c)),
            'common offset algebra or strict-both decision differed')
    r=np.where(fwd,rf,rm)
    fix=np.where(fwd,cf,cm)
    loss=(g>0)&~((rf>0)&(rm>0))
    return {'raw_forward':rf>0,'raw_mirror':rm>0,'raw_strict_both':(rf>0)&(rm>0),'raw_pooled':g>0,
            'raw_oracle_any_order':(rf>0)|(rm>0),'raw_assigned_one_pass':r>0,'corrected_assigned_one_pass':fix>0,
            'corrected_forward':cf>0,'corrected_mirror':cm>0,'corrected_strict_both':(cf>0)&(cm>0),
            'raw_random_tie':r==0,'corrected_random_tie':fix==0,'pooled_tie':g==0,
            'order_loss_unconditional':loss,'abs_offset_change':np.abs(moved)-np.abs(c),
            'one_pass_correctness_disagreement':(fix>0)!=(g>0),
            'c':c,'moved':moved,'d':d}


def point(v):
    n=len(v['raw_pooled'])
    pool=int(v['raw_pooled'].sum())
    events={name:{'count':int(x.sum()),'rate':float(x.mean())}
            for name,x in v.items() if x.dtype==bool}
    geometry={}
    for name,offset in (('uncorrected',v['c']),('corrected',v['moved'])):
        center=np.abs(offset)
        denom=center+np.abs(v['d'])
        available=denom>0
        x=center[available]/denom[available]
        complete='raw_strict_both' if name=='uncorrected' else 'corrected_strict_both'
        geometry[name]={'mean_signed_center':float(offset.mean()),'mean_absolute_center':float(center.mean()),
                        'mean_absolute_source':float(np.abs(v['d']).mean()),'zero_denominator_count':int((~available).sum()),
                        'mean_normalized_position_size':float(x.mean()) if len(x) else None,
                        'strict_among_correctly_pooled':int(v[complete].sum())/pool if pool else None}
    return {'seed_case_cells':n,'events':events,'offset_geometry':geometry}


def intervals(v,lock):
    if v.ndim==1:
        v=v[None,:]
    n=v.shape[1]
    s=lock['bootstrap']
    rng=np.random.default_rng(s['seed'])
    boot=[]
    for start in range(0,s['draws'],128):
        idx=rng.integers(n,size=(min(s['draws']-start,128),n))
        boot.append(v[:,idx].mean(axis=(0,2)))
    full=np.concatenate(boot)
    return {'point':float(v.mean()),'conditional_95':np.quantile(full,[.025,.975]).tolist(),
            'conditional_90':np.quantile(full,[.05,.95]).tolist(),'per_fixed_seed':v.mean(1).tolist()}


def paired(report,lock):
    def sequence(side,metric):
        tags=[UNT] if side=='untouched' else [f'{seed}-lower_lr_kl05-{side}' for seed in SEEDS]
        return np.stack([report[t][metric] for t in tags]).astype(float)

    def equal(stat):
        edge=lock['practical_equality_margin']
        lo,hi=stat['conditional_90']
        return -edge<lo<=hi<edge

    matched={}
    for m in ('raw_strict_both','raw_pooled','order_loss_unconditional'):
        matched[m]=intervals(sequence('kam',m)-sequence('dot',m),lock)
    strict=matched['raw_strict_both']
    p=matched['raw_pooled']
    penalty=matched['order_loss_unconditional']
    require(abs(strict['point']-(p['point']-penalty['point']))<=1e-12,'matched held strict effect fails decomposition')
    matched['strict_both_replication_passed']=(strict['point']>=lock['strict_replication_minimum']
         and strict['conditional_95'][0]>0 and all(x>0 for x in strict['per_fixed_seed']))
    matched['pooled_equal_within_practical_margin']=equal(p)
    intervention={}
    for side in ('untouched','kam','dot'):
        one=sequence(side,'corrected_assigned_one_pass')
        raw=sequence(side,'raw_assigned_one_pass')
        high=sequence(side,'raw_pooled')
        calibrated=intervals(one-high,lock)
        geometry=intervals(sequence(side,'abs_offset_change'),lock)
        intervention[side]={'corrected_one_pass_minus_raw_one_pass':intervals(one-raw,lock),
                            'corrected_one_pass_minus_exact_two_order':calibrated,
                            'one_pass_equivalent_to_two_order_at_practical_margin':equal(calibrated),
                            'mean_absolute_position_offset_change':geometry,
                            'held_position_offset_reduced':geometry['conditional_95'][1]<0}
    return matched,intervention


def grade(a,cfg,lock,models):
    src,data=authenticate(a,cfg,lock,models)
    offsets=offset_record(a.offset_file,a.offset_pin,lock)
    if a.role=='calibration':
        require(a.dev_decision is None and a.dev_pin is None
                and offsets['calibration_score_seal_sha256']==a.seal
                and offsets['calibration_source_receipt_sha256']==a.source_pin
                and offsets['calibration_blind_roster_sha256']==src['blind_roster_sha256']
                and offsets['offsets']==means(data),
                'label-free calibrated offsets do not recompute exactly from calibration scores')
    y,fwd,nearest=source_gold(a,src,lock)
    base={'study':lock['study'],'role':a.role,'rows':src['rows'],'frozen_protocol_pins':pins(),
          'source_receipt_sha256':a.source_pin,'score_seal_sha256':a.seal,'offsets_sha256':a.offset_pin,
          'aggregate_only':True,'inference_consumed_no_labels':True,'gold_access_after_score_and_offset_seals':True}
    if a.role=='calibration':
        u=data[UNT]
        correct=float((y*(u[:,0]-u[:,1])>0).mean())
        ref=float(nearest.mean())
        passed=correct>=lock['untouched_competence_min_pooled'] and correct-ref>lock['untouched_min_margin_over_nearest']
        report={**base,'untouched_full_pooled':correct,'nearest_reference':ref,
                'untouched_pooled_minus_nearest':correct-ref,'competence_passed':passed,
                'matched_performance_never_selects_offset':True}
    else:
        measured={t:measures(z,offsets['offsets'][t],y,fwd) for t,z in data.items()}
        matched,one_pass=paired(measured,lock)
        by_tag={t:point(r) for t,r in measured.items()}

        def merge(role):
            group=[measured[f'{seed}-lower_lr_kl05-{role}'] for seed in SEEDS]
            return {k:np.concatenate([d[k] for d in group]) for k in group[0]}
        report={**base,'source_scope':'fresh normalized-title marked candidate population with frozen source label strata',
                'seed_order':SEEDS,'bootstrap':lock['bootstrap'],'nearest_reference':float(nearest.mean()),
                'checkpoint_summary':by_tag,'arm_summary':{'untouched':by_tag[UNT],
                'kam':point(merge('kam')),'dot':point(merge('dot'))},
                'matched_raw_order_confirmation':matched,'prospective_one_pass_calibration':one_pass,
                'raw_any_order_ceiling_uses_gold':True,'equivalence_tolerance':lock['practical_equality_margin'],
                'optimization_or_picker_using_held':False,'calibration_decision_sha256':a.dev_pin}
        passed=True
    print('E209 aggregate seal',a.role,write(a.output,report,sync=True))
    if not passed:
        raise SystemExit(2)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='command',required=True)
    for name in ('fit','grade'):
        s=commands.add_parser(name)
        s.add_argument('--role',choices=('calibration','held'),required=True)
        for f in ('source','run','output'):
            s.add_argument('--'+f,type=Path,required=True)
        for f in ('source-pin','seal','terminal-pin'):
            s.add_argument('--'+f,required=True)
        if name=='grade':
            for f in ('blind-source','gold'):
                s.add_argument('--'+f,type=Path,required=True)
            add_release(s)
    import os
    os.umask(0o077)
    args=p.parse_args()
    cfg,lock,models=design()
    (fit if args.command=='fit' else grade)(args,cfg,lock,models)
