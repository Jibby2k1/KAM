"""Run the held-closed exact E301 final-query intervention in frozen phases."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F


HERE=Path(__file__).resolve().parent
E301=HERE/'e301'
sys.path.insert(0,str(E301))
sys.path.insert(0,str(E301/'engine'))
import evaluate_e301 as verify_original
import run_e301 as old
import source_e301 as generated
from model_e301 import bit_exact,parameter_pin
from attention_e315 import Intervention,MEASURES,derive_layout,require,scoped


LOCK_PIN='9beedd65bb0270b0e6dbbc618c2b2453ed2baa5e4e63e280c4b3bbeaa89ffc80'
TASKS={'equality':slice(0,4),'first_alias':slice(4,8)}


def manifest():
    lock=HERE/'LOCK_E315.json'
    require(old.digest(lock)==LOCK_PIN,'E315 lock differs')
    cfg=old.read(lock)
    require(old.digest(HERE/'PROSPECTIVE_E315.md')==cfg['prospective_sha256'] and old.digest(E301/'E301_STAGE.sha256')==cfg['e301_manifest_sha256'],
            'E315 prospective or inherited stage manifest changed')
    for line in (E301/'E301_STAGE.sha256').read_text().splitlines():
        h,loc=line.split(maxsplit=1)
        require(old.digest(E301/loc)==h,'inherited E301 stage bytes changed')
    p=old.lock(cfg['e301_plan_sha256'])
    canary=old.read_canary(p,HERE/'inherited/generated-l4-canary.json',cfg['e301_l4_canary_sha256'],cfg['e301_plan_sha256'])
    released_path=HERE/'inherited/development-release.json'
    require(old.digest(released_path)==cfg['e301_development_sha256'],'prior E301 development seal differs')
    dev=old.read(released_path)
    require(dev['study']==p['study'] and dev['plan_sha256']==cfg['e301_plan_sha256'] and dev['canary_sha256']==cfg['e301_l4_canary_sha256'] and
            dev['held_scores_or_wire_opened'] is False and dev['decision']['held_release'] is False and
            dev['decision']['same_paired_seeds_passing']==0 and len(dev['terminal_receipts_sha256'])==30 and
            len(dev['development_trajectory'])==30 and dev['decision']['frozen_endpoint']==p['updates']==2048,
            'must inherit completed held-closed E301 final endpoints')
    return cfg,p,canary,dev


def authenticated_checkpoints(cfg,p,canary,dev,work):
    args=SimpleNamespace(work=work,plan_pin=cfg['e301_plan_sha256'],canary_pin=cfg['e301_l4_canary_sha256'])
    rows=verify_original.completed(p,args,canary)
    require(verify_original.receipt_map(rows)==dev['terminal_receipts_sha256'] and
            verify_original.competence(p,rows)==dev['decision'],'original fit receipts or failed held gate changed')
    return rows


def loaded_checkpoints(p,rows,device):
    nets={}; pins={}
    for seed,arm in old.cells(p):
        item=rows[seed,arm]; final=item['receipt']['trajectory'][-1]
        path=item['dir']/final['checkpoint_file']; h=old.digest(path)
        require(h==final['checkpoint_sha256'],'frozen checkpoint file differs')
        model=old.make(p,seed,arm,device)
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        model.eval().requires_grad_(False)
        tensor_hash=parameter_pin(model)
        require(tensor_hash==final['tensors_sha256'],'frozen checkpoint tensor differs')
        nets[seed,arm]=model
        pins[f'{seed}:{arm}']={'file_sha256':h,'tensors_sha256':tensor_hash}
    return nets,pins


def preserved(p,rows,nets,anchors):
    for seed,arm in old.cells(p):
        r=rows[seed,arm]; f=r['receipt']['trajectory'][-1]
        owner=anchors[f'{seed}:{arm}']; model=nets[seed,arm]
        require(parameter_pin(model)==owner['tensors_sha256'] and old.digest(r['dir']/f['checkpoint_file'])==owner['file_sha256'] and
                not any(x.requires_grad for x in model.parameters()),'checkpoint changed during frozen audit')


def panels(p,canary,device):
    decks={}; records={}; registry=set()
    for width in p['data']['widths']:
        x,y=generated.panel(p,'dev',width)
        registration=generated.source_info(x,y,p['data']['dev_increments'],registry)
        expected=canary['source']['development'][str(width)]
        require(registration==expected and x.shape==(384,8,width),'fixed E301 development wire differs')
        layout=derive_layout(x)
        require(np.array_equal(layout.oracle,y),'independent typed alias extraction does not reproduce every label')
        decks[width]=tensor_deck(x,y,layout,device)
        records[str(width)]={'wire':registration,'matched_slot_geometry':layout.shape,'direct_typed_extraction':{
            'context_groups':len(x),'scored_equality':len(x)*4,'scored_first_alias':len(x)*4,'equality_accuracy':1.0,
            'equality_strict':1.0,'first_alias_accuracy':1.0,'first_alias_strict':1.0,'deterministic_oracle_nll':0.0}}
    return decks,records


def tensor_deck(x,y,layout,device):
    data=tuple(torch.from_numpy(x).to(device=device,dtype=dtype) for x,dtype in (
        (x,torch.long),(y,torch.long),(layout.target,torch.long),(layout.sham,torch.long),(layout.active,torch.bool)))
    groups,rows,width=x.shape
    return tuple(value.flatten(0,1) for value in data),groups


@torch.inference_mode()
def execute(model,deck,device,intervention=None,*,only_logits=False,canary_all_tokens=False):
    (x,y,target,sham,active),groups=deck
    require(len(x)==8*groups and len(x)%64==0,'original E301 physical B64 needed')
    predictions=[]
    active_patch=scoped(model,intervention) if intervention is not None else nullcontext()
    with active_patch,old.numerics(device):
        for index in range(0,len(x),64):
            batch=slice(index,index+64)
            if intervention is not None:
                intervention.set_batch(target[batch],sham[batch],active[batch])
            predictions.append(model(x[batch],all_tokens=canary_all_tokens))
        logits=torch.cat(predictions)
        if only_logits:
            return logits.detach()
        floats=logits.float()
        loss=F.cross_entropy(floats,y,reduction='none')
        predicted=floats.argmax(-1)
        correct=predicted==y
        ties=floats[:,0]==floats[:,1]
    require(torch.isfinite(loss).all().item(),'nonfinite evaluation scores')
    return {'correct':correct.reshape(groups,8).cpu().numpy(),'nll':loss.reshape(groups,8).cpu().numpy(),
            'ties':ties.reshape(groups,8).cpu().numpy(),'predicted':predicted.reshape(groups,8).cpu().numpy(),
            'bf16_or_fp32_logits':logits.reshape(groups,8,2).cpu()}


def attention_report(intervention,n):
    records={}
    for block,report in intervention.records.items():
        values=torch.cat(report).reshape(n,8,4,len(MEASURES))
        require(torch.isfinite(values).all().item(),'nonfinite selected-access telemetry')
        records[str(block)]={}
        for label,region in TASKS.items():
            reading=values[:,region].mean(dim=(0,1)).T.cpu().tolist()
            result=dict(zip(MEASURES,reading,strict=True))
            for m in ('target','sham'):
                result[f'{m}_realized_mass_change']=[v-u for u,v in zip(result[f'native_{m}_mass'],result[f'actual_{m}_mass'],strict=True)]
            records[str(block)][label]=result
    return records


def shadow_drift(native,shadow):
    a,b=native['bf16_or_fp32_logits'],shadow['bf16_or_fp32_logits']
    require(a.shape==b.shape and a.dtype==b.dtype,'shadow altered final classifier shape or precision')
    mask=(a.reshape(-1).contiguous().view(torch.uint8)!=b.reshape(-1).contiguous().view(torch.uint8)).reshape(*a.shape,a.element_size()).any(-1)
    diff=(a.float()-b.float()).abs()
    native_guess,shadow_guess=native['predicted'],shadow['predicted']
    per_task={}
    for label,region in TASKS.items():
        prediction=(native_guess[:,region]!=shadow_guess[:,region]); loss0=native['nll'][:,region]; loss1=shadow['nll'][:,region]
        first=native['correct'][:,region]; second=shadow['correct'][:,region]
        per_task[label]={'mean_abs_logit_drift':float(diff[:,region].mean()),'prediction_mismatch_fraction':float(prediction.mean()),
                         'raw_logit_bit_mismatch_entries':int(mask[:,region].sum()),
                         'mean_absolute_nll_drift':float(np.abs(loss1-loss0).mean(dtype=np.float64)),
                         'mean_signed_nll_change':float((loss1-loss0).mean(dtype=np.float64)),
                         'accuracy_change':float(second.mean()-first.mean()),'strict_quartet_change':float(second.all(1).mean()-first.all(1).mean())}
    data={'logit_dtype':str(a.dtype),'logical_logits':a.numel(),'raw_logit_mismatch_entries':int(mask.sum()),
          'raw_logits_bit_identical':int(mask.sum())==0,'mean_abs_logit_drift':float(diff.mean()),'max_abs_logit_drift':float(diff.max()),
          'prediction_mismatch_fraction':float((native_guess!=shadow_guess).mean()),'tasks':per_task}
    return data


def allowed_shadow(cfg,drift):
    rule=cfg['shadow']
    return drift['prediction_mismatch_fraction']<=rule['prediction_mismatch_must_be_at_most'] and all(
        row['mean_absolute_nll_drift']<rule['per_task_mean_abs_nll_drift_must_be_below'] for row in drift['tasks'].values())


def minimal_read(result):
    core={'overall':old.summarize(result)}
    for name,sl in TASKS.items():
        core[name]={'strict':result['correct'][:,sl].all(1).astype(np.float64),
                    'single_view_accuracy':result['correct'][:,sl].mean(1),
                    'nll':result['nll'][:,sl].mean(1,dtype=np.float64)}
    return core


def bootstrap(cfg,primary):
    law=cfg['primary']; nseed,groups=primary.shape
    rng=np.random.Generator(np.random.PCG64(law['bootstrap_seed']))
    draw=law['bootstrap_draws']; res=[]
    for begin in range(0,draw,64):
        small=min(64,draw-begin)
        seed=rng.integers(nseed,size=(small,nseed)); context=rng.integers(groups,size=(small,groups))
        res.append(primary[seed[:,:,None],context[:,None,:]].mean(axis=(1,2)))
    return np.quantile(np.concatenate(res),[.025,.975]).tolist()


def result_contrasts(cfg,p,raw):
    pairs={}
    for variant in cfg['modes']:
        pairs[variant]={}
        for placement in cfg['placements']:
            comparisons={}
            for width in p['data']['widths']:
                comparisons[str(width)]={}
                for arm in p['arms']:
                    block={}
                    for name in TASKS:
                        out={}
                        for measure in ('strict','single_view_accuracy','nll'):
                            vector=np.stack([raw[seed,arm,width,placement,variant,'target'][name][measure]-
                                             raw[seed,arm,width,placement,variant,'sham'][name][measure] for seed in p['paired_seeds']])
                            out[measure]={'target_minus_sham':float(vector.mean()),'by_seed':vector.mean(axis=1).tolist()}
                        block[name]=out
                    comparisons[str(width)][arm]=block
            pairs[variant][placement]=comparisons
    law=cfg['primary']; m=law['mode']; w=law['width']; b=law['placement']
    change=np.stack([np.stack([raw[s,a,w,b,m,'target']['equality']['strict']-raw[s,a,w,b,m,'sham']['equality']['strict'] for a in p['arms']]).mean(axis=0)
                    for s in p['paired_seeds']])
    estimate=float(change.mean()); endpoints=bootstrap(cfg,change); effects=change.mean(axis=1)
    signs=int((effects>0).sum())
    promoted=estimate>=law['minimum_gain'] and endpoints[0]>0 and signs>=law['minimum_favorable_seeds']
    primary={'paired_equality_strict_target_minus_sham':estimate,'paired_crossed_95':endpoints,'favorable_seed_count':signs,
             'by_seed':dict(zip(map(str,p['paired_seeds']),effects.tolist(),strict=True)),'paired_context_groups':change.shape[1],
             'paired_seed_groups':change.shape[0],'equal_weight_per_seed_arm_count':len(p['arms']),'registered_access_gain_passed':promoted,
             'mode':m,'width':w,'placement':b}
    return primary,pairs


def runtime_bounds(cfg,start,device):
    elapsed=monotonic()-start
    memory=old.peak(device)
    require(elapsed<=cfg['runtime']['application_seconds'],'registered E315 application time exhausted')
    require(memory['reserved_bytes']<=cfg['runtime']['reserved_bytes'],'registered E315 reserved-memory bound exceeded')
    return {'application_wall_seconds':elapsed,**memory}


def hook_canary(cfg,p,nets,device):
    """Fixed generated rows verify runtime compatibility before development parsing."""
    timed=cfg['diagnostic_resource_canary']
    cases={}
    for width in p['data']['widths']:
        x,y=generated.panel(p,'canary',width)
        layout=derive_layout(x[:8])
        require(np.array_equal(layout.oracle,y[:8]),'generated canary typed oracle failed')
        deck=tensor_deck(x[:8],y[:8],layout,device)
        cases[str(width)]={}
        for arm in p['arms']:
            model=nets[p['paired_seeds'][0],arm]
            baseline=execute(model,deck,device,only_logits=True,canary_all_tokens=True)
            expect_dtype=torch.bfloat16 if device=='cuda' else torch.float32
            require(baseline.shape==(64,width,2) and baseline.dtype==expect_dtype and torch.isfinite(baseline).all().item(),
                    'generated native shape, dtype or finite gate failed')
            audit={}
            for name,blocks in cfg['placements'].items():
                neutrality=[]
                for side in ('target','sham'):
                    patch=Intervention(blocks,'biased',side,0.,capture=False,verify_layout=True)
                    edited=execute(model,deck,device,patch,only_logits=True,canary_all_tokens=True)
                    require(bit_exact(baseline[:,:-1],edited[:,:-1]),'intervention changed an earlier classifier row')
                    require(len(patch.audit)==2 and all(row['qkv_dtype']==str(expect_dtype) and
                            row['native_read_dtype']==str(expect_dtype) and row['qkv_shape'][:3]==[64,4,width] and
                            row['replacement_pre_cast_dtype']==('torch.float32' if layer in blocks else None)
                            for layer,row in patch.audit.items()),'generated attention exact shape/precision check failed')
                    neutrality.append(edited)
                require(bit_exact(*neutrality),'zero-bias symmetric support names changed raw logits')
                audit[name]=patch.audit
            cases[str(width)][arm]={'earlier_classifier_rows_bit_identical':True,'zero_bias_support_symmetry_bit_identical':True,
                                     'attention_geometry':audit}
    timing={}
    for width in p['data']['widths']:
        x,y=generated.panel(p,'canary',width)
        deck=tensor_deck(x[:8],y[:8],derive_layout(x[:8]),device)
        timing[str(width)]={}
        for family,arm in [('wide','wide-qk-silu'),('bank','bank-qk-silu')]:
            model=nets[p['paired_seeds'][0],arm]
            def run_many(count,kind,blocks,side=None,bias=0.,capture=True):
                for _ in range(count):
                    patch=Intervention(blocks,kind,side,bias,capture=capture) if kind is not None else None
                    execute(model,deck,device,patch,only_logits=True)
            for name,args in {
                'native':(None,()),'native_capture':('capture',()),'both_shadow':('shadow',(0,1)),
                'both_plus6':('biased',(0,1),'target',6.),'both_hard':('hard',(0,1),'target')}.items():
                run_many(timed['warm_batches'],*args)
                _,values=old.measure(device,lambda:run_many(timed['measured_batches'],*args))
                timing[str(width)].setdefault(family,{})[name]=values['wall_seconds']/timed['measured_batches']
    projected=(sum(max(max(row.values()) for row in family.values()) for family in timing.values())*
               len(old.cells(p))*48*23*timed['projection_slack']+timed['drain_reserve_seconds'])
    return {'native_all_token_logit_checks':cases,'warm_measured_batch_wall_seconds':timing,
            'warm_B64_batches':timed['warm_batches'],'measured_B64_batches':timed['measured_batches'],
            'conservative_full_path_diagnostic_projection_seconds':projected,
            'projection_is_descriptive_physical_caps_enforced_directly':True}


def flash_phase(cfg,p,rows,dev,nets,decks,out,start,device):
    raw={}; safe={}
    for seed,arm in old.cells(p):
        key=f'{seed}:{arm}'
        safe[key]={}
        for width in p['data']['widths']:
            score=execute(nets[seed,arm],decks[width],device)
            summary=old.summarize(score)
            require(summary==rows[seed,arm]['receipt']['trajectory'][-1]['development'][str(width)]['full']==
                    dev['development_trajectory'][key][-1]['modes'][str(width)]['full'],
                    'native Flash replay differs from archived full-input metrics')
            safe[key][str(width)]=summary
            raw[seed,arm,width]=score
            runtime_bounds(cfg,start,device)
    receipt={'study':cfg['study'],'status':'all-native-flash-replays-exact','checkpoint_width_cells':len(raw),
             'development_metrics':safe,'terminal_receipts_sha256':dev['terminal_receipts_sha256'],
             'original_development_sha256':cfg['e301_development_sha256'],'held_opened':False}
    return raw,old.seal(out/'flash-replay.json',receipt)


def shadow_phase(cfg,p,nets,decks,native,out,start,device):
    report={}; failed=0
    for seed,arm in old.cells(p):
        key=f'{seed}:{arm}'; model=nets[seed,arm]; report[key]={}
        for width in p['data']['widths']:
            deck=decks[width]; original=native[seed,arm,width]
            stock=Intervention((),'capture',verify_layout=True)
            measured=execute(model,deck,device,stock)
            require(bit_exact(measured['bf16_or_fp32_logits'],original['bf16_or_fp32_logits']),
                    'reference telemetry modified original Flash logits')
            per_width={'stock_native_mass_and_rank':attention_report(stock,deck[1]),'placements':{}}
            for placement,blocks in cfg['placements'].items():
                patch=Intervention(blocks,'shadow',verify_layout=True)
                started=monotonic()
                reading=execute(model,deck,device,patch)
                drift=shadow_drift(original,reading)
                allowed=allowed_shadow(cfg,drift)
                if placement=='both':
                    failed+=int(not allowed)
                entry={'score':old.summarize(reading),'difference_from_exact_native_flash':drift,
                       'within_registered_tolerance':allowed,'terminal_access':attention_report(patch,deck[1]),
                       'lane_wall_seconds':monotonic()-started}
                per_width['placements'][placement]=entry
                runtime_bounds(cfg,start,device)
            report[key][str(width)]=per_width
    receipt={'study':cfg['study'],'status':'shadow-ready' if failed==0 else 'numerical-shadow-stop','held_opened':False,
             'all_layer_cells_checked':len(native),'all_layer_cells_failed':failed,
             'thresholds':cfg['shadow'],'conditions':report,'target_sham_outcomes_executed':False}
    return failed,old.seal(out/'neutral-shadow.json',receipt)


def treatment_phase(cfg,p,nets,decks,start,device):
    contrasts={}; conditions={}
    for seed,arm in old.cells(p):
        key=f'{seed}:{arm}'
        conditions[key]={}
        for width in p['data']['widths']:
            deck=decks[width]; width_row=conditions[key][str(width)]={}
            for placement,blocks in cfg['placements'].items():
                observed=width_row[placement]={}
                for variant in cfg['modes']:
                    observed[variant]={}
                    kind='hard' if variant=='hard' else 'biased'
                    for side in ('target','sham'):
                        patch=Intervention(blocks,kind,side,cfg['boosts'].get(variant,0.),verify_layout=True)
                        begin=monotonic()
                        result=execute(nets[seed,arm],deck,device,patch)
                        contrasts[seed,arm,width,placement,variant,side]=minimal_read(result)
                        observed[variant][side]={'score':old.summarize(result),'terminal_access':attention_report(patch,deck[1]),
                                                 'lane_wall_seconds':monotonic()-begin}
                        runtime_bounds(cfg,start,device)
    primary,paired=result_contrasts(cfg,p,contrasts)
    return {'conditions':conditions,'paired_mean_differences_by_architecture_and_qk':paired,'registered_primary':primary}


def run(args):
    started=monotonic()
    cfg,p,canary,dev=manifest()
    runtime=old.runtime(p,'cuda')
    require(torch.backends.cuda.matmul.allow_tf32 is False and runtime['gpu']==cfg['runtime']['gpu'],'unsuitable diagnostic hardware')
    old.synchronize('cuda')
    torch.cuda.reset_peak_memory_stats()
    rows=authenticated_checkpoints(cfg,p,canary,dev,args.fit_work)
    nets,anchors=loaded_checkpoints(p,rows,'cuda')
    args.phase='generated-cuda-canary'
    canary_check=hook_canary(cfg,p,nets,'cuda')
    canary_pin=old.seal(args.output/'generated-hook-canary.json',{'study':cfg['study'],'check':canary_check,
                        'held_opened':False,'native_development_opened':False,'weights_sha256':anchors})
    runtime_bounds(cfg,started,'cuda')
    args.phase='exact-native-flash'
    decks,source=panels(p,canary,'cuda')
    source_pin=old.seal(args.output/'development-source.json',{'study':cfg['study'],'source':source,'held_opened':False})
    native,replay_pin=flash_phase(cfg,p,rows,dev,nets,decks,args.output,started,'cuda')
    args.phase='neutral-shadow'
    failed,shadow_pin=shadow_phase(cfg,p,nets,decks,native,args.output,started,'cuda')
    aggregate={'study':cfg['study'],'plan_sha256':LOCK_PIN,'prospective_sha256':cfg['prospective_sha256'],
               'original_development_sha256':cfg['e301_development_sha256'],'runtime':runtime,'held_opened':False,
               'development_only':True,'frozen_checkpoint_files_and_tensors_sha256':anchors,
               'source_sha256':source_pin,'native_replay_sha256':replay_pin,'neutral_shadow_sha256':shadow_pin,
               'generated_hook_canary_sha256':canary_pin,'shadow_failed_checkpoint_width_cells':failed,
               'fp32_access_statistics_are_reference_probabilities_on_actual_bf16_projections':True,
               'target_sham_outcomes_executed':failed==0,
               'terminal_status':'numerical-shadow-stop' if failed else 'complete'}
    if failed==0:
        args.phase='registered-target-sham'
        aggregate.update(treatment_phase(cfg,p,nets,decks,started,'cuda'))
    args.phase='final-frozen-state-verification'
    preserved(p,rows,nets,anchors)
    aggregate['frozen_states_reauthenticated']=True
    aggregate['diagnostic_resources']=runtime_bounds(cfg,started,'cuda')
    old.seal(args.output/'aggregate.json',aggregate)
    print('E315 '+aggregate['terminal_status'],flush=True)


def main():
    parser=ArgumentParser()
    parser.add_argument('--fit-work',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(mode=0o700,parents=False,exist_ok=False)
    args.phase='source-and-frozen-checkpoints'
    try:
        run(args)
    except Exception as error:
        old.seal(args.output/'stop.json',{'study':'kam-e315-e301-last-query-operand-access-v1','status':'runtime-stop',
                                        'phase':args.phase,'failure_type':type(error).__name__,'held_opened':False})
        raise


if __name__=='__main__':
    main()
