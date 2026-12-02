"""Authenticated closed-held frozen-probe fitting and evaluation on one L4."""
from argparse import ArgumentParser
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import run_e290 as e290
from diagnose_e303 import donor_indices
from evaluate_e308 import LEARNED, VARIANTS, WIDTHS, assessment, capture, choices, replay_terminal
from probe_e308 import covariance, fit_probe, training_schedule
from source_e303 import authenticated_fits
from source_e308 import LOCK, Role, domain_geometry, generated_role, prior_custody, teacher_vectors, verify_stage


def readonly_snapshot(models):
    e290.need(all(not any(param.requires_grad for param in model.parameters()) for model in models.values()),'checkpoint gradients unexpectedly enabled')
    return {f'{seed}-{arm}':e290.weight_pin(model) for (seed,arm),model in models.items()}


def checkpoint_file_snapshot(p,rows):
    result={}
    for seed,arm in e290.cases(p):
        r=rows[seed,arm]; final=p['fit_updates']
        returned=e290.digest(r['directory']/f'checkpoint-{final}.pt')
        e290.need(returned==r['terminal']['checkpoints'][str(final)]['sha256'],'checkpoint file changed')
        result[f'{seed}-{arm}']=returned
    return result


def references(role):
    return {'teacher/oracle4':{'oracle':[role.teacher.double()]},
            'zero/zero4':{'zero':[torch.zeros_like(role.teacher,dtype=torch.float64)]}}


def train_probes(cfg,p,models,fit,cal,guard,*,device='cuda'):
    timing={}
    plan,pin=training_schedule(cfg,fit.y.numel())
    fitted={}
    cal_panel=references(cal)
    report={}
    features_a={}; features_b={}
    for tag,(adaptive,_) in LEARNED.items():
        for seed in p['paired_seeds']:
            m=models[seed,adaptive]
            (fa,aa),fit_wall,fit_cuda=e290.clocks(device,lambda:capture(m,fit,cfg['physical_episode_batch'],device))
            (fb,bb),cal_wall,cal_cuda=e290.clocks(device,lambda:capture(m,cal,cfg['physical_episode_batch'],device))
            alias=f'{tag}:{seed}'
            timing[alias]={'fit_extraction':aa,'calibration_extraction':bb,'fit_wall_seconds':fit_wall,'fit_device_seconds':fit_cuda,
                           'calibration_wall_seconds':cal_wall,'calibration_device_seconds':cal_cuda}
            for width in WIDTHS:
                key=f'{tag}/{width}',str(seed)
                features_a[key]=fa[width]; features_b[key]=fb[width]
            guard()
    raw_key=('raw/raw4','raw')
    features_a[raw_key],features_b[raw_key]=fit.raw,cal.raw
    for (tag,seq), raw in features_a.items():
        seed=int(seq) if seq!='raw' else p['paired_seeds'][0]
        cal_feat=features_b[tag,seq]
        selected,row = fit_probe(cfg,raw,fit.teacher,fit.nonzero,cal_feat,cal.teacher,cal.nonzero,seed,plan,device,guard)
        fitted[tag,seq]=selected
        report[f'{tag}/{seq}']=row
        variants=cal_panel.setdefault(tag,{name:[] for name in VARIANTS})
        for name in VARIANTS:
            variants[name].append(selected.predict(cal_feat,cal.nonzero,name))
        guard()
    for w in WIDTHS:
        for seed in p['paired_seeds']:
            endings=[report[f'{tag}/{w}/{seed}']['silu_initial_sha256'] for tag in LEARNED]
            e290.need(len(set(endings))==1,'shallow probe initialization differed within paired seed and width')
    e290.need(len(fitted)==len(report)==21 and all(x['silu_optimizer_steps']==cfg['silu']['updates'] for x in report.values()),
              'the entire deterministic probe factorial did not finish')
    return fitted,cal_panel,report,pin,timing


@torch.no_grad()
def reconstruct(p,cfg,models,role,probes,guard,*,device='cuda'):
    original={}; outputs=references(role); timings={}
    x,y=role.x.to(device),role.y.to(device)
    donors=y[donor_indices(len(y)).to(device)]
    for tag,(adaptive,static) in LEARNED.items():
        original[tag]={'native_adapted':[],'native_static':[],'native_adapted_dyad_donor':[]}
        for seed in p['paired_seeds']:
            model=models[seed,adaptive]
            (features,data),seconds,event=e290.clocks(device,lambda:capture(model,role,cfg['physical_episode_batch'],device))
            timings[f'{tag}:{seed}']={**data,'capture_wall_seconds':seconds,'capture_device_seconds':event}
            for name,w in WIDTHS.items():
                key=f'{tag}/{name}'
                group=outputs.setdefault(key,{v:[] for v in VARIANTS})
                for v in VARIANTS:
                    result=probes[key,str(seed)].predict(features[name],role.nonzero,v)
                    group[v].append(result)
            original[tag]['native_adapted'].append(e290.score_windows(p,e290.episodes(p,model,x,y),y))
            original[tag]['native_static'].append(e290.score_windows(p,e290.episodes(p,models[seed,static],x,y),y))
            original[tag]['native_adapted_dyad_donor'].append(e290.score_windows(p,e290.episodes(p,model,x,donors),y))
            guard()
    outputs['raw/raw4']={name:[probes['raw/raw4','raw'].predict(role.raw,role.nonzero,name)] for name in VARIANTS}
    return outputs,{tag:{mode:np.stack(pairs) for mode,pairs in row.items()} for tag,row in original.items()},timings


def run(a):
    cfg,c,p,canary,dev,prior=verify_stage()
    e290.need(a.fit_work.is_dir() and a.fit_work.resolve()!=a.output.resolve(),'distinct authenticated E290 input and E308 output roots required')
    runtime=e290.runtime(p,'cuda')
    limit=cfg['limits']
    started=perf_counter()
    torch.cuda.reset_peak_memory_stats()

    def guard():
        e290.need(perf_counter()-started<=limit['application_seconds'] and torch.cuda.max_memory_reserved()<=limit['allocator_reserve_bytes'],
                  'registered E308 application or allocator limit exceeded')

    rows,pins=authenticated_fits(c,p,dev,a.fit_work)
    endpoint=prior['endpoint-replay.json']
    e290.need(pins==endpoint['e290_terminal_pins'],'E303 prior terminal authority differs')
    models,checks=replay_terminal(cfg,p,rows,dev,canary,endpoint,guard)
    frozen=readonly_snapshot(models)
    checkpoint_pins=checkpoint_file_snapshot(p,rows)
    # Real hook validation on an already-authorized miniature timing fixture, before either probe role.
    original_runtime=p['runtime']
    batch=cfg['physical_episode_batch']
    count=(original_runtime['generated_warm_updates']+original_runtime['generated_timed_updates'])*batch
    fx,fy,_,canary_commit=e290.source(p,p['generated_canary_seed'],'generated_fixture',count)
    e290.need(canary_commit==canary['canary_tape'],'inherited generated hook-canary source differs')
    fx,fy=fx[:batch],fy[:batch]
    oracle,raw,visible=teacher_vectors(fx)
    small=Role('inherited-timing-prefix',fx,fy,oracle,raw,visible,e290.info_pin(fx,fy))
    physical_hook_canary={}
    for family,(adaptive,_) in LEARNED.items():
        _,usage=capture(models[p['paired_seeds'][0],adaptive],small,cfg['physical_episode_batch'],'cuda')
        physical_hook_canary[family]=usage
    guard()
    lock_path=a.output/'endpoint-replay.json'
    endpoint_pin=e290.seal(lock_path,{'study':cfg['study'],'lock_sha256':LOCK,'frozen_checkpoints':20,
                 'e303_endpoint_sha256':cfg['e303_receipts']['endpoint-replay.json'],'runtime':runtime,
                 'initialization_and_endpoint_checks':checks,'e290_checkpoint_files_sha256':checkpoint_pins,
                 'real_l4_hook_canary_on_existing_generated_timing_role':physical_hook_canary,
                 'e290_terminal_pins':pins,'e308_production_roles_constructed':False,'e290_original_held_opened':False})
    prior_seen=prior_custody(cfg,c,p,canary,prior)
    tables,geometry=domain_geometry(cfg)
    guard()
    fit=generated_role(cfg,tables,'fit',prior_seen)
    cal=generated_role(cfg,tables,'calibration',prior_seen)
    fitted,reps,report,order,timing=train_probes(cfg,p,models,fit,cal,guard)
    ridge,curve=choices(cfg,p,cal,reps)
    guard()
    e290.need(readonly_snapshot(models)==frozen,'a frozen model changed during teacher fit/calibration')
    e290.need(checkpoint_file_snapshot(p,rows)==checkpoint_pins,'a checkpoint file changed during fit/calibration')
    expected={'study':cfg['study'],'lock_sha256':LOCK,'endpoint_replay_sha256':endpoint_pin,
           'source_direction_roles':geometry,'fit_tape':fit.pin,'calibration_tape':cal.pin,'assessment_constructed':False,
           'checkpoint_tensors_sha256':frozen,'probe_optimizer':cfg['silu'],'probe_optimizers_completed':21,
           'probe_common_order_sha256':order,'probe_picks':report,'prefix_regularizer_picks':ridge,'prefix_calibration_late_nmse':curve,
           'teacher_coefficient_prior':e290.normalizer()['coefficient_prior'],'unchanged_e290_nmse_normalizer':e290.normalizer(),
           'fit_teacher_covariance':covariance(fit.teacher),'calibration_teacher_covariance':covariance(cal.teacher),
           'fit_supervision':'signed coordinate only; episode response labels used in prefix calibration after decoded transforms are picked',
           'fit_and_calibration_clocks':timing,'original_e290_held_constructed':False}
    release_file=a.output/'calibration-seal.json'
    release=e290.seal(release_file,expected)
    check=lambda: all(fitted[tag,seq].state_pin()==report[f'{tag}/{seq}']['probe_selected_tensor_sha256'] for tag,seq in fitted)
    e290.need(check(),'a probe changed before assessment release')
    held=generated_role(cfg,tables,'assessment',prior_seen,release=(release_file,release),expected=expected)
    output,original,clock=reconstruct(p,cfg,models,held,fitted,guard)
    results=assessment(cfg,p,held,output,ridge,original)
    guard()
    e290.need(readonly_snapshot(models)==frozen and checkpoint_file_snapshot(p,rows)==checkpoint_pins and check(),
              'teacher probe or archived encoder mutated in assessment')
    summary={'study':cfg['study'],'lock_sha256':LOCK,'status':'sealed-generated-teacher-coordinate-diagnostic',
             'runtime':runtime,'e303_receipts':cfg['e303_receipts'],'endpoint_replay_sha256':endpoint_pin,
             'calibration_sha256':release,'assessment_tape':held.pin,'assessments_use_picks_from_calibration_only':True,
             'generated_source_custody':prior_seen.aggregate(),'source_direction_roles':geometry,
             'unchanged_e290_nmse_normalizer':e290.normalizer(),'frozen_encoder_parameters_changed':False,
             'original_e290_held_constructed':False,'probe_weights_or_raw_input_or_observations_exported':False,
             'application_wall_seconds':perf_counter()-started,'peak_cuda_allocator':e290.memory('cuda'),
             'assessment_extraction_clocks':clock,'results':results}
    return e290.seal(a.output/'aggregate.json',summary)


def main():
    os.umask(0o077)
    p=ArgumentParser(description=__doc__)
    p.add_argument('--fit-work',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(mode=0o700)
    try:
        pin=run(args)
    except (ValueError,OSError,RuntimeError,AssertionError,KeyError,TypeError,AttributeError) as error:
        stop=e290.seal(args.output/'stop.json',{'status':'stopped','lock_sha256':LOCK,'error_class':type(error).__name__,
              'message':str(error).split('\n',1)[0][:350],'assessment_is_complete':False,'e290_original_held_opened':False})
        print('E308 stopped',stop,flush=True)
        raise SystemExit(2) from error
    print('E308 exact aggregate',pin,flush=True)


if __name__=='__main__':
    main()
