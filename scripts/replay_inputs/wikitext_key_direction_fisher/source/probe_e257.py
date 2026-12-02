"""Authenticated E249 development-only angular and label-sensitivity probe."""
from argparse import ArgumentParser
from gc import collect
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from custody_e249 import authentic_schema, check_snapshot,read_json,readiness,release_gate
from fisher_core import edits, forward, need, predict, tv
from run_e249 import batch_move,build,hash_path,import_model,param_pin,peak,raw_equal,runtime,score,write

HERE=Path(__file__).resolve().parent


def fixed_roster(fit_root, release, cfg, lock):
    work=[]
    for r in release['ordered_arms']:
        seed,arm=r['seed'],r['arm']
        base=fit_root/f'seed-{seed}'/arm
        t=read_json(base/'terminal.json',r['terminal_sha256'])
        need(t['arm']==arm and t['seed']==seed and t['pins']==r['pins'] and
            t['held_text_or_offset_plan_opened'] is False and
            t['initial_tensor_sha256']==r['initial_tensor_sha256'] and
            t['fixed_data_ages'][-1]==r['equal_data_final'] and
            [x['steps'] for x in t['fixed_data_ages']]==cfg['development_ages'], 'Wrong exact original arm/ledger')
        for age in [x for x in t['fixed_data_ages'] if x['steps'] in lock['checkpoint_ages']]:
            p=base/f"checkpoint-data-{age['steps']}.pt"
            need(p.stat().st_size==age['checkpoint']['bytes'] and hash_path(p)==age['checkpoint']['sha256'],
                 'Fixed data checkpoint disappeared or diverged after the fit release')
            work.append((r,age,p))
    need([(r['seed'],r['arm'],age['steps']) for r,age,_ in work]==
         [(s,a,n) for s in lock['seeds'] for a in lock['arms'] for n in lock['checkpoint_ages']],
         'Native 27 frozen states or order changed')
    return work


def load(legacy,cfg,r,age,p):
    start=monotonic()
    n,o,initial=build(legacy,cfg,r['arm'],r['seed'])
    need(initial==r['initial_tensor_sha256'],'Wrong pinned historical model initialization')
    step=age['steps']
    state=check_snapshot(p,age['checkpoint'],r['seed'],r['arm'],'equal-data-age',step,
          age['training_prefix_sha256'],r['pins'],authentic_schema(n),cfg,initial if step==0 else None)
    n.load_state_dict(state['model'],strict=True)
    n.eval()
    del o,state
    torch.cuda.synchronize()
    return n,monotonic()-start


def key_limits(stats,lim):
    need(stats['admissible']/stats['total']>=lim['minimum_admissible_key_fraction'] and
         stats['max_relative_norm_error']<=lim['maximum_post_bf16_relative_key_norm_error'] and
         stats['max_radians_error']<=lim['maximum_post_bf16_angle_error_radians'] and
         len(stats['mean_achieved_radians'])==4,'Actual signed BF16 angular budget or key norm missed')


def make_noise(lock,b,shape,device):
    g=torch.Generator(device='cpu').manual_seed(lock['rademacher_seed']+b)
    return (torch.randint(0,2,shape,generator=g,dtype=torch.int8).to(device)*2-1)


def summarize_batch(net,x,y,positions,noise,lock,bypass=True):
    z_raw,_=forward(net,x,positions)
    z0,base=forward(net,x,positions,'no-op')
    need(raw_equal(z_raw,z0),'Layer-zero telemetry no-op differs from native forward')
    gold=y[:,positions]
    out={}; allstats={}
    for angle_name in ('main_angle','half_angle'):
        theta=lock[angle_name]
        panel,stats=edits(base['key_raw'],base['key_native'],noise,theta)
        key_limits(stats,lock['limits'])
        allstats[angle_name]=stats
        for d in ('shape','random'):
            zp,first=forward(net,x,positions,panel[d+'/plus'])
            zm,second=forward(net,x,positions,panel[d+'/minus'])
            pred=predict(z0,zp,zm,gold,theta)
            attn=tv(first['attention'],second['attention'])
            for name,v in pred.items():
                out[f'{angle_name}/{d}/{name}']=v.mean(1).cpu().numpy()
            out[f'{angle_name}/{d}/first_layer_symmetric_attention_tv']=attn.mean(dim=(1,2)).cpu().numpy()
            for h,c in enumerate(attn.mean(dim=2).T):
                out[f'{angle_name}/{d}/attention_tv_head_{h}']=c.cpu().numpy()
    if bypass:
        zb,trace=forward(net,x,positions,'identity-bypass')
        native=predict(z0,zb,z0,gold,lock['main_angle'])
        out['native_layer0_bypass_minus_stock_nll']=(native['plus_nll']-native['baseline_nll']).mean(1).cpu().numpy()
        out['native_layer0_bypass_vs_stock_kl']=native['plus_kl'].mean(1).cpu().numpy()
        at=tv(base['attention'],trace['attention'])
        out['native_layer0_bypass_vs_stock_attention_tv']=at.mean(dim=(1,2)).cpu().numpy()
        if not net.blocks[0].attn.shape_key:
            need(raw_equal(zb,z0) and bool((at==0).all()),'Identity-by-identity bypass is not exact')
    end,_=forward(net,x,positions)
    need(raw_equal(z_raw,end),'Original evaluation path changed after angular or bypass edits')
    need(all(np.isfinite(v).all() for v in out.values()),'Nonfinite directional diagnostic')
    return out,allstats


def panel(net,rows,cfg,lock,again):
    pos=torch.tensor(lock['scored_queries'],device='cuda')
    sections={}; actual={}
    for offset in range(0,len(rows),cfg['batch']):
        x,y=batch_move(rows[offset:offset+cfg['batch']])
        h=cfg['model_shape'][1]
        noise=make_noise(lock,offset//cfg['batch'],(len(x),h,x.shape[-1],cfg['model_shape'][0]//h),x.device)
        row,diag=summarize_batch(net,x,y,pos,noise,lock,again)
        for key,val in row.items(): sections.setdefault(key,[]).append(val)
        for angle,d in diag.items(): actual.setdefault(angle,[]).append(d)
    metrics={k:np.concatenate(v) for k,v in sections.items()}
    stats={}
    for angle,ds in actual.items():
        stats[angle]={'key_fraction':sum(t['admissible'] for t in ds)/sum(t['total'] for t in ds),
            'maximum_bf16_relative_norm_error':max(v['max_relative_norm_error'] for v in ds),
            'maximum_bf16_angular_error_radians':max(v['max_radians_error'] for v in ds),
            'batches':len(ds),'mean_achieved_radians':{k:float(np.mean([v['mean_achieved_radians'][k] for v in ds]))
              for k in ds[0]['mean_achieved_radians']}}
    return metrics,stats


def generated_probe(net,cfg,lock):
    rng=np.random.default_rng(lock['generated_seed'])
    rows=rng.integers(0,256,size=(cfg['batch'],129),dtype=np.uint8)
    pos=torch.tensor(lock['scored_queries'],device='cuda')
    x,y=batch_move(rows)
    h=cfg['model_shape'][1]
    noise=make_noise(lock,0,(len(x),h,x.shape[-1],cfg['model_shape'][0]//h),x.device)
    torch.cuda.synchronize()
    start=monotonic()
    one,stats=summarize_batch(net,x,y,pos,noise,lock,True)
    torch.cuda.synchronize(); time0=monotonic()-start
    two,_=summarize_batch(net,x,y,pos,noise,lock,True)
    torch.cuda.synchronize(); time1=monotonic()-start-time0
    need(all(np.array_equal(one[k],v) for k,v in two.items()),'Full-shape repeated generated angle result changed')
    earlier=pos[pos<64]
    mutation=x.clone();mutation[:,64:]=(mutation[:,64:]+5)%256
    for raw in (x,mutation):
        _,native=forward(net,raw,earlier,'no-op')
        edit,diag=edits(native['key_raw'],native['key_native'],noise,lock['main_angle'])
        key_limits(diag,lock['limits'])
        earlier_logits,_=forward(net,raw,earlier,edit['shape/plus'])
        if raw is x:
            orig=earlier_logits
        else:
            need(raw_equal(orig,earlier_logits),'Nonlinear key edit violated future causal isolation')
    need(one['main_angle/shape/first_layer_symmetric_attention_tv'].mean()>0 and
        one['main_angle/shape/predictive_fisher'].mean()>0,'Generated use and predictive sensitivity controls are both zero')
    return {'repeated_generated_exact':True,'earlier_angular_probe_future_isolated_bits':True,
            'positive_generated_local_attention_and_prediction':True,'key_angle_and_norm_controls_valid':True,
            'generated_batch_seconds':[time0,time1], 'dtype_and_backend':'BF16 fused Flash',
            'native_text_or_existing_model_scores_opened':False}


def intervals(x,draw):
    mean=x.mean(0)
    return {'fixed_seed_mean':float(mean.mean()),'by_seed':list(map(float,x.mean(1))),
            'bootstrap95_article_pairs_fixed_seeds':np.quantile(mean[draw].mean(1),[.025,.975]).tolist(),
            'favorable_seed_count':int((x.mean(1)>0).sum())}


def aggregate(rows,lock):
    s=lock['seeds']; ages=lock['checkpoint_ages']; arms=lock['arms']; seed_count=len(s)
    rng=np.random.default_rng(lock['interval_seed'])
    ix=rng.integers(0,lock['subsample'],size=(lock['interval_draws'],lock['subsample']))
    signed={}
    abs_group={}
    for arm in arms:
        signed[arm]={}
        abs_group[arm]={}
        for age in ages:
            cases=[rows[k,arm,age] for k in s]
            series={k:np.stack([r[k] for r in cases]) for k in cases[0]}
            g={angle:series[f'{angle}/shape/signed_nll_benefit']-series[f'{angle}/random/signed_nll_benefit']
               for angle in ('main_angle','half_angle')}
            signed[arm][age]=g
            probe={'all_metrics':{n:float(r.mean()) for n,r in series.items()},
                    'shape_vs_random_signed':{angle:intervals(a,ix) for angle,a in g.items()}}
            for direction in ('shape','random'):
                a,b=(probe['all_metrics'][f'{r}/{direction}/predictive_fisher'] for r in ('main_angle','half_angle'))
                ratio=abs(a-b)/max(a,b,1e-15)
                c,d=(probe['all_metrics'][f'{r}/{direction}/curvature_2kl_over_theta2'] for r in ('main_angle','half_angle'))
                probe[f'{direction}_angle_scale_check']={'relative_fisher_change':ratio,
                    'fisher_scale_stable':bool(ratio<=lock['limits']['coarse_to_half_fisher_relative_tolerance']),
                    'main_2kl_over_theta2_to_fisher_ratio':c/max(a,1e-15),'half_2kl_over_theta2_to_fisher_ratio':d/max(b,1e-15)}
            if age==ages[-1]:
                probe['finite_native_bypass_nll']=intervals(series['native_layer0_bypass_minus_stock_nll'],ix)
            abs_group[arm][str(age)]=probe
    late={}
    for a in arms:
        late[a]={k:intervals(signed[a][ages[-1]][k]-signed[a][ages[0]][k],ix) for k in ('main_angle','half_angle')}
    g=lock['primary']; main=late[g['arm']]['main_angle']
    passed=main['fixed_seed_mean']>=g['late_minus_initial_minimum_nll_gain'] and main['bootstrap95_article_pairs_fixed_seeds'][0]>0 and main['favorable_seed_count']>=g['minimum_positive_seed_count']
    return {'absolute_fixed_arm_age_metrics':abs_group,'late_minus_initial_shape_vs_random_nll':late,'primary':g,
            'registered_material_directional_utility_gate':bool(passed),'seed_order':s}


def main(a):
    start=monotonic()
    lock=read_json(HERE/'LOCK_E257.json',a.lock_sha256)
    need((a.source_sha256,a.generated_sha256,a.config_sha256,a.fit_release_sha256)==
         tuple(lock[k] for k in ('source_receipt_sha256','generated_receipt_sha256','fit_config_sha256','fit_release_sha256')),
         'E257 opened an unregistered authority')
    cfg,locked,source,pins=readiness(a)
    env=runtime(cfg)
    proof=release_gate(a.fit_release,a.fit_release_sha256,source,cfg,pins)
    paths=fixed_roster(a.fit_root,proof,cfg,lock)
    legacy=import_model(a.history,a.history_manifest,cfg)
    need(a.development_file.name=='development-windows.u8' and not a.development_file.is_symlink(),
         'E257 accepts only the original named and bound development windows')
    a.out.mkdir(mode=0o700)
    ci=lock['limits']
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        item=next(x for x in paths if x[0]['arm']=='key-first' and x[1]['steps']==977)
        net,cost=load(legacy,cfg,*item)
        canary=generated_probe(net,cfg,lock)
        resources=peak()
        del net
        collect(); torch.cuda.empty_cache()
        elapsed=monotonic()-start
        nb=lock['subsample']//cfg['batch']
        per=max(canary['generated_batch_seconds'])
        projected=elapsed+ci['generated_runtime_headroom']*len(paths)*(cost+(nb+3)*per)+ci['closeout_seconds']
        ok=projected<=ci['max_projected_seconds'] and max(resources.values())<=ci['peak_bytes']
        pin=write(a.out/'generated-admission.json',{'study':lock['study'],'passed':ok,'notes':canary,'peak':resources,
                'projected_wall_s':projected,'worst_generated_b16_s':per,'original_full_checkpoint_reload_elapsed_s':cost,
                'original_development_source_opened':False,'held_or_train_source_opened':False})
        need(ok,'One L4 generated admission missed the reserved application scope')
        raw=a.development_file.read_bytes()
        need(len(raw)==cfg['development_windows']*cfg['physical_row_bytes'] and
             sha256(raw).hexdigest()==source['development_window_bytes_sha256'],'Exact reused development panel changed')
        dev=np.frombuffer(raw,dtype=np.uint8).reshape((cfg['development_windows'],cfg['physical_row_bytes']))
        ix=sorted(range(len(dev)),key=lambda i:sha256(f"{lock['subset_salt']}:{i}".encode()).hexdigest())[:lock['subsample']]
        selected=dev[ix]
        all_rows={}; audits=[]
        for r,age,p in paths:
            need(monotonic()-start<=ci['application_seconds'],'Frozen development derivative run exceeded wall cap')
            torch.cuda.reset_peak_memory_stats()
            net,time_s=load(legacy,cfg,r,age,p)
            original=score(net,dev,cfg['batch'])
            need(original==age['development'],'Inherited complete-development baseline is not exact')
            net.eval()
            w_before=param_pin(net)
            observed,geom=panel(net,selected,cfg,lock,age['steps']==cfg['fixed_data_steps'])
            need(param_pin(net)==w_before,'Angular intervention mutated fixed ModelDecoder parameters')
            resources=peak()
            need(max(resources.values())<=ci['peak_bytes'],'Fixed L4 allocator cap crossed')
            all_rows[r['seed'],r['arm'],age['steps']]=observed
            audits.append({'seed':r['seed'],'arm':r['arm'],'age':age['steps'],'checkpoint_sha256':age['checkpoint']['sha256'],
                 'original_full_development_exact':True,'original_model_parameters_unchanged':True,
                 'exact_archived_development_metrics':original,'load_seconds':time_s,'key_angular_controls':geom,'peak':resources})
            del net
            collect(); torch.cuda.empty_cache()
    elapsed=monotonic()-start
    need(elapsed<=ci['application_seconds'],'Frozen development derivative run exceeded wall cap')
    data=aggregate(all_rows,lock)
    print(write(a.out/'aggregate.json',{'study':lock['study'],'status':'complete-fixed-development-mechanism-probe',
         'lock_sha256':a.lock_sha256,'fit_release_sha256':a.fit_release_sha256,'source_sha256':a.source_sha256,
         'generated_admission_sha256':pin,'development_scope':'reused E249 publisher development subset, no model training or held outcome access',
         'runtime':env,'matched_fixed_ages':lock['checkpoint_ages'],'development_articles':lock['subsample'],
         'readout_queries_per_article':len(lock['scored_queries']),'layer':0,'elapsed_s':elapsed,'checks':audits,
         'per_article_values_keys_or_held_inputs_exported':False,**data}))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('fit-release','fit-root','generated-receipt','source-receipt','history','history-manifest','development-file','out'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('lock-sha256','config-sha256','source-sha256','generated-sha256','fit-release-sha256'):
        p.add_argument('--'+k,required=True)
    main(p.parse_args())
