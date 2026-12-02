"""Frozen native extraction and teacher/prefix assessments for E308."""
import math

import numpy as np
import torch

from adaptive_readout import COEFFICIENT_PRIOR, normalize
from diagnose_e303 import donor_indices, pair_weights, paired, predict
from evaluate_e290 import reload
import run_e290 as e290
from probe_e308 import covariance, summarize


LEARNED={'T1':('T1-adaptive','T1-static'),'K4':('K4-adaptive','K1-static')}
WIDTHS={'pre32':32,'post4':4}
VARIANTS=('affine','silu','selected')
TEACHER_PRIOR=torch.tensor(COEFFICIENT_PRIOR,dtype=torch.float64)


def exact(a,b):
    return (a.shape==b.shape and a.dtype==b.dtype and
            torch.equal(a.reshape(-1).contiguous().view(torch.uint8),b.reshape(-1).contiguous().view(torch.uint8)))


@torch.no_grad()
def replay_terminal(cfg,p,rows,development,canary,endpoint,guard):
    models,verified={},{}
    x,y,_,pins=e290.source(p,p['development_seed'],'validation',p['development_episodes'])
    e290.need(pins==canary['source_receipt']['development']==endpoint['development_tape'], 'underlying development input differs')
    device='cuda'
    x,y=x.to(device),y.to(device)
    for seed,arm in e290.cases(p):
        model=reload(p,seed,arm,rows[seed,arm],device).requires_grad_(False).eval()
        value=e290.metrics(p,e290.score_windows(p,e290.episodes(p,model,x,y),y))
        digest=e290.weight_pin(model)
        key=f'{seed}-{arm}'; inherited=endpoint['endpoint_aggregates'][key]
        expected=development['per_fit_receipts'][key]['development_curve'][str(p['fit_updates'])]
        e290.need(value==expected==inherited['metrics'] and digest==inherited['model_tensor_sha256'],
                  'E290 original endpoint or E303 checkpoint bits differ')
        models[seed,arm]=model
        verified[key]={'metrics':value,'model_tensor_sha256':digest}
        guard()
    return models,verified


@torch.no_grad()
def capture(frozen,role,batch_size,device):
    shapes=[]; observed=[]; f32=[]; f4=[]

    def watch(_,args):
        e290.need(len(args)==1 and args[0].shape==(batch_size*24,9,32) and args[0].dtype==torch.float32,
                  'unexpected original pre-head operand geometry')
        hidden=args[0]
        observed.append(hidden[:,-1].detach().clone())
        shapes.append(list(hidden.shape))

    e290.need(not any(p.requires_grad for p in frozen.parameters()) and not frozen.training and role.x.shape[0]%batch_size==0,
              'encoder extraction requires a frozen original batch')
    for raw,nonzero in zip(role.x.split(batch_size),role.nonzero.split(batch_size),strict=True):
        batch=raw.to(device)
        installed=frozen.encoder.lm_head.register_forward_pre_hook(watch)
        try:
            head=frozen.encoder(batch.flatten(0,1))[:,-1]
        finally:
            installed.remove()
        e290.need(len(observed)==1 and head.shape==(batch_size*24,4) and head.dtype==torch.float32,
                  'original full encoder invocation was not observed exactly once')
        final=normalize(head.reshape(batch_size,24,4))*nonzero.to(device)
        verify=e290.features(frozen,batch)
        e290.need(exact(final,verify),'normalized post-head path differs byte-for-byte')
        f32.append(observed.pop().reshape(batch_size,24,32).cpu())
        f4.append(final.cpu())
    z={'pre32':torch.cat(f32),'post4':torch.cat(f4)}
    e290.need(all(t.dtype==torch.float32 and t.shape==(*role.y.shape,w) and torch.isfinite(t).all() and
                  not t.requires_grad for (t,w) in ((z[k],WIDTHS[k]) for k in z)),'nonfinite trainable or malformed frozen representations')
    return z,{'native_encoder_input_shape':shapes[0][:2], 'pre_head_hook_operand_shape':shapes[0],
              'all_post_head_four_vectors_bit_exact':True, 'physical_encoder_batches':len(shapes),
              'checked_rows':role.y.numel(),'capture_uses_scalar_labels':False}


def mse_values(p,h,y,lam,prefix=None):
    response=y.double()
    allowed=response if prefix is None else prefix.double()
    return e290.score_windows(p,predict(h.double(),allowed,TEACHER_PRIOR,lam),response)


def choices(cfg,p,cal,decoded):
    picks,curves={},{}
    for basis,model_sets in decoded.items():
        picks[basis]={}; curves[basis]={}
        for variant, feature_bank in model_sets.items():
            points=[]
            for lam in cfg['prefix']['grid']:
                raw=[mse_values(p,feature,cal.y,lam) for feature in feature_bank]
                metric=float(np.stack(raw)[:,:,p['window_order'].index('late')].mean()/e290.normalizer()['value'])
                e290.need(math.isfinite(metric),'nonfinite prefix calibration')
                points.append((lam,metric))
            value=min(points,key=lambda row:(row[1],-float(row[0])))[0]
            picks[basis][variant]=value
            curves[basis][variant]=dict(points)
    return picks,curves


def role_metrics(p,seed_episode):
    pooled=e290.metrics(p,seed_episode.reshape(-1,seed_episode.shape[-1]))
    by_seed={} if len(seed_episode)==1 else {str(seed):e290.metrics(p,values)
            for seed,values in zip(p['paired_seeds'],seed_episode,strict=True)}
    return {'pooled':pooled,'by_checkpoint_seed':by_seed, 'series_count':len(seed_episode),
            'episodes':seed_episode.shape[1]}


def feature_orthogonal_contrast(p,weights,per_episode):
    """Hold the assessment zero-predictor denominator fixed in this R² contrast."""
    s,n=per_episode.shape
    dyad=(per_episode[:,:n//2]+per_episode[:,n//2:])*.5
    sw,dw=weights
    e290.need(per_episode.shape==(sw.shape[1],2*dw.shape[1]) and np.isfinite(per_episode).all(),'bad representation intervals')
    draws=np.einsum('ds,ds->d',sw,dw@dyad.T)
    return {'mean':float(per_episode.mean()), 'central_95':np.quantile(draws,[.025,.975]).tolist(),
            'by_seed':{str(seed):float(row.mean()) for seed,row in zip(p['paired_seeds'],per_episode,strict=True)},
            'episode_dyads':n//2,'crossed_paired_seeds':s}


def assessment(cfg,p,role,decoded,picked,original):
    weights=pair_weights(cfg,len(p['paired_seeds']),len(role.y))
    donor=role.y[donor_indices(len(role.y))]
    base_lambda=cfg['prefix']['teacher_ridge']
    output={}; signals={}; representation={}; recovery={}
    denom=float(role.teacher.double().square().sum(-1).mean())
    for group,values in decoded.items():
        output[group]={}; signals[group]={}; representation[group]={}
        for variant,feature_bank in values.items():
            chosen=picked[group][variant]
            name_lam={'prior_only':'inf','fixed_0.25':base_lambda,'selected_lambda':chosen}
            bank={k:np.stack([mse_values(p,features,role.y,lam) for features in feature_bank]) for k,lam in name_lam.items()}
            for label in ('fixed_0.25','selected_lambda'):
                bank[label+'_dyad_label_donor']=np.stack([mse_values(p,features,role.y,name_lam[label],prefix=donor) for features in feature_bank])
                if name_lam[label]=='inf':
                    e290.need(np.array_equal(bank[label+'_dyad_label_donor'],bank['prior_only']),'infinite ridge changed after donor labels')
            measurements=[summarize(features,role.teacher) for features in feature_bank]
            re=[(features.double()-role.teacher.double()).square().sum(-1).mean(-1).numpy() for features in feature_bank]
            representation[group][variant]=1-np.stack(re)/denom
            signals[group][variant]=bank
            row={'teacher_reconstruction':{str(seed):metric for seed,metric in zip(p['paired_seeds'],measurements,strict=True)}
                        if len(measurements)>1 else {'single_reference':measurements[0]},
                 'prefix_nmse':{name:role_metrics(p,series) for name,series in bank.items()},'calibration_picked_lambda':chosen}
            repeat=(lambda x:np.repeat(x,len(p['paired_seeds']),axis=0)) if len(measurements)==1 else lambda x:x
            deltas={
                'selected_minus_same_feature_prior_only':bank['selected_lambda']-bank['prior_only'],
                'fixed_ridge_minus_donor':bank['fixed_0.25']-bank['fixed_0.25_dyad_label_donor'],
                'selected_minus_donor':bank['selected_lambda']-bank['selected_lambda_dyad_label_donor']}
            row['paired_nmse_differences']={name:paired(p,weights,repeat(values)) for name,values in deltas.items()}
            if group.startswith(('K4/','T1/')):
                center=row['paired_nmse_differences']['selected_minus_same_feature_prior_only']['late']
                registered=cfg['recovery']
                seedkeys=list(map(str,p['paired_seeds']))
                good_r2=[key for key,v in zip(seedkeys,measurements,strict=True) if v['teacher_r2_against_zero']>=registered['minimum_r2']]
                good_prefix=[key for key in seedkeys if center['by_seed_nmse_difference'][key]<=-registered['minimum_late_gain']]
                same=set(good_r2)&set(good_prefix)
                passed=len(same)>=registered['minimum_same_paired_seeds'] and center['paired_crossed_dyad_and_seed_95_interval'][1]<0
                decision={'teacher_r2_seed_count':len(good_r2),'prefix_gain_seed_count':len(good_prefix),
                    'same_paired_seed_count':len(same),'same_paired_seeds':sorted(same),'strong_recovery_passed':passed}
                row['strong_recovery_decision']=decision
                if variant=='selected': recovery[group]=decision
            output[group][variant]=row
    width={}; arch={}
    for family in LEARNED:
        a,b=f'{family}/pre32',f'{family}/post4'
        width[family]={'teacher_r2_pre32_minus_post4':feature_orthogonal_contrast(p,weights,
                         representation[a]['selected']-representation[b]['selected']),
                     'selected_prefix_nmse_pre32_minus_post4':paired(p,weights,
                         signals[a]['selected']['selected_lambda']-signals[b]['selected']['selected_lambda'])}
    for input_family in WIDTHS:
        a,b=f'K4/{input_family}',f'T1/{input_family}'
        arch[input_family]={}
        for variant in VARIANTS:
            arch[input_family][variant]={
                'teacher_r2_k4_minus_t1':feature_orthogonal_contrast(p,weights,representation[a][variant]-representation[b][variant]),
                'selected_prefix_nmse_k4_minus_t1':paired(p,weights,signals[a][variant]['selected_lambda']-signals[b][variant]['selected_lambda'])}
    old={f'{fam}/{mode}':role_metrics(p,series) for fam,rows in original.items() for mode,series in rows.items()}
    return {'probe_prefix_and_control_metrics':output,'selected_mechanistic_prehead_minus_posthead':width,
            'descriptive_k4_minus_t1':arch,'fixed_preexisting_checkpoint_outcomes':old, 'selected_recovery_decisions':recovery,
            'assessment_teacher_zero_prediction_mse':denom,'assessment_teacher_covariance':covariance(role.teacher),
            'conditional_on_frozen_calibration_selection':True}
