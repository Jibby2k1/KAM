"""Independent generated JVP, gauge, article bootstrap and full-size hook controls."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel

from fisher_core import edits,predict
from probe_e257 import aggregate,key_limits,make_noise,summarize_batch
from run_e249 import build,write


def exact_direction():
    gen=torch.Generator().manual_seed(257531)
    e=lambda *shape:torch.randn(shape,generator=gen,dtype=torch.float64)
    q,k,v,w=e(2,4,6),e(2,4,6),e(2,4,5),e(5,7)
    n=torch.linalg.vector_norm(k,dim=-1,keepdim=True)
    d=e(2,4,6); d=d-k*(d*k).sum(-1,keepdim=True)/n.square()
    d=d/torch.linalg.vector_norm(d,dim=-1,keepdim=True)*n
    future=torch.ones(4,4,dtype=torch.bool).triu(1)

    def f(t):
        at=t.cos()*k+t.sin()*d
        route=(q@at.transpose(-2,-1)/6**.5).masked_fill(future,float('-inf')).softmax(-1)
        return route@v@w

    z0,j=torch.autograd.functional.jvp(f,torch.tensor(0.,dtype=torch.float64),torch.tensor(1.,dtype=torch.float64))
    p=z0.softmax(-1); dense=torch.diag_embed(p)-p[...,None]*p[...,None,:]
    exact=(j[...,None,:]@dense@j[...,None]).squeeze(-1).squeeze(-1)
    a=torch.tensor(1e-4,dtype=torch.float64)
    zp,zm=f(a),f(-a)
    truth=torch.arange(4).repeat(2,1)
    observed=predict(z0,zp,zm,truth,float(a))
    assert torch.max((observed['predictive_fisher']-exact).abs()).item()<1e-7
    assert torch.max((observed['curvature_2kl_over_theta2']-exact).abs()).item()<2e-7
    gauge=predict(z0+e(2,4,1)*3,zp+e(2,4,1)*50,zm+e(2,4,1)*-13,truth,float(a))
    assert max(torch.max((gauge[k]-v).abs()).item() for k,v in observed.items())<2e-10
    null=predict(z0,z0+4,z0-7,truth,.05)
    assert null['predictive_fisher'].max()<1e-26 and null['mean_pm_predictive_kl'].max()<1e-14

    return {'dense_Fisher_vs_autograd_JVP_max_abs_error':float((observed['predictive_fisher']-exact).abs().max()),
         'symmetric_KL_vs_autograd_JVP_max_abs_error':float((observed['curvature_2kl_over_theta2']-exact).abs().max()),
         'individual_logit_common_shifts_preserved_all_metrics':True}


def fixture_aggregate(lock):
    records={}
    for arm in lock['arms']:
        for seed in lock['seeds']:
            for age in lock['checkpoint_ages']:
                age_index=lock['checkpoint_ages'].index(age)
                panel={}
                extras=np.linspace(-1e-4,1e-4,lock['subsample'])
                for radius in ('main_angle','half_angle'):
                    for name in ('shape','random'):
                        tag=f'{radius}/{name}'
                        v=((.001+age_index*.003 + (seed-lock['seeds'][0])*1e-6) if name=='shape' and arm=='key-first' else .001)
                        panel[f'{tag}/signed_nll_benefit']=extras+v
                        panel[f'{tag}/predictive_fisher']=np.ones(lock['subsample'])*.1
                        panel[f'{tag}/curvature_2kl_over_theta2']=np.ones(lock['subsample'])*.101
                if age==lock['checkpoint_ages'][-1]:
                    panel['native_layer0_bypass_minus_stock_nll']=extras+.013
                records[seed,arm,age]=panel
    a=aggregate(records,lock)
    assert a['registered_material_directional_utility_gate'] is True
    assert abs(a['late_minus_initial_shape_vs_random_nll']['key-first']['main_angle']['fixed_seed_mean']-.006)<1e-14
    missing=deepcopy(lock); missing['primary']['late_minus_initial_minimum_nll_gain']=.007
    assert aggregate(records,missing)['registered_material_directional_utility_gate'] is False


def cpu_original(history,lock):
    from run_e249 import param_pin
    cfg=json.loads(Path(__file__).with_name('FIT_CONFIG_E243.json').read_bytes())
    sys.path.insert(0,str(history))
    from kam.phase6 import overnight_runner
    torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(543271)
    x=torch.randint(0,256,(2,128),generator=generator);y=torch.randint(0,256,(2,128),generator=generator)
    head=cfg['model_shape'][1]
    noise=make_noise(lock,0,(len(x),head,x.shape[-1],cfg['model_shape'][0]//head),x.device)
    pos=torch.tensor(lock['scored_queries'])
    rows={}
    for arm in ('identity','key-first'):
        model,opt,_=build(overnight_runner,cfg,arm,lock['seeds'][0],device='cpu')
        model.eval(); pin=param_pin(model)
        with sdpa_kernel(SDPBackend.MATH):
            vals,audit=summarize_batch(model,x,y,pos,noise,lock)
        assert 'conditioned' not in model.blocks[0].attn.__dict__ and param_pin(model)==pin
        assert float(vals['main_angle/shape/first_layer_symmetric_attention_tv'].mean())>0
        rows[arm]={'losses_and_reference_paths_finite':True,'stock_and_noop_exact':True,'parameters_unchanged':True}
    raw=torch.randn((2,8,128,48),generator=generator).bfloat16()
    shaped=raw.clone()
    panel,stats=edits(raw,shaped,noise,.025)
    key_limits(stats,lock['limits'])
    assert len(panel)==4
    return {'native_model_geometry_used_only_on_invented_bytes':rows,
            'BF16_key_parameterization_checked_independently_of_L4':True,
            'cuda_precision_and_runtime_still_unverified':True}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--history',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    lock=json.loads(Path(__file__).with_name('LOCK_E257.json').read_bytes())
    fixture_aggregate(lock)
    print(write(a.out,{'status':'synthetic-fixture-pass','generated_only':True,'article_bootstrap_sign_and_effect_gate':True,
          'source_samples_no_labels_or_checkpoints_opened':True,**exact_direction(),**cpu_original(a.history,lock)}))
