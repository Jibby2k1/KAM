"""Generated FP32 loss, gradient, geometry, and exact matched training receipt."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from e424_io import digest,encode
from e424_model import Panel,positive_nll,torch_policy
from reweight_e474 import MODES,PROTOCOL,SEEDS,generated_training,packed_batch,proposed,reweighted_nll,weights


MARK='e474-generated-v1'


def token_pin(role,category,i):
    return sha256(encode([MARK,role,category,i])).digest()


def source(role,count,seed):
    rng=np.random.default_rng(seed)
    q=rng.normal(size=(2*count,384))
    q=(q/np.linalg.norm(q,axis=1,keepdims=True)).astype(np.float32)
    keys,groups,documents,supports,normed,references,offsets=[],[],[],[],[],[],[0]
    for i in range(count):
        width=8+i%6
        k=rng.normal(size=(width,384))
        k=(k/np.linalg.norm(k,axis=1,keepdims=True)).astype(np.float32)
        here=np.arange(len(keys),len(keys)+width,dtype=np.int32)
        norm=[token_pin(role,'sentence',i*20+j) for j in range(width)]
        part=(0,1,5),(2,3,4,5)
        if i%5==0:
            part=(0,1),(2,3,4)
        if i%5==1:
            part=(0,1,5),(2,3,5)
        if i%5==2:
            norm[2]=norm[0]
        if i%5==3:
            here[2]=here[0]
        # Two distinct qualifying documents may share a coalesced component.
        identity=i//10 if i%5==4 else 1_000+i
        groups.extend([token_pin(role,'component',identity).hex()]*2)
        documents.extend([token_pin(role,'document',i).hex()]*2)
        supports.extend(part)
        keys.extend(k)
        for _ in range(2):
            references.extend(here)
            normed.extend(norm)
            offsets.append(offsets[-1]+width)
    ref=np.asarray(references,np.int32)
    offs=np.asarray(offsets,np.int64)
    return SimpleNamespace(scope=SimpleNamespace(role=role,source=MARK,questions=len(q)),
             query_vectors=q,key_vectors=np.asarray(keys,np.float32),sizes=np.diff(offs),offsets=offs,
             qref=np.arange(len(q),dtype=np.int32),kref=ref,kinds=np.zeros(len(ref),np.uint8),
             supports=tuple(supports),groups=tuple(groups)),tuple(documents),np.asarray(normed,dtype='S32')


def rejected(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError('e474 rejected role or mask was accepted')


def exact_uniform_and_weight_paths(corpus,plan):
    panel=Panel(corpus,'cpu')
    chosen=plan.twins[0]
    args=np.array([chosen.first,chosen.second,0,1,2,3],np.int64)
    q,k,kind,valid,pos,common,shift=packed_batch(panel,args,plan,plan.deltas('balanced'))
    old=panel.training_batch(args,corpus.supports)
    assert all(torch.equal(new,previous) for new,previous in zip((q,k,kind,valid,pos),old,strict=True))
    rng=np.random.default_rng(474031)
    data=rng.normal(size=pos.shape).astype(np.float32)
    t=torch.tensor(data,requires_grad=True)
    z=torch.tensor(data,requires_grad=True)
    baseline=positive_nll(t,valid,pos)
    uniform=reweighted_nll(z,valid,pos,common,torch.zeros_like(shift))
    assert torch.equal(baseline.view(torch.int32),uniform.view(torch.int32))
    (d0,)=torch.autograd.grad(baseline,t)
    (dz,)=torch.autograd.grad(uniform,z)
    assert torch.equal(d0.view(torch.int32),dz.view(torch.int32))
    v=torch.tensor(data,requires_grad=True)
    b=torch.tensor(data,requires_grad=True)
    actual=reweighted_nll(v,valid,pos,common,shift)
    base=(pos.to(torch.float32)/pos.sum(-1)[:,None])
    ex=pos&~common
    per_weight=base+shift[:,None]*(common/common.sum(-1).clamp_min(1)[:,None]-ex/ex.sum(-1).clamp_min(1)[:,None])
    assert torch.equal(per_weight>0,pos)
    assert torch.allclose(per_weight.sum(-1),torch.ones(len(v)),atol=1e-7,rtol=0)
    lp=torch.log_softmax(b.masked_fill(~valid,-torch.inf),dim=-1).masked_fill(~pos,0)
    ref=-(lp*per_weight).sum(-1).mean()
    (a,)=torch.autograd.grad(actual,v)
    (c,)=torch.autograd.grad(ref,b)
    assert abs(float((actual-ref).detach()))<2e-7 and float((a-c).abs().max())<3e-8
    return {'uniform_value_bitwise_equal':True,'uniform_gradient_bitwise_equal':True,'positive_support_pattern_exact':True,
            'balanced_weighted_value_max_error':abs(float((actual-ref).detach())),
            'balanced_weighted_gradient_max_error':float((a-c).abs().max()),
            'original_panel_batch_geometry_exact':True}


def six_key():
    k=torch.tensor([2.,1.,0.,-1.,-2.,-33.],dtype=torch.float32)
    pos=torch.tensor([[1,1,0,0,0,1],[0,0,1,1,1,1]],dtype=torch.bool)
    live=torch.ones_like(pos)
    common=torch.zeros_like(pos)
    common[:,-1]=True
    delta=torch.tensor([-1./24,1./24],dtype=torch.float32)
    ground={'ordinary':F(1,2),'balanced':F(-85,96),'swap':F(-109,48)}
    out={}
    for arm in MODES:
        f=torch.tensor(0.,dtype=torch.float32,requires_grad=True)
        raw=torch.stack((f*k,-f*k))
        shift=delta*{'ordinary':0.,'balanced':1.,'swap':2.}[arm]
        loss=reweighted_nll(raw,live,pos,common,shift)
        slope=float(torch.autograd.grad(loss,f)[0])
        assert abs(slope-float(ground[arm]))<=5e-6
        w=-.01*slope
        assert (w>0)==(arm!='ordinary')
        out[arm]={'slope_fp32':slope,'slope_exact_fraction':str(ground[arm]),'one_scalar_step':w,
                  'all_exclusive_pairs_strict':w>0}
    assert ground['balanced']==(ground['ordinary']+ground['swap'])/2
    return out


def run():
    assert digest(Path(__file__).with_name('PROSPECTIVE_E474.md').read_bytes())==PROTOCOL
    torch_policy()
    fit,docs,norm=source('fit',57,474113)
    tune,tune_docs,tune_norm=source('tuning',26,474656)
    assert set(fit.groups).isdisjoint(tune.groups) and set(docs).isdisjoint(tune_docs)
    selected,metadata=proposed(fit,docs,norm)
    validation,vmeta=proposed(tune,tune_docs,tune_norm)
    assert len(selected)==6 and len(validation)==3 and all((x.first//2)%5==4 for x in selected)
    assert len({x.component for x in selected})==len(selected)
    original_mask=weights(fit,selected)
    assert np.array_equal(original_mask.deltas('swap'),original_mask.deltas('balanced')*np.float32(2))
    assert sum(original_mask.shared)==2*sum(len(t.common) for t in selected)
    rejected(lambda:weights(tune,validation))
    sealed=SimpleNamespace(**vars(tune))
    sealed.scope=SimpleNamespace(role='unused-train-assessment',questions=tune.scope.questions,source=MARK)
    rejected(lambda:proposed(sealed,tune_docs,tune_norm))
    numeric=exact_uniform_and_weight_paths(fit,original_mask)
    controls=six_key()
    rows=[]
    uneven=False
    for seed in SEEDS:
        arms={name:generated_training(fit,original_mask,name,seed) for name in MODES}
        first=arms['ordinary']['mass_exposure']
        assert first['optimizer_updates']==3 and first['ordinary_endpoint_exposures']==96
        assert len({x['initial_sha256'] for x in arms.values()})==1
        assert len({x['final_sha256'] for x in arms.values()})==3
        assert all(x['mass_exposure']==first for x in arms.values())
        assert len({x['trace'][0]['stock_at_same_current_weights'] for x in arms.values()})==1
        uneven|=F(first['changed_vs_native']['balanced'])!=0
        rows.append({'seed':seed,'arms':arms})
    assert uneven,'e474 source visits the same member counts only by accident'
    return {'generated_only':True,'passed':True,'frozen_protocol_sha256':PROTOCOL,
            'fit_shape':metadata,'tuning_shape':vmeta,'numerical':numeric,'six_key_control':controls,
            'all_five_matched_training_smoke_rows':rows,'finite_short_stock_rank16_arms':15,
            'truncated_epoch_mass_discrepancy_checked':True,'no_tuning_target_change':True,'no_native_outcomes_used':True,
            'runtime':{'torch':str(torch.__version__),'numpy':np.__version__,'threads':1,'device':'cpu'}}


if __name__=='__main__':
    print(encode(run()).decode().strip())
