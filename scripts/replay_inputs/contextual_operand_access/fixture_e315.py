"""Independent geometry, read arithmetic, causality, and release-gate fixtures."""
from copy import deepcopy
from itertools import product
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

import run_e315 as trial
import attention_e315 as access
import model_e301 as inherited


def pure_read(q,k,v,scale,selected,kind,bias):
    scalar=[scale*sum(x*y for x,y in zip(q,row,strict=True)) for row in k]
    if kind=='hard':
        weights=[float(i in selected)/len(selected) for i in range(len(k))]
    else:
        score=[x+(bias if i in selected else 0) for i,x in enumerate(scalar)]
        exponent=[math.exp(x-max(score)) for x in score]
        weights=[x/sum(exponent) for x in exponent]
    out=[sum(w*value[j] for w,value in zip(weights,v,strict=True)) for j in range(len(v[0]))]
    return out,weights


def analytic_read_fixture():
    values=[
        [[[.25,-.5],[.5,1],[-.75,.25],[.5,-.5]]],
        [[[0.,.5],[1.,-.5],[.25,-1.],[.75,-.25]]]
    ]
    q=torch.tensor(values)
    k=torch.flip(q*1.5,[2])
    v=torch.flip(q*2.+.5,[3])
    target=torch.tensor([[0,2],[2,2]],dtype=torch.long)
    sham=torch.tensor([[1,3],[1,1]],dtype=torch.long)
    active=torch.tensor([[True,True],[True,False]])
    test_count=0
    for kind,bias in [('shadow',0.),('biased',0.),('biased',2.),('biased',6.),('hard',0.)]:
        for side,positions in [('target',target),('sham',sham)]:
            out,score,base,ranks,p=access.fp32_read(q,k,v,.91,target,sham,active,kind,side,bias)
            telemetry=access.telemetry(target,sham,active,score,base,ranks,p,same=kind=='shadow' or kind=='biased' and bias==0.)
            for row in range(len(values)):
                select=positions[row,active[row]].tolist()
                wanted,w=pure_read(q[row,0,-1].tolist(),k[row,0].tolist(),v[row,0].tolist(),.91,select,kind,bias)
                np.testing.assert_allclose(out[row,0],wanted,rtol=1e-6,atol=1e-7)
                np.testing.assert_allclose(p[row,0],w,rtol=1e-6,atol=1e-7)
                want_mass=sum(w[i] for i in select)
                observed=telemetry[row,0,4 if side=='target' else 5].item()
                assert abs(want_mass-observed)<1e-6
                test_count+=1
    return test_count


def support_truth_fixture():
    q=torch.zeros(4,1,7,1); k=q.clone(); v=q.clone()
    v[:,0,1,0]=torch.tensor([0.,0.,1.,1.])
    v[:,0,4,0]=torch.tensor([0.,1.,0.,1.])
    target=torch.tensor([[1,4]]*4)
    sham=torch.tensor([[2,5]]*4)
    active=torch.ones(4,2,dtype=torch.bool)
    target_read,*_=access.fp32_read(q,k,v,4.,target,sham,active,'hard','target')
    sham_read,*_=access.fp32_read(q,k,v,4.,target,sham,active,'hard','sham')
    correct=torch.tensor([True,False,False,True])
    typed=lambda x:x.view(4).ne(.5)
    assert torch.equal(typed(target_read),correct)
    assert not torch.equal(typed(sham_read),correct)
    target_zero,*_=access.fp32_read(q,k,v,4.,target,sham,active,'biased','target',0.)
    sham_zero,*_=access.fp32_read(q,k,v,4.,target,sham,active,'biased','sham',0.)
    assert inherited.bit_exact(target_zero,sham_zero)


def geometry_fixture(p):
    compared=0
    for width in p['data']['widths']:
        x,y=trial.generated.panel(p,'canary',width)
        slots=access.derive_layout(x)
        np.testing.assert_array_equal(slots.oracle,y)
        assert slots.shape['equality']['compared_slots']==len(x)*2
        assert slots.shape['first_alias']['compared_slots']==len(x)
        for group in range(len(x)):
            for view in (0,4):
                text=x[group,view]
                positions=tuple(i for i,token in enumerate(text[:-4]) if token in (44,45))
                endpoint=tuple(positions[i] for i,position in enumerate(positions) if text[position-1] in text[-3:-1])
                assert len(positions)==6 and len(endpoint)==2
                current=slots.target[group,view,slots.active[group,view]]
                possible=sorted(set(positions)-set(endpoint))
                expected=min((sum(abs(int(s)-t) for s,t in zip(current,other,strict=True)),other)
                             for other in product(possible,repeat=len(current)) if len(set(other))==len(current))[1]
                got=tuple(slots.sham[group,view,slots.active[group,view]])
                assert got==expected and set(got).isdisjoint(endpoint)
                for dimension in ('target','sham','active'):
                    a=getattr(slots,dimension)[group,view:view+4]
                    assert np.all(a==a[0])
                compared+=1
    return compared


def gate_fixture(cfg):
    good={'prediction_mismatch_fraction':.01,'tasks':{
        'equality':{'mean_absolute_nll_drift':.019},'first_alias':{'mean_absolute_nll_drift':.019}}}
    assert trial.allowed_shadow(cfg,good)
    bad=deepcopy(good); bad['prediction_mismatch_fraction']=.0100001
    assert not trial.allowed_shadow(cfg,bad)
    bad=deepcopy(good); bad['tasks']['equality']['mean_absolute_nll_drift']=.02
    assert not trial.allowed_shadow(cfg,bad)
    c=deepcopy(cfg); c['primary']['bootstrap_draws']=64
    axis=np.arange(35,dtype=np.float64).reshape(5,7)/35.
    engine=np.random.Generator(np.random.PCG64(c['primary']['bootstrap_seed']))
    seed=engine.integers(5,size=(64,5))
    context=engine.integers(7,size=(64,7))
    independent=[math.fsum(axis[int(s),int(j)] for s in seed[k] for j in context[k])/35. for k in range(64)]
    np.testing.assert_allclose(trial.bootstrap(c,axis),np.quantile(independent,[.025,.975]),atol=5.e-16,rtol=0.)


def production_fixture(cfg,p):
    nets={}
    for arm in p['arms']:
        key=p['paired_seeds'][0],arm
        nets[key]=trial.old.make(p,*key,'cpu').eval().requires_grad_(False)
    hashes={k:inherited.parameter_pin(model) for k,model in nets.items()}
    generated=trial.hook_canary(cfg,p,nets,'cpu')
    assert len(generated['native_all_token_logit_checks'])==2
    p2=dict(p); p2['arms']=['wide-affine']; p2['paired_seeds']=[p['paired_seeds'][0]]
    model=nets[p2['paired_seeds'][0],p2['arms'][0]]
    for width in p['data']['widths']:
        x,y=trial.generated.panel(p,'canary',width)
        a=trial.tensor_deck(x[:8],y[:8],access.derive_layout(x[:8]),'cpu')
        capture=access.Intervention((),'capture',verify_layout=True)
        native=trial.execute(model,a,'cpu')
        original=trial.old.score(model,x[:8],y[:8],'cpu')
        assert trial.old.summarize(native)==trial.old.summarize(original)
        reference=trial.execute(model,a,'cpu',capture)
        assert inherited.bit_exact(native['bf16_or_fp32_logits'],reference['bf16_or_fp32_logits'])
        report=trial.attention_report(capture,8)
        assert set(report)=={'0','1'} and len(report['0']['equality']['native_target_mass'])==4
        native_all=trial.execute(model,a,'cpu',only_logits=True,canary_all_tokens=True)
        hard=access.Intervention((0,1),'hard','target',verify_layout=True)
        edited=trial.execute(model,a,'cpu',hard,only_logits=True,canary_all_tokens=True)
        assert inherited.bit_exact(native_all[:,:-1],edited[:,:-1])
        assert not inherited.bit_exact(native_all[:,-1],edited[:,-1])
        supported=trial.attention_report(hard,8)
        for mode in supported.values():
            for task in mode.values():
                assert task['actual_target_mass']==[1.]*4 and task['actual_sham_mass']==[0.]*4
        try:
            with access.scoped(model,hard):
                raise LookupError
        except LookupError:
            pass
        assert all('forward' not in layer.attn.__dict__ for layer in model.blocks)
        assert inherited.F is torch.nn.functional
    assert {k:inherited.parameter_pin(model) for k,model in nets.items()}==hashes
    return len(generated['native_all_token_logit_checks'])*len(nets)*len(cfg['placements'])


def phase_custody_fixture(cfg,p):
    small=deepcopy(p)
    small['arms']=['wide-affine']; small['paired_seeds']=[p['paired_seeds'][0]]
    key=(small['paired_seeds'][0],small['arms'][0]); cell=f'{key[0]}:{key[1]}'
    nets={key:trial.old.make(p,*key,'cpu').eval().requires_grad_(False)}
    decks={}; source_metrics={}
    for width in small['data']['widths']:
        x,y=trial.generated.panel(p,'canary',width)
        x,y=x[:8],y[:8]
        decks[width]=trial.tensor_deck(x,y,access.derive_layout(x),'cpu')
        source_metrics[str(width)]={'full':trial.old.summarize(trial.old.score(nets[key],x,y,'cpu'))}
    rows={key:{'receipt':{'trajectory':[{'development':source_metrics}]}}}
    dev={'development_trajectory':{cell:[{'modes':source_metrics}]},'terminal_receipts_sha256':{cell:'0'*64}}
    clock=monotonic()
    with TemporaryDirectory() as local:
        out=Path(local)
        native,flash_pin=trial.flash_phase(cfg,small,rows,dev,nets,decks,out,clock,'cpu')
        failed,shadow_pin=trial.shadow_phase(cfg,small,nets,decks,native,out,clock,'cpu')
        assert trial.old.digest(out/'flash-replay.json')==flash_pin
        assert trial.old.digest(out/'neutral-shadow.json')==shadow_pin
        assert trial.old.read(out/'neutral-shadow.json')['target_sham_outcomes_executed'] is False
        assert failed==0
        treated=trial.treatment_phase(cfg,small,nets,decks,clock,'cpu')
        output=trial.old.seal(out/'treatment.json',treated)
        assert len(output)==64 and treated['registered_primary']['paired_context_groups']==8
        assert len(treated['conditions'][cell])==2 and len(treated['conditions'][cell]['48'])==3
        assert set(out.glob('*.json'))=={out/'flash-replay.json',out/'neutral-shadow.json',out/'treatment.json'}
        stop=out/'stopped'
        stop.mkdir()
        tight=deepcopy(cfg); tight['shadow']['per_task_mean_abs_nll_drift_must_be_below']=0.0
        fail,negative=trial.shadow_phase(tight,small,nets,decks,native,stop,clock,'cpu')
        sealed=trial.old.read(stop/'neutral-shadow.json')
        assert negative==trial.old.digest(stop/'neutral-shadow.json') and fail==2
        assert sealed['status']=='numerical-shadow-stop' and sealed['target_sham_outcomes_executed'] is False
        assert list(stop.glob('*.json'))==[stop/'neutral-shadow.json']


def main():
    cfg,p,_,_=trial.manifest()
    trial.old.runtime(p,'cpu')
    analytic_rows=analytic_read_fixture()
    support_truth_fixture()
    slots=geometry_fixture(p)
    gate_fixture(cfg)
    production_cells=production_fixture(cfg,p)
    phase_custody_fixture(cfg,p)
    print(f'E315 generated fixture passed: {analytic_rows} analytic finite read checks; {slots} sham/extraction checks; '
          f'{production_cells} exact shaped runtime placement checks; independent crossed draws, threshold edge checks, and staged success and failure receipts.')


if __name__=='__main__':
    main()
