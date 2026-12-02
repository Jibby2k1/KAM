"""Independent generated source, optimizer, checkpoint and role custody fixture."""
from argparse import ArgumentParser
from collections import Counter
import copy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from evaluate_e301 import boot,competence,held,receipt_map
from model_e301 import bit_exact,parameter_pin,probe
from run_e301 import checkpoint,lock,make,numerics,optimize,read_canary,runtime,score,seal,step,summarize,tensor
from source_e301 import fit_pairs,modify,panel,parse,roster


def independent_source(p):
    n=0
    for seed in p['paired_seeds']:
        tape=fit_pairs(p,seed)
        base=Counter(map(tuple,roster(p['data']['train_increments'])))
        n_epoch=len(base)*2
        blocks,tail=divmod(len(tape),n_epoch)
        for k in range(blocks):
            assert Counter(map(tuple,tape[n_epoch*k:n_epoch*(k+1)]))=={pair:2 for pair in base}
            n+=1
        assert tail==88
        assert Counter(map(tuple,tape[blocks*n_epoch:]))==base+Counter({(0,1):1,(1,2):1,(2,3):1,(3,4):1})
    for width in (48,80):
        x,y=panel(p,'canary',width)
        for block,labels in zip(x,y,strict=True):
            for tokens,expected in zip(block,labels,strict=True):
                flat=list(map(int,tokens)); keys=[]; values={}
                for pos in range(len(flat)-4):
                    if flat[pos]==46:
                        keys.append(pos)
                        values[flat[pos+1]]=flat[pos+2]-44
                task,a,b,read=flat[-4:]
                assert (len(values),read)==(6,49) and a in values and b in values
                assert keys==p['data']['record_starts'][str(width)]
                assert expected==(int(values[a]==values[b]) if task==47 else values[a])
                n+=1
        target=modify(x,y,'target'); safe=modify(x,y,'sham'); query=modify(x,y,'query_only')
        assert np.array_equal(target[:,:,-4:],x[:,:,-4:]) and np.array_equal(safe[:,:,-4:],x[:,:,-4:])
        assert np.all(np.sum(target!=x,axis=2)==1) and np.all(np.sum(safe!=x,axis=2)==1)
        for clean,treatment,control in zip(x.reshape(-1,width),target.reshape(-1,width),safe.reshape(-1,width),strict=True):
            diffs=np.flatnonzero(clean!=treatment); c=np.flatnonzero(clean!=control)
            i,j=int(diffs[0]),int(c[0]); assert i!=j
            assert clean[i-1]==clean[-3] and clean[j-1] not in clean[-3:-1]
            assert treatment[i]==control[j]==50
        assert np.all(query[:,:,:-4]==50) and np.array_equal(query[:,:,-4:],x[:,:,-4:])
        bad=x.copy(); bad[0,0,-10]=50
        try:
            parse(bad,y)
        except ValueError:
            pass
        else:
            raise AssertionError('independent parser accepted corrupted filler')
    return n


def model_optimizer(p):
    w=48; xs,ys=panel(p,'canary',w)
    x,y=tensor(xs[:8].reshape(64,w),'cpu'),tensor(ys[:8].flatten(),'cpu')
    x_shift=x.clone(); x_shift[:,-5:]=(x_shift[:,-5:]+5)%51
    n=0; max_diff=0.
    with TemporaryDirectory() as tmp:
        for arm in p['arms']:
            m=make(p,p['paired_seeds'][0],arm,'cpu')
            before=parameter_pin(m)
            with torch.no_grad(),numerics('cpu'):
                scores=m(x,all_tokens=True)
                changed=m(x_shift,all_tokens=True)
                assert bit_exact(scores[:,:-5],changed[:,:-5])
                assert not bit_exact(scores[:,-1],changed[:,-1])
                if arm.startswith('bank-'):
                    assert bit_exact(scores,m(x,clamp=True,all_tokens=True))
                for item in probe(m,x[:1]):
                    assert item['causal_score_abs_max']<p['model']['sdpa_scale']+1e-6
                    assert max(item['query_max_unit_norm_error'],item['key_max_unit_norm_error'])<3e-7
                ratio=summarize(score(m,modify(xs[:8],ys[:8],'query_only'),ys[:8],'cpu'))
                assert ratio['equality_strict']==0 and ratio['equality_accuracy']==ratio['first_accuracy']==.5
            # AdamW's first update after zero state: decoupled decay plus bias-corrected g/(|g|+eps).
            optimizer=optimize(p,m,'cpu'); m.train()
            trained=m.lm_head.weight
            old=trained.detach().clone()
            step(p,m,optimizer,x,y)
            g=trained.grad.detach().clone()
            c=p['optimizer']
            manual=old*(1-c['lr']*c['weight_decay'])-c['lr']*g/(g.abs()+c['eps'])
            assert torch.allclose(manual,trained,rtol=0.,atol=1e-7)
            max_diff=max(max_diff,float((manual-trained.detach()).abs().max()))
            assert parameter_pin(m)!=before
            saved=checkpoint(Path(tmp)/f'{arm}.pt',m)
            rebuilt=make(p,p['paired_seeds'][0],arm,'cpu')
            rebuilt.load_state_dict(torch.load(Path(tmp)/saved['checkpoint_file'],weights_only=True))
            assert parameter_pin(rebuilt)==saved['tensors_sha256']
            with torch.no_grad(),numerics('cpu'):
                assert bit_exact(rebuilt(x),m(x))
            n+=1
    return n,max_diff


def thresholds(p,pin):
    mocked={}
    for i,seed in enumerate(p['paired_seeds']):
        for arm in p['arms']:
            value={'first_accuracy':.80,'equality_strict':.36 if i<4 else .0}
            mocked[(seed,arm)]={'sha256':sha256(f'{seed}:{arm}'.encode()).hexdigest(),
             'receipt':{'trajectory':[{'development':{'48':{'full':value}}}]}}
    a=competence(p,mocked); assert a['same_paired_seeds_passing']==4 and a['held_release']
    broken=copy.deepcopy(mocked)
    broken[(p['paired_seeds'][1],'bank-affine')]['receipt']['trajectory'][0]['development']['48']['full']['first_accuracy']=.74
    b=competence(p,broken); assert b['same_paired_seeds_passing']==3 and not b['held_release']
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        auth=root/'dev.json'; result=root/'held.json'
        signature=seal(auth,{'plan_sha256':pin,'canary_sha256':'canary','terminal_receipts_sha256':receipt_map(broken),
             'decision':b,'held_scores_or_wire_opened':False})
        args=SimpleNamespace(dev_release=auth,dev_pin=signature,plan_pin=pin,canary_pin='canary',output=result)
        with patch('evaluate_e301.held_source', side_effect=AssertionError('held source touched without release')):
            try:
                held(p,args,broken,{})
            except ValueError as e:
                assert 'not authorized' in str(e) and not result.exists()
            else:
                raise AssertionError('a negative gate opened the held phase')
    boot_test=copy.deepcopy(p); boot_test['primary']['bootstrap_draws']=64
    c=boot(boot_test,np.full((5,16),.25))
    assert c['difference']==.25 and c['interval_95']==[.25,.25] and c['favorable_seed_count']==5
    # An independent direct two-axis resample using the same generated seed and quartets.
    rng=np.random.default_rng(p['primary']['bootstrap_seed']); values=np.arange(80).reshape(5,16)/80
    seeds=rng.integers(5,size=(64,5)); groups=rng.integers(16,size=(64,16))
    direct=[sum(values[i,j] for i in a for j in b)/80 for a,b in zip(seeds,groups,strict=True)]
    assert np.allclose(boot(boot_test,values)['interval_95'],np.quantile(direct,[.025,.975]),atol=1e-15,rtol=0)
    return True


def main():
    parser=ArgumentParser(description=__doc__); parser.add_argument('--plan-pin',required=True)
    args=parser.parse_args()
    p=lock(args.plan_pin); runtime(p,'cpu')
    n=independent_source(p); m,error=model_optimizer(p)
    out={'generated_source_and_epoch_checks':n,'cpu_actual_arm_optimizer_and_reload_checks':m,
         'maximum_independent_adamw_abs_error':error,'custody_and_bootstrap_checks_passed':thresholds(p,args.plan_pin),
         'held_native_or_generated_roles_opened':False}
    print(json.dumps(out,sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
