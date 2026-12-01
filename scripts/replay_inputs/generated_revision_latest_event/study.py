#!/usr/bin/env python3
"""Fresh generated latest-event routing, with a fixed serialized writer and byte copy."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from math import expm1, log
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PROTOCOL='kam-generated-latest-event-routing-v1'
ARMS=('unconstrained','positive_recency','key_score_then_latest')
EXACT='exact_byte_key'
FIT_SEEDS=(199051,199057,199069)
COUNTS={'train':64,'development':24,'test_id':48,'test_ood':48}
START={'train':1991010,'development':1992010,'test_id':1993010,'test_ood':1994010}
VIEWS=('single','repeat','tombstone','restore','absent')
LATEST=('repeat','tombstone','restore')
AGES=(0,64,128,256)
N=36
NULL=N
STATE=320
WORD_MASK=(1<<15)-1
TOMBSTONE=1<<15
PROFILE_ORDER=(
    ('unconstrained','positive_recency',EXACT,'key_score_then_latest'),
    ('positive_recency','key_score_then_latest','unconstrained',EXACT),
    ('key_score_then_latest',EXACT,'positive_recency','unconstrained'),
    (EXACT,'unconstrained','key_score_then_latest','positive_recency'),
)


def canonical(data):
    return (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def check_bytes(data):
    return sha256(data).hexdigest()


def digest(path):
    return check_bytes(path.read_bytes())


def save(path,data):
    pending=path.with_suffix('.pending'); pending.write_bytes(canonical(data)); pending.replace(path)


def query_key(seed):
    return Random(seed).getrandbits(40)


def manifest():
    all_keys=set(); rows={}
    for split,size in COUNTS.items():
        keys=[]
        for seed in range(START[split],START[split]+size):
            key=query_key(seed)
            assert key not in all_keys and key >=256, 'recorded fresh keys are stored as 5 bytes and outside prior one-byte scheme'
            all_keys.add(key);keys.append({'seed':seed,'key':key.to_bytes(5,'little').hex()})
        rows[split]={'episodes':keys,'episode_count':size,'intentionally_difficult':split=='test_ood',
                     'seed_key_sha256':check_bytes(canonical(keys))}
    orders=[list(v) for v in PROFILE_ORDER]
    assert len({(a,b) for v in orders for a,b in zip(v,v[1:])})==12
    return {'protocol':PROTOCOL,'study_source_sha256':digest(Path(__file__)),'data_splits':rows,
      'static_record_budget':{'serialized_state_bytes':STATE,'cursor_bytes':1,'event_bytes':7,'events':36,
          'write_bytes_limit':8,'key_bits':40,'payload_bits':15,'flag_bits':1,'flag':'high bit of packed two-byte word marks a tombstone'},
      'views':list(VIEWS),'primary_views':list(LATEST),'arms':list(ARMS),'oracle':EXACT,
      'routing_model':'Shared affine score on 40 key mismatch bits, one scaled position, and one occupancy bit, with a learned null logit. Forty-four allocated parameters per arm. The position coefficient has no effect in the score-then-latest arm.',
      'conditions':{'unconstrained':'Original unrestricted scalar position and first-maximum selection.',
          'positive_recency':'Softplus of the position parameter; first-maximum selection.',
          'key_score_then_latest':'Ignore position in learned scores; choose the newest observed record among exactly equal maximum scores. Exact ties with the null score follow the original preference for observed records.'},
      'component_control':'Identical append writer and direct packed-word copy after each selector. Route treats tombstone as an observed key event, while copy returns absent after a selected tombstone or null.',
      'development_and_id':'Random distinct far keys and five late Hamming-distance 2 to 4 distractors. Relevant records sorted prior to the decoy tail. Tombstone and restoration alternatives included.',
      'ood':'Twelve late distinct Hamming-distance 1 distractors, some with tombstones; up to six earlier revisions to the same target key; no score tuning for this distribution.',
      'fit':{'seeds':list(FIT_SEEDS),'steps':256,'batch_episodes':8,'batch_rows':40,'optimizer':'AdamW learning rate 0.03, other settings default; same 256 updates for all arms.',
          'reference_initial_recency':0.125,'reference_initial_recency_policy':'Unconstrained and positive-recency models begin with identical effective coefficient and same remaining weights. The third model masks the coefficient.',
          'shared_order_seed':'2,300,000 + seed, shuffle 64 base episodes once per epoch on the same Torch CPU generator',
          'training_loss':'Cross entropy on the latest exact event slot, or null if the key never occurred.'},
      'development_ages':list(AGES),'checkpoint_or_hyperparameter_selection':False,
      'registered_gate':{'estimand':'Exact latest-slot accuracy on repeat, tombstone, and restore views in OOD. Same-key score-then-latest minus unconstrained scalar.',
          'min_gain':.05,'min_favorable_seeds':2,'paired_lower_gt_zero':True,
          'absence_guardrail':'OOD false visible-presence rate on never-observed queries may exceed unconstrained by at most 0.02 pooled.',
          'bootstrap':'20,000 independent paired seed and base-episode draws; NumPy PCG64 seed 199087. Views within an episode kept together. Canonical vector-histogram ordering.'},
      'secondary':['Positive-recency comparison and all per-view exact slots, latest observed target abstention after tombstone, never-observed null and false presence, restored current payload, all-five-view joint recovery, and OOD versus ID deltas.'],
      'timing':{'scope':'on step-256 checkpoints, CPU one thread, inference mode, includes serialized byte feature extraction, routing, and fixed copy. Uses first eight dev episodes (40 rows). Reuse identical input, no final panel timing.',
          'orders':orders,'order_cycle_repeats':3,'warmup_calls_per_arm':16,'timed_calls_per_block':64,'units':'wall microseconds per 40-row batch; report 12 balanced blocks and medians, descriptive.'},
      'test_seal':'Authenticate all 9 fitted checkpoints and exact hashes before constructing either generated final distribution. Keep development calibration at all registered ages.',
      'runtime':{'system':platform.system(),'machine':platform.machine(),'python':platform.python_version(),
          'torch':str(torch.__version__),'numpy':np.__version__,'torch_intraop_threads':1,'torch_interop_threads':1}}


def record(key,number,deleted=False):
    return key.to_bytes(5,'little')+(number|(TOMBSTONE if deleted else 0)).to_bytes(2,'little')


def episode(seed,ood):
    rng=Random(seed); target=rng.getrandbits(40)
    queue=[];used={target};late=12 if ood else 5
    nonces=rng.sample(range(WORD_MASK+1),N+8)
    for t in range(N):
        while True:
            if t>=N-late:
                width=1 if ood else rng.randint(2,4)
                flips=rng.sample(range(40),width)
                key=target ^ sum(1<<b for b in flips)
            else:
                key=rng.getrandbits(40)
            if key not in used:break
        used.add(key);queue.append(record(key,nonces[t],deleted=(t%6==2)))
    eligible=list(range(1,24 if ood else 28)); clocks=sorted(rng.sample(eligible,6 if ood else 3))
    variants={
        'single':[(clocks[0],False)],
        'repeat':[(t,False) for t in clocks],
        'tombstone':[(t,i==len(clocks)-1) for i,t in enumerate(clocks)],
        'restore':[(t,i==len(clocks)-2) for i,t in enumerate(clocks)],
        'absent':[],
    }
    result=[];query=target.to_bytes(5,'little')
    for name,changes in variants.items():
        records=queue[:]
        for step,(where,is_deleted) in enumerate(changes):
            records[where]=record(target,nonces[N+step],is_deleted)
        expected_slot=changes[-1][0] if changes else NULL
        mem=bytearray(STATE); dict_slot={}; max_dirty=0
        for item in records:
            slot=mem[0]; begin=1+7*slot
            assert mem[begin:begin+7]==bytes(7)
            mem[begin:begin+7]=item; mem[0]+=1
            max_dirty=max(max_dirty,1+sum(b!=0 for b in item)); dict_slot[item[:5]]=slot
        assert dict_slot.get(query,NULL)==expected_slot
        rawword=0 if not changes else int.from_bytes(records[expected_slot][5:],'little')
        present=bool(changes) and not bool(rawword&TOMBSTONE)
        answer=(present,rawword&WORD_MASK if present else 0)
        assert len(mem)==STATE and max_dirty<=8
        assert all(bytes(mem[1+7*j:1+7*(j+1)])==r for j,r in enumerate(records))
        assert all(1<=((int.from_bytes(r[:5],'little')^target).bit_count())<=(1 if ood else 4) for r in records[-late:])
        assert present==(name in ('single','repeat','restore'))
        result.append((bytes(mem),query,expected_slot,answer,max_dirty))
    return result


def key_records(state):
    return state[:,1:1+7*N].reshape(-1,N,7)


def features(state,query):
    rows=key_records(state)[:,:,:5]
    delta=(rows ^ query[:,None,:]).to(torch.int32)
    mismatch=((delta.unsqueeze(-1)>>torch.arange(8))&1).flatten(-2).float()
    pos=torch.linspace(1/N,1,N)[None,:,None].expand(len(state),-1,-1)
    valid=torch.arange(N)[None,:]<state[:,0,None]
    return torch.cat((mismatch,pos,valid[:,:,None].float()),dim=-1),valid


def key_oracle(state,query):
    keys=key_records(state)[:,:,:5]
    slot=torch.arange(N)[None,:]; valid=slot<state[:,0,None]
    accepted=(keys==query[:,None,:]).all(-1)&valid
    prior=torch.where(accepted,slot,-1).max(dim=1).values
    return torch.where(prior>=0,prior,NULL)


def direct_copy(state,selected):
    stored=key_records(state)[torch.arange(len(state)),selected.clamp_max(N-1),5:].to(torch.int32)
    raw=stored[:,0]|(stored[:,1]<<8)
    present=(selected<NULL)&((raw&TOMBSTONE)==0)
    return present,torch.where(present,raw&WORD_MASK,0)


def panel(lock,name,access,*,authorized=False):
    assert name in ('train','development') or name in ('test_id','test_ood') and authorized
    assert name not in access
    phase=lock['data_splits'][name]; identifiers=phase['episodes']; n=len(identifiers)
    assert check_bytes(canonical(identifiers))==phase['seed_key_sha256']
    data=[]
    for id_ in identifiers:
        rows=episode(id_['seed'],phase['intentionally_difficult'])
        assert all(r[1].hex()==id_['key'] for r in rows)
        data.extend(rows)
    state=torch.tensor([list(x[0]) for x in data],dtype=torch.uint8)
    query=torch.tensor([list(x[1]) for x in data],dtype=torch.uint8)
    slot=torch.tensor([x[2] for x in data]); presence=torch.tensor([x[3][0] for x in data]); word=torch.tensor([x[3][1] for x in data])
    assert tuple(state.shape)==(n*5,STATE) and bool((state[:,0]==N).all())
    observed_slot=key_oracle(state,query); observed_present,observed_word=direct_copy(state,observed_slot)
    assert all(torch.equal(h,t) for h,t in ((observed_slot,slot),(observed_present,presence),(observed_word,word)))
    recipe=check_bytes(b''.join(item.numpy().tobytes() for item in (state,query,slot,presence,word)))
    access[name]=n
    return (state,query,slot,presence,word),recipe,max(x[4] for x in data)


class Scorer(nn.Module):
    def __init__(self,mode):
        super().__init__(); self.mode=mode
        self.project=nn.Linear(42,1);self.null=nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            self.project.weight[0,40]=log(expm1(.125)) if mode=='positive_recency' else .125

    def position(self):
        x=self.project.weight[:,40:41]
        if self.mode=='positive_recency':return F.softplus(x)
        if self.mode=='key_score_then_latest':return x*0
        return x

    def forward(self,material,valid):
        weights=self.project.weight
        used=torch.cat((weights[:,:40],self.position(),weights[:,41:]),dim=1)
        rows=F.linear(material,used,self.project.bias).squeeze(-1).masked_fill(~valid,-torch.inf)
        return torch.cat((rows,self.null.expand(len(rows),1)),dim=-1)

    def choose(self,logits):
        if self.mode=='key_score_then_latest':
            position=torch.cat((logits[:,:N].flip(1),logits[:,N:]),dim=1).argmax(dim=1)
            return torch.where(position<N,N-1-position,NULL)
        return logits.argmax(dim=1)


def initialize(seed):
    nets={}
    for arm in ARMS:
        torch.manual_seed(seed);net=Scorer(arm)
        assert sum(x.numel() for x in net.parameters())==44
        nets[arm]=net
    ref=nets['unconstrained'].project.weight.detach()
    assert all(torch.equal(v.project.weight.detach()[:,:40],ref[:,:40]) for v in nets.values())
    assert all(abs(float(nets[m].position().detach())-.125)<2e-7 for m in ARMS[:2])
    return nets


def schedule(seed):
    rng=torch.Generator().manual_seed(2_300_000+seed)
    episodes=torch.cat([torch.randperm(COUNTS['train'],generator=rng).reshape(8,8) for _ in range(32)],dim=0)
    order=(episodes[:,:,None]*5+torch.arange(5)[None,None,:]).reshape(256,40)
    return order,check_bytes(order.numpy().astype('<i8').tobytes())


def infer(net,state,query):
    if net is None:
        idx=key_oracle(state,query)
    else:
        data,valid=features(state,query);idx=net.choose(net(data,valid))
    exists,value=direct_copy(state,idx)
    return idx,exists,value


@torch.inference_mode()
def evaluate(nets,data):
    state,query,slot,present,word=data
    rows={}; latest={}; false_rows={}
    for arm,net in {**nets,EXACT:None}.items():
        pick,has,content=infer(net,state,query)
        slot_ok=(pick==slot).reshape(-1,5); has_ok=(has==present).reshape(-1,5)
        answer=(has==present)&(~present | (content==word))
        answers=answer.reshape(-1,5); latest[arm]=slot_ok[:,1:4].numpy().astype(np.int8).sum(axis=1)
        false_rows[arm]=has.reshape(-1,5)[:,4].numpy().astype(np.int8)
        view={name:{'slot_exact':int(slot_ok[:,i].sum()),'presence_exact':int(has_ok[:,i].sum()),'answer_exact':int(answers[:,i].sum())}
              for i,name in enumerate(VIEWS)}
        rows[arm]={'episodes':len(slot_ok),'exact_slot_by_view':view,'exact_slots_total':int(slot_ok.sum()),
                   'exact_answers_total':int(answer.sum()),'all_view_joint_answer_cases':int(answers.all(dim=1).sum()),
                   'all_view_joint_exact_slot_cases':int(slot_ok.all(dim=1).sum()),
                   'latest_slot_primary_count':int(latest[arm].sum()),'never_observed_false_presence':int(false_rows[arm].sum()),
                   'never_observed_exact_null':view['absent']['slot_exact'],'selected_target_tombstone_correct':view['tombstone']['slot_exact'],
                   'target_tombstone_emits_absence':view['tombstone']['presence_exact'],
                   'restored_payload_correct':view['restore']['answer_exact'],
                   'sign_of_learned_or_active_position_coefficient':None if net is None else int(torch.sign(net.position()).item())}
        if net is not None:
            data_f,mask=features(state,query)
            rows[arm]['slot_cross_entropy']=float(F.cross_entropy(net(data_f,mask),slot))
        else:
            assert bool(slot_ok.all()) and bool(answer.all())
            rows[arm]['slot_cross_entropy']=None
    return rows,latest,false_rows


def fit(work,lock):
    assert not (work/'fit-seal.json').exists() and not list(work.glob('*.pt'))
    visit={}; train,train_sha,_=panel(lock,'train',visit); dev,dev_sha,_=panel(lock,'development',visit)
    train_features,train_valid=features(train[0],train[1]);train_slot=train[2]
    rows={};curve={}
    for seed in FIT_SEEDS:
        nets=initialize(seed); draws,draw_sha=schedule(seed); optim={m:torch.optim.AdamW(n.parameters(),lr=.03) for m,n in nets.items()}
        curve[str(seed)]={}
        for step in range(257):
            if step in AGES:curve[str(seed)][str(step)]=evaluate(nets,dev)[0]
            if step==256:break
            batch=draws[step];data,valid,truth=tuple(x[batch] for x in (train_features,train_valid,train_slot))
            for arm,net in nets.items():
                opt=optim[arm];opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(net(data,valid),truth);assert torch.isfinite(loss)
                loss.backward(); assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
                opt.step()
        for mode,net in nets.items():
            name=f'{seed}-{mode}'; dest=work/f'{name}.pt'; temp=dest.with_suffix('.pending')
            torch.save({'state':net.state_dict(),'mode':mode,'seed':seed,'step':256},temp);temp.replace(dest)
            rows[name]={'checkpoint_sha256':digest(dest),'fit_seed':seed,'fit_steps':256,'label_exposure':10240,
                'train_data_sha256':train_sha,'dev_data_sha256':dev_sha,'ordered_batch_sha256':draw_sha,'mode':mode}
        print('sealed',seed,flush=True)
    assert len(rows)==9 and visit=={'train':64,'development':24}
    save(work/'fit-seal.json',{'protocol':PROTOCOL+'-fit-seal','manifest_sha256':digest(work/'manifest.json'),
         'pretest_panel_access':visit,'test_generated':False,'rows':rows,'validation_curves':curve})


def checked_fit(work,lock):
    receipt=json.loads((work/'fit-seal.json').read_bytes())
    assert receipt['manifest_sha256']==digest(work/'manifest.json') and not receipt['test_generated']
    assert receipt['pretest_panel_access']=={'train':64,'development':24}
    assert set(receipt['rows'])=={f'{s}-{a}' for s in FIT_SEEDS for a in ARMS}
    for s in FIT_SEEDS:
        assert set(receipt['validation_curves'][str(s)])==set(map(str,AGES))
        for a in ARMS:
            item=f'{s}-{a}'; x=receipt['rows'][item]
            assert (x['fit_steps'],x['label_exposure'],x['fit_seed'],x['mode'])==(256,10240,s,a)
            assert x['ordered_batch_sha256']==schedule(s)[1] and x['checkpoint_sha256']==digest(work/f'{item}.pt')
    return receipt


def restored(work,seed):
    nets=initialize(seed)
    for a,model in nets.items():
        data=torch.load(work/f'{seed}-{a}.pt',weights_only=True,map_location='cpu')
        assert (data['mode'],data['seed'],data['step'])==(a,seed,256)
        model.load_state_dict(data['state'],strict=True);model.eval()
    return nets


@torch.inference_mode()
def timing(nets,state,query):
    arms={**nets,EXACT:None}; samples={m:[] for m in arms}
    for a in arms:
        for _ in range(16):infer(arms[a],state,query)
    for block in PROFILE_ORDER*3:
        for a in block:
            start=perf_counter_ns()
            for _ in range(64):infer(arms[a],state,query)
            samples[a].append((perf_counter_ns()-start)/64/1000)
    return {'rows_per_batch':len(state),'timed_blocks_per_arm':12,'wall_us_per_batch':samples,
            'median_wall_us_per_batch':{a:median(v) for a,v in samples.items()}}


def endpoint(work,lock):
    assert not (work/'endpoint.json').exists()
    sealed=checked_fit(work,lock); visit={}
    dev,dev_sha,_=panel(lock,'development',visit)
    id_,id_sha,id_writes=panel(lock,'test_id',visit,authorized=True)
    ood,ood_sha,ood_writes=panel(lock,'test_ood',visit,authorized=True)
    assert id_sha!=ood_sha and visit=={'development':24,'test_id':48,'test_ood':48}
    assert all(sealed['rows'][f'{s}-{a}']['dev_data_sha256']==dev_sha for s in FIT_SEEDS for a in ARMS)
    fit={}; effects=[]; false=[]
    for seed in FIT_SEEDS:
        nets=restored(work,seed)
        a,_,_=evaluate(nets,id_); b,correct,negative=evaluate(nets,ood)
        effects.append(correct['key_score_then_latest']-correct['unconstrained'])
        false.append(negative['key_score_then_latest']-negative['unconstrained'])
        fit[str(seed)]={'id':a,'ood':b,'development_cpu_timing':timing(nets,dev[0][:40],dev[1][:40])}
    diff=np.stack(effects);assert diff.shape==(3,48)
    hist=Counter(tuple(map(int,row)) for row in diff.T)
    ordered=sorted(hist.items()); matrix=np.array([x for x,num in ordered for _ in range(num)],dtype=np.float64).T/3
    rng=np.random.default_rng(199087)
    draw_fit=rng.integers(0,3,size=(20000,3));draw_case=rng.integers(0,48,size=(20000,48))
    draw=matrix[draw_fit[:,:,None],draw_case[:,None,:]].mean(axis=(1,2));ci=list(map(float,np.quantile(draw,[.025,.975])))
    paired=diff.mean(axis=1)/3; mean=float(paired.mean()); guard=float(np.array(false).mean())
    gates={'minimum_gain':mean>=.05,'positive_in_two_seeds':bool((paired>0).sum()>=2),
           'positive_lower_paired_bound':ci[0]>0,'never_observed_false_presence_guardrail':guard<=.02}
    save(work/'endpoint.json',{'protocol':PROTOCOL+'-endpoint','manifest_sha256':digest(work/'manifest.json'),
        'fit_seal_sha256':digest(work/'fit-seal.json'),'panel_sha256':{'test_id':id_sha,'test_ood':ood_sha},
        'test_max_dirty_bytes':{'test_id':id_writes,'test_ood':ood_writes},'test_access_after_nine_fit_authentication':visit,
        'by_seed':fit,'primary':{'ood_exact_latest_effect':mean,'paired_95':ci,
        'same_order_per_seed_effects':paired.tolist(),'paired_delta_histogram_in_units_of_one_third':[
            {'fit_delta_vector':list(x),'episode_count':n} for x,n in ordered],
        'ood_never_observed_false_presence_difference':guard,'gates':gates,'passes':all(gates.values())}})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('freeze','fixture','fit','score'));p.add_argument('work',type=Path);a=p.parse_args()
    assert __debug__
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    lock=manifest(); at=a.work/'manifest.json'
    if a.phase=='freeze':
        a.work.mkdir(parents=True,exist_ok=False);save(at,lock);return
    assert lock==json.loads(at.read_bytes())
    if a.phase=='fixture':
        visit={};dev,stamp,dirty=panel(lock,'development',visit)
        kernels,k,l=evaluate(initialize(FIT_SEEDS[0]),dev)
        assert visit=={'development':24} and kernels[EXACT]['all_view_joint_exact_slot_cases']==24
        save(a.work/'development-only-fixture.json',{'protocol':PROTOCOL+'-fixture','source_stage_sha256':digest(at),
             'only_development_generated':visit,'development_sha256':stamp,'max_dirty_bytes':dirty,
             'typed_reference_cases':24,'heldout_generation':'none'})
    elif a.phase=='fit':fit(a.work,lock)
    else:endpoint(a.work,lock)


if __name__=='__main__':
    main()
