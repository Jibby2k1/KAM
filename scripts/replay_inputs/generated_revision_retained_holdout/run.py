#!/usr/bin/env python3
"""Fit a frozen generated-only revision study, then unlock independent test episodes."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

PROTOCOL='kam-generated-revision-retained-fresh-key-holdout-v1'
BASE=Path('/private/tmp/kam-dec01-public.qux912')
SPEC=BASE/'results/general_benchmarks_evidence_loss/ld-generated-revision-retained-holdout-protocol.json'
PROTOTYPE=BASE/'scripts/replay_inputs/persistent_revision_generated/revision_smoke.py'
DIAG=BASE/'scripts/replay_inputs/generated_revision_retained_diagnosis/diagnose.py'
SPEC_PIN='3941ccae477da3892fad5ecfa939b5d611f2a37dc5ae6e827cff10b1f1ca6eae'
ARMS=('original','append_raw','append_typed','query_only')
VIEWS=('before','after','sham','no_op','withheld')
RAW={name:idx for idx,name in enumerate(VIEWS)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def canon(row):
    return (json.dumps(row,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()


def write(path,value):
    pending=path.with_suffix('.pending'); pending.write_bytes(canon(value)); pending.replace(path)


def plan():
    assert digest(SPEC)==SPEC_PIN
    spec=json.loads(SPEC.read_bytes())
    assert spec['protocol']==PROTOCOL and digest(PROTOTYPE)==spec['prototype_source_sha256']
    assert spec['training_schedule']['optimization_steps']==spec['training_schedule']['evaluate_frozen_test_once_at_step']==256
    assert spec['training_schedule']['report_development_ages']==[0,64,128,256]
    assert not spec['training_schedule']['checkpoint_or_hyperparameter_selection']
    known_seeds=set(); known_keys=set()
    for panel in spec['splits'].values():
        members=panel['episodes']; assert sha256(canon(members)).hexdigest()==panel['ordered_seed_target_sha256']
        seeds={row['episode_seed'] for row in members}; keys={row['query_address_hex'] for row in members}
        assert len(members)==len(seeds)==len(keys)==panel['episode_count']
        assert known_seeds.isdisjoint(seeds) and known_keys.isdisjoint(keys)
        known_seeds.update(seeds);known_keys.update(keys)
    return spec


def pinned(spec):
    return {'protocol':PROTOCOL,'split_manifest_sha256':SPEC_PIN,
            'source_sha256':{'runner':digest(Path(__file__)),'prototype':digest(PROTOTYPE),'diagnostic':digest(DIAG)},
            'software':{'system':platform.system(),'machine':platform.machine(),'python':platform.python_version(),
                        'torch':str(torch.__version__),'numpy':np.__version__,'torch_intraop_threads':1},
            'paired_fit_seeds':spec['fit_initialization_seeds'],'learned_arms':list(ARMS),
            'first_test_data_open_phase':'score after twelve fitted receipts and checkpoints are verified'}


def hidden_panel(api,spec,split,*,test_allowed=False):
    assert split in ('train','development') or split=='test' and test_allowed
    observations,queries,presence,payloads=[],[],[],[]
    for member in spec['splits'][split]['episodes']:
        case=api.example(member['episode_seed']); assert case['target']==member['query_address_hex']
        for name in VIEWS:
            view=case['views'][name]; assert view['query']==case['target']
            neutral=view['event_slots'][-1]; assert neutral is not None
            events=[bytes.fromhex(v or neutral) for v in view['event_slots']]
            query=bytes.fromhex(view['query']); gold=view['expected'][view['query']]
            expected=None if gold is None else bytes.fromhex(gold)
            event_map={}; bank=api.RevisionStore()
            for ev in events:
                event_map[ev[:api.KEY_BYTES]]=ev[api.KEY_BYTES:]
                attempted,dirty=bank.write(ev); assert 0<=dirty<=attempted<=api.RECORD_BYTES
            actual=bank.read_slot(bank.exact_slot(query))
            assert actual==event_map.get(query)==expected
            observations.append([list(v) for v in events]);queries.append(list(query))
            presence.append(expected is not None);payloads.append(list(bytes(api.PAYLOAD_BYTES) if expected is None else expected))
    tensors=tuple(torch.tensor(x,dtype=(torch.bool if i==2 else torch.uint8)) for i,x in enumerate((observations,queries,presence,payloads)))
    n=spec['splits'][split]['views']; assert tensors[0].shape==(n,36,7) and tensors[1].shape==(n,5)
    assert torch.equal(tensors[2].reshape(-1,5),torch.tensor([True]*4+[False]).repeat(n//5,1))
    h=sha256(b''.join(x.numpy().tobytes() for x in tensors)).hexdigest()
    return tensors,h


def order(seed):
    generator=torch.Generator().manual_seed(1_880_000+seed)
    permutations=[torch.randperm(64,generator=generator).reshape(8,8) for _ in range(32)]
    episodes=torch.cat(permutations,dim=0)
    ids=(episodes[:,:,None]*5+torch.arange(5)[None,None,:]).reshape(256,40)
    return ids,sha256(ids.numpy().astype('<i8').tobytes()).hexdigest()


def fixed_state(api, observations):
    count,steps,width=observations.shape
    assert steps*width+1<=api.STATE_BYTES
    state=torch.zeros(count,api.STATE_BYTES,dtype=torch.uint8)
    for step, obs in enumerate(observations.unbind(1)):
        start=1+step*width
        state[:,start:start+width]=obs
        state[:,0]+=1
    return state


def appended_read(api,diag,net,state,queries,typed):
    raw,q=state.float()/255, queries.float()/255
    context=torch.cat((raw,q,F.pad(q[:,:0],(0,api.RECORD_BYTES-1-api.KEY_BYTES))),dim=1)
    features=raw+.1*net.update(context).tanh()
    if typed:
        evidence=diag.observed_last_match(api,state,queries).float()*2-1
        features=features+F.pad(evidence,(api.STATE_BYTES-evidence.shape[-1],0))
    return net.readout(torch.cat((features,q),dim=1))


def model_output(api,diag,canary,net,arm,obs,query):
    if arm=='original':
        return canary.evaluate_batched(api,net,obs,query)
    if arm=='query_only':
        state=torch.zeros(len(obs),api.STATE_BYTES,dtype=torch.uint8)
        for item in obs.unbind(1):
            assert item.shape[-1]==api.RECORD_BYTES-1
    else:
        state=fixed_state(api,obs)
    return state,appended_read(api,diag,net,state,query,arm=='append_typed')


def mask(logits,available,labels):
    predicted=logits>=0
    present_correct=predicted[:,0]==available
    value_correct=(predicted[:,1:]==labels.bool()).all(dim=1)
    exact=present_correct & (~available | value_correct)
    return exact.reshape(-1,5),present_correct.reshape(-1,5)


def measures(logits,available,labels):
    exact,presence=mask(logits,available,labels)
    result={'joint_cases':int(exact.all(dim=1).sum()),'exact_views':int(exact.sum()),
            'cases':len(exact),'views':int(exact.numel()),'presence_correct':int(presence.sum()),
            'exact_by_view':{v:int(exact[:,i].sum()) for i,v in enumerate(VIEWS)},
            'withheld_abstains':int(presence[:,RAW['withheld']].sum()),
            'payload_bit_accuracy':float(((logits[available,1:]>=0)==labels[available].bool()).float().mean())}
    return result,exact.all(dim=1).numpy()


@torch.inference_mode()
def development(api,diag,canary,net,arm,dev):
    obs,query,available,payload=dev
    _,logits=model_output(api,diag,canary,net,arm,obs,query)
    return measures(logits,available,api.bits(payload))[0]


def fit(work,spec,api,diag,canary):
    assert not (work/'fit-seal.json').exists() and not (work/'test-summary.json').exists()
    assert not list(work.glob('*.pt')), 'Use fresh directory to start an interrupted generated fit'
    train,train_pin=hidden_panel(api,spec,'train'); dev,dev_pin=hidden_panel(api,spec,'development')
    parameters=spec['training_parameters_per_learned_arm']; receipts={}
    for seed in spec['fit_initialization_seeds']:
        ids,schedule_pin=order(seed)
        for arm in ARMS:
            torch.manual_seed(seed)
            net=api.LocalMLP(hidden=32); assert sum(p.numel() for p in net.parameters())==parameters
            optimizer=torch.optim.AdamW(net.parameters(),lr=.003)
            elapsed=0.; trace={}
            label=api.bits(train[3]); assert label.shape==(320,16)
            for step in range(257):
                if step in spec['training_schedule']['report_development_ages']:
                    trace[str(step)]=development(api,diag,canary,net,arm,dev)
                if step==256:
                    break
                start=perf_counter()
                slot=ids[step]; obs,query,present=(x[slot] for x in train[:3])
                optimizer.zero_grad(set_to_none=True)
                _, logits=model_output(api,diag,canary,net,arm,obs,query)
                a,b=diag.losses(logits,present,label[slot]); loss=a+b
                assert torch.isfinite(loss)
                loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
                optimizer.step()
                elapsed+=perf_counter()-start
            name=f'{seed}-{arm}'; path=work/f'{name}.pt'
            torch.save({'parameters':net.state_dict(),'seed':seed,'arm':arm,'step':256},path.with_suffix('.pending'))
            path.with_suffix('.pending').replace(path)
            receipts[name]={'seed':seed,'arm':arm,'checkpoint_sha256':digest(path),'schedule_sha256':schedule_pin,
                            'train_data_sha256':train_pin,'dev_data_sha256':dev_pin,'exposure_views':256*40,
                            'learnable_parameters':parameters,'fit_seconds_excluding_dev':elapsed,'dev_curve':trace}
            print('sealed fit',name,flush=True)
    assert len(receipts)==12
    write(work/'fit-seal.json',{'protocol':PROTOCOL+'-fit-seal','execution_lock_sha256':digest(work/'execution-lock.json'),
                               'test_payloads_opened':False,'fits':receipts})


def authenticate(work,spec):
    seal=json.loads((work/'fit-seal.json').read_bytes())
    assert seal['protocol']==PROTOCOL+'-fit-seal' and not seal['test_payloads_opened']
    assert seal['execution_lock_sha256']==digest(work/'execution-lock.json')
    keys={f'{s}-{a}' for s in spec['fit_initialization_seeds'] for a in ARMS}
    assert set(seal['fits'])==keys and len(keys)==12
    for seed in spec['fit_initialization_seeds']:
        schedule=order(seed)[1]
        for arm in ARMS:
            name=f'{seed}-{arm}'; entry=seal['fits'][name]; path=work/f'{name}.pt'
            assert (entry['seed'],entry['arm'],entry['exposure_views'])==(seed,arm,256*40)
            assert entry['schedule_sha256']==schedule and digest(path)==entry['checkpoint_sha256']
    assert len({v['train_data_sha256'] for v in seal['fits'].values()})==1
    assert len({v['dev_data_sha256'] for v in seal['fits'].values()})==1
    return seal


@torch.inference_mode()
def deployment(api,diag,canary,net,arm,inputs,known_fixed):
    obs,query,available,payload=inputs
    broad, logits=model_output(api,diag,canary,net,arm,obs,query)
    maximum=0
    if arm=='original':
        states=[]; scores=[]
        for episodes,key in zip(obs,query,strict=True):
            state=torch.zeros(api.STATE_BYTES,dtype=torch.uint8)
            for event in episodes:
                attempted,changed=net.write(state,bytes(event.tolist()))
                assert 0<=changed<=attempted<=api.RECORD_BYTES
                maximum=max(maximum,changed)
            states.append(state); scores.append(net.logits(state,bytes(key.tolist())))
        serialized=torch.stack(states); deployed=torch.stack(scores)
    else:
        if arm=='query_only':
            assert int(broad.count_nonzero())==0
            serialized=torch.zeros_like(broad); maximum=0
        else:
            serialized,maximum=known_fixed
            assert torch.equal(serialized,broad)
        deployed=appended_read(api,diag,net,serialized,query,arm=='append_typed')
    gold_bits=api.bits(payload)
    reported,joint=measures(deployed,available,gold_bits)
    fit_mask=mask(logits,available,gold_bits)[0]
    persisted=mask(deployed,available,gold_bits)[0]
    data={'scores':reported,'distinct_state_check':diag.ceiling(serialized,query,available,payload),
          'independent_serialization':{'same_state_rows':int((serialized==broad.to(torch.uint8)).all(dim=1).sum()),
                                       'same_exact_decisions':bool(torch.equal(fit_mask,persisted)),
                                       'max_abs_logits_delta':float((logits-deployed).abs().max())},
          'attempted_bytes_per_event':0 if arm=='query_only' else 8,'max_dirty_bytes':maximum}
    return data,joint


def score(work,spec,api,diag,canary):
    assert not (work/'test-summary.json').exists()
    seal=authenticate(work,spec)
    data,test_hash=hidden_panel(api,spec,'test',test_allowed=True)
    obs,query,available,payload=data
    locked,dirty=diag.fixed_append(api,obs)
    assert torch.equal(locked,fixed_state(api,obs))
    bits=diag.observed_last_match(api,locked,query)
    assert torch.equal(bits[:,0],available) and torch.equal(bits[available,1:],api.bits(payload)[available].bool())
    oracle,_=measures(bits.float()*2-1,available,api.bits(payload))
    assert oracle['joint_cases']==len(data[0])//5
    query_limit=diag.ceiling(locked[:,:0],query,available,payload)
    assert query_limit['exact_view_ceiling_by_signature']==3*len(data[0])//5
    report={}; pair_deltas=[]
    for seed in spec['fit_initialization_seeds']:
        report[str(seed)]={}; outcome={}
        for arm in ARMS:
            key=f'{seed}-{arm}'; mat=torch.load(work/f'{key}.pt',weights_only=True,map_location='cpu')
            assert (mat['seed'],mat['arm'],mat['step'])==(seed,arm,256)
            net=api.LocalMLP(hidden=32);net.load_state_dict(mat['parameters'],strict=True);net.eval()
            aggregate,outcome[arm]=deployment(api,diag,canary,net,arm,data,(locked,dirty))
            entry=seal['fits'][key]
            report[str(seed)][arm]={**aggregate,'validation_curves':entry['dev_curve'],
                                    'fit_seconds_excluding_dev':entry['fit_seconds_excluding_dev'],
                                    'checkpoint_sha256':entry['checkpoint_sha256'],
                                    'test_joint_per_episode_sha256':sha256(outcome[arm].tobytes()).hexdigest()}
        assert not outcome['query_only'].any(), 'a constant within-query predictor cannot recover a conflicting five-view group'
        pair_deltas.append(outcome['append_raw'].astype(np.int8)-outcome['original'].astype(np.int8))
    delta=np.array(pair_deltas); rand=np.random.default_rng(188197)
    fs=rand.integers(0,delta.shape[0],size=(20000,delta.shape[0])); episodes=rand.integers(0,delta.shape[1],size=(20000,delta.shape[1]))
    stats=delta[fs[:,:,None],episodes[:,None,:]].mean(axis=(1,2)); low,high=(float(x) for x in np.quantile(stats,[.025,.975]))
    points=delta.mean(axis=1); effect=float(points.mean())
    passes=bool(effect>=.05 and int(np.sum(points>0))>=2 and low>0)
    write(work/'test-summary.json',{'protocol':PROTOCOL+'-summary','fit_seal_sha256':digest(work/'fit-seal.json'),
        'execution_lock_sha256':digest(work/'execution-lock.json'),'registered_split_sha256':SPEC_PIN,'test_data_sha256':test_hash,
        'fresh_test_cases':len(obs)//5,'fresh_test_views':len(obs),'fitted_results':report,
        'exact_typed_oracle':oracle,'query_only_signature_ceiling':query_limit,'oracle_serialized_max_dirty_bytes':dirty,
        'primary':{'append_raw_minus_original_joint_cases_absolute_mean':effect,'paired_95':[low,high],
                   'paired_effects_by_fit_seed':{str(k):float(v) for k,v in zip(spec['fit_initialization_seeds'],points,strict=True)},'passes':passes},
        'audit':{'paired_joint_bootstrap_draws':20000,'native_and_dict_oracle_checked_all_splits':True,
                 'test_payloads_opened_after_all_twelve_fits_sealed':True,'same_split_semantics_no_natural_data':True}})


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('phase',choices=('freeze','fit','score'))
    parser.add_argument('work',type=Path); a=parser.parse_args()
    torch.set_num_threads(1); spec=plan(); expected=pinned(spec)
    if a.phase=='freeze':
        a.work.mkdir(parents=True,exist_ok=False)
        write(a.work/'execution-lock.json',expected)
        return
    assert json.loads((a.work/'execution-lock.json').read_bytes())==expected
    api,diag=import_file('revision_generated',PROTOTYPE),import_file('diagnose_holdout',DIAG)
    canary=diag.load(DIAG.parent/'reference_exact/persistent_fit_smoke.py')
    if a.phase=='fit':
        fit(a.work,spec,api,diag,canary)
    else:
        score(a.work,spec,api,diag,canary)


if __name__=='__main__':
    main()
