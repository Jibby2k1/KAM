#!/usr/bin/env python3
"""Run the frozen generated-only slot-selection and payload-copy study."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PROTOCOL='kam-generated-revision-slot-copy-heldout-v1'
PIR='fbe1896e1a057cfa13bba6fdfdc5ee870c2b2ecc1d80b0638533b8929a06d7e2'
RESULTS=Path('results/general_benchmarks_evidence_loss')
PACKAGE=Path('scripts/replay_inputs/generated_revision_slot_copy')
PROTO=Path('scripts/replay_inputs/persistent_revision_generated/revision_smoke.py')
COMPONENTS=('router','isolated_bits','full_context')
READERS=('byte_copy','isolated_bits','full_context')
VIEWS=('before','after','sham','no_op','withheld')
SEEDS=(188173,188179,188189)
AGES=(0,64,128,256)
WIDTH=40
NULL=36


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def canon(data):
    return (json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()


def read(path):
    return json.loads(path.read_bytes())


def write(path,data):
    temporary=path.with_suffix('.pending'); temporary.write_bytes(canon(data)); temporary.replace(path)


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec); spec.loader.exec_module(obj); return obj


def check_registration(repo):
    manifest=repo/RESULTS/'ld-generated-revision-slot-copy-protocol.json'
    assert digest(manifest)==PIR
    register=read(manifest)
    assert register['protocol']==PROTOCOL
    for file,check in register['source_sha256'].items():
        assert digest(repo/file)==check,file
    assert register['fit']['initialization_seeds']==list(SEEDS) and register['fit']['development_ages']==list(AGES)
    assert register['fit']['fixed_training_updates']==AGES[-1]
    partitions=repo/PACKAGE/'splits.json'
    assert digest(partitions)==register['panel']['registered_split_sha256']
    raw=read(partitions)
    earlier=read(repo/RESULTS/'ld-generated-revision-retained-holdout-protocol.json')
    used_seeds={r['episode_seed'] for x in earlier['splits'].values() for r in x['episodes']}|set(range(188101,188109))
    used_keys={r['query_address_hex'] for x in earlier['splits'].values() for r in x['episodes']}
    from random import Random
    used_keys|={bytes((Random(seed).sample(range(256),35)[0],0,0,0,0)).hex() for seed in range(188101,188109)}
    for split,n,remaps in (('train',32,1),('development',16,2),('test',32,2)):
        lock=raw['splits'][split]; members=lock['episodes']
        keys={r['query_address_hex'] for r in members}; seeds={r['episode_seed'] for r in members}
        assert len(keys)==len(seeds)==len(members)==lock['episode_count']==n
        assert lock['paired_remaps']==remaps and sha256(canon(members)).hexdigest()==lock['ordered_seed_target_sha256']
        assert used_keys.isdisjoint(keys) and used_seeds.isdisjoint(seeds)
        used_keys.update(keys);used_seeds.update(seeds)
    return register,raw['splits']


def execution_lock(repo, register):
    revisions=repo/RESULTS/'ld-generated-revision-retained-diagnosis-manifest.json'
    return {'protocol':PROTOCOL,'preregistration_sha256':PIR,'runner_sha256':digest(Path(__file__)),
            'registered_sources_sha256':register['source_sha256'],'runtime':{'system':platform.system(),
                'machine':platform.machine(),'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,
                'torch_threads':torch.get_num_threads()},
            'prior_package_tree':read(revisions)['kam_import_package'],
            'fit_seeds':list(SEEDS),'steps':AGES[-1],'trained_components':list(COMPONENTS),
            'primary_present_payload_exact_rule':'Sign-test the 16 payload logits on oracle-present rows independent of the separate presence logit.',
            'paired_resampling_order':'Canonical sorted histogram of joint integer delta vectors across fits; no row identity is required to replay the paired bootstrap.',
            'scoring_source':'Exact packed bytes, fixed last checkpoint, authenticated 9-fit seal.'}


def exact_slots(states,queries):
    records=states[:,1:253].reshape(-1,36,7)
    ids=torch.arange(36)[None,:]
    eligible=ids<states[:,0,None]
    same=(records[:,:,:5]==queries[:,None,:]).all(-1) & eligible
    found=torch.where(same,ids,-1).max(dim=1).values
    return torch.where(found>=0, found, NULL)


def selected_data(proto,states,indices):
    records=states[:,1:253].reshape(-1,36,7)
    has=indices<NULL
    assert bool(torch.all(indices>=0)) and bool(torch.all(indices<=NULL))
    payload=records[torch.arange(len(states)),indices.clamp_max(35),5:]
    payload=torch.where(has[:,None],payload,0)
    return torch.cat((has[:,None],proto.bits(payload)),dim=1)


def materialize(proto, fixture, partition, name, visits, *, approved_test=False):
    assert name in ('train','development') or name=='test' and approved_test
    assert name not in visits
    members=partition['episodes']; n=len(members)
    both,distinct=fixture.episodes(proto,members)
    assert len(both)==n*10 and distinct==n*8
    remaps=partition['paired_remaps']
    selected=both if remaps==2 else [x for i,x in enumerate(both) if i%10<5]
    data=fixture.target_features(proto,selected)
    states,query,slot,answer,route=data
    assert states.shape==(n*5*remaps,320) and bool((states[:,0]==36).all())
    assert torch.equal(exact_slots(states,query),slot) and torch.equal(selected_data(proto,states,slot),answer)
    is_present=slot<NULL
    assert torch.equal(is_present.reshape(-1,5),torch.tensor([True]*4+[False]).repeat(n*remaps,1))
    if remaps==2:
        assert torch.equal(route.reshape(n,2,5,36,42)[:,0],route.reshape(n,2,5,36,42)[:,1])
    receipt=sha256(b''.join(t.contiguous().numpy().tobytes() for t in data)).hexdigest()
    visits[name]=n
    return data,receipt


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.scorer=nn.Linear(42,1)
        self.null=nn.Parameter(torch.zeros(()))

    def forward(self,features,states):
        scores=self.scorer(features).squeeze(-1)
        mask=torch.arange(36)[None,:]<states[:,0,None]
        return torch.cat((scores.masked_fill(~mask,-torch.inf),self.null.expand(len(scores),1)),dim=-1)


def decoder(net,kind,states,queries,selected):
    raw=states.float()/255 if kind=='full_context' else torch.zeros_like(states,dtype=torch.float32)
    q=queries.float()/255 if kind=='full_context' else torch.zeros_like(queries,dtype=torch.float32)
    context=torch.cat((raw,F.pad(q,(0,2))),dim=1)
    auxiliary=F.pad(selected.float()*2-1,(320-selected.shape[-1],0))
    features=raw+.1*net.update(context).tanh()+auxiliary
    return net.readout(torch.cat((features,q),dim=1))


def schedule(seed):
    rng=torch.Generator().manual_seed(2_189_000+seed)
    episodes=torch.cat([torch.randperm(32,generator=rng).reshape(4,8) for _ in range(64)],dim=0)
    batches=(episodes[:,:,None]*5+torch.arange(5)[None,None,:]).reshape(256,40)
    return batches,sha256(batches.numpy().astype('<i8').tobytes()).hexdigest()


def models(proto,fixture,seed):
    nets={}
    for name in COMPONENTS:
        torch.manual_seed(seed)
        net=Router() if name=='router' else fixture.learnable_copy_model(proto)
        assert sum(p.numel() for p in net.parameters())==(44 if name=='router' else 32049)
        nets[name]=net
    return nets


def slot_receipt(picked,target):
    hit=picked==target; n=len(target)//10
    paired=hit.reshape(n,2,5); pred=picked.reshape(n,2,5)
    assert torch.equal(pred[:,0],pred[:,1]), 'Payload-remap route invariance'
    slots={name:int(paired[:,:,i].sum()) for i,name in enumerate(VIEWS)}
    return {'rows':len(hit),'slot_correct':int(hit.sum()),'slot_correct_by_view':slots,
            'present_correct_latest_slot':int(hit[target<36].sum()),'withheld_correct_null':slots['withheld'],
            'same_slot_on_both_payload_remaps_cases':n,'cases_all_slots_exact_both_remaps':int(paired.all(dim=(1,2)).sum())}


def read_metrics(logits,gold,target,pick,learnt):
    actual=logits>=0; gold=gold.bool(); n=len(target)//10
    present=target<36; copied=(actual[:,1:]==gold[:,1:]).all(dim=1)
    has=actual[:,0]==present; overall=has & (~present | copied)
    correct_route=pick==target; safe=present & correct_route
    cases=overall.reshape(n,2,5)
    return {'examples':len(target),'present_rows':int(present.sum()),
            'present_payload_exact':int((present & copied).sum()),'present_payload_exact_by_view':{
                name:int((present & copied).reshape(n,2,5)[:,:,i].sum()) for i,name in enumerate(VIEWS[:-1])},
            'correct_route_present_rows':int(safe.sum()),'payload_exact_given_correct_route':int((safe & copied).sum()),
            'present_payload_bit_accuracy':float((actual[present,1:]==gold[present,1:]).float().mean()),
            'presence_bce_all_rows':float(F.binary_cross_entropy_with_logits(logits[:,0].float(),present.float())) if learnt else None,
            'presence_correct':int(has.sum()),'withheld_abstentions':int(has[~present].sum()),
            'exact_views':int(overall.sum()),'exact_views_by_view':{name:int(cases[:,:,i].sum()) for i,name in enumerate(VIEWS)},
            'whole_case_exact_by_remap':[int(k) for k in cases.all(dim=2).sum(dim=0)],
            'whole_cases_exact_both_remaps':int(cases.all(dim=(1,2)).sum()),
            'case_payload_exact_both_remaps':int(copied.reshape(n,2,5)[:,:,:4].all(dim=(1,2)).sum())}, copied


@torch.inference_mode()
def compare(proto,nets,data):
    states,query,target,gold,features=data
    all_rows={}; hand={}
    for which,pick in (('exact_route',exact_slots(states,query)),('learned_route',nets['router'](features,states).argmax(-1))):
        chose=selected_data(proto,states,pick)
        slots=slot_receipt(pick,target); all_rows[which]={'slots':slots,'readers':{}}
        for mode in READERS:
            output=chose*2-1 if mode=='byte_copy' else decoder(nets[mode],mode,states,query,chose)
            tested,same=read_metrics(output,gold,target,pick,mode!='byte_copy')
            if mode=='byte_copy':
                assert tested['exact_views']==slots['slot_correct'], 'Exact copy must isolate routing with injective payloads'
                assert tested['payload_exact_given_correct_route']==tested['correct_route_present_rows']
            all_rows[which]['readers'][mode]=tested
            if which=='exact_route' and mode!='byte_copy':
                hand[mode]=same.reshape(-1,2,5)[:,:,:4].numpy().mean(axis=(1,2))
    return all_rows, hand['isolated_bits']-hand['full_context']


def fit(work, splits, proto, fixture):
    assert not (work/'fit-seal.json').exists() and not list(work.glob('*.pt'))
    visits={}; train,train_sha=materialize(proto,fixture,splits['train'],'train',visits)
    dev,dev_sha=materialize(proto,fixture,splits['development'],'development',visits)
    receipts={}; dev_curves={}
    for seed in SEEDS:
        nets=models(proto,fixture,seed); batch,draw_sha=schedule(seed)
        opt={key:torch.optim.AdamW(value.parameters(),lr=.03 if key=='router' else .003)
             for key,value in nets.items()}
        steps=0; durations={key:0. for key in COMPONENTS}; development={}
        for step in range(257):
            if step in AGES:
                development[str(step)]=compare(proto,nets,dev)[0]
            if step==256:
                break
            take=batch[step]; state,queries,target,gold,features=(block[take] for block in train)
            # Train both decoders on the oracle payload derived from counted retained bytes.
            evidence=selected_data(proto,state,target); assert torch.equal(evidence,gold)
            present=target<NULL
            for key,net in nets.items():
                begin=perf_counter(); optimizer=opt[key]; optimizer.zero_grad(set_to_none=True)
                if key=='router':
                    loss=F.cross_entropy(net(features,state),target)
                else:
                    y=decoder(net,key,state,queries,evidence)
                    loss=F.binary_cross_entropy_with_logits(y[:,0],present.float())+F.binary_cross_entropy_with_logits(y[present,1:],gold[present,1:])
                assert torch.isfinite(loss); loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
                optimizer.step(); durations[key]+=perf_counter()-begin
            steps+=1
        assert steps==256; dev_curves[str(seed)]=development
        for key,net in nets.items():
            name=f'{seed}-{key}'; at=work/f'{name}.pt'; pend=at.with_suffix('.pending')
            torch.save({'state':net.state_dict(),'kind':key,'step':steps,'seed':seed},pend); pend.replace(at)
            receipts[name]={'component':key,'seed':seed,'optimizer_steps':steps,'view_exposure':256*40,
                            'same_minibatch_schedule_sha256':draw_sha,'checkpoint_sha256':digest(at),
                            'train_data_sha256':train_sha,'development_data_sha256':dev_sha,
                            'train_seconds_excluding_development':durations[key]}
        print('sealed fit',seed,flush=True)
    assert visits=={'train':32,'development':16} and len(receipts)==9
    write(work/'fit-seal.json',{'protocol':PROTOCOL+'-fit-seal','execution_lock_sha256':digest(work/'execution-lock.json'),
              'components':receipts,'development_only_curves':dev_curves,'episode_materialization_before_seal':visits,
              'test_payloads_opened':False})


def seal_check(work):
    s=read(work/'fit-seal.json')
    assert s['protocol']==PROTOCOL+'-fit-seal' and s['execution_lock_sha256']==digest(work/'execution-lock.json')
    assert s['episode_materialization_before_seal']=={'train':32,'development':16} and not s['test_payloads_opened']
    assert set(s['components'])=={f'{seed}-{key}' for seed in SEEDS for key in COMPONENTS}
    for seed in SEEDS:
        draw=schedule(seed)[1]
        assert set(s['development_only_curves'][str(seed)])==set(map(str,AGES))
        for key in COMPONENTS:
            name=f'{seed}-{key}'; record=s['components'][name]
            assert (record['optimizer_steps'],record['view_exposure'],record['seed'],record['component'])==(256,10240,seed,key)
            assert draw==record['same_minibatch_schedule_sha256'] and digest(work/f'{name}.pt')==record['checkpoint_sha256']
    for cell in ('train_data_sha256','development_data_sha256'):
        assert len({x[cell] for x in s['components'].values()})==1
    return s


def score(work,splits,proto,fixture):
    assert not (work/'test-summary.json').exists()
    seal=seal_check(work)
    events={}; data,test_sha=materialize(proto,fixture,splits['test'],'test',events,approved_test=True)
    assert events=={'test':32}
    table={}; effects=[]
    for seed in SEEDS:
        nets=models(proto,fixture,seed)
        for key,net in nets.items():
            stored=torch.load(work/f'{seed}-{key}.pt',map_location='cpu',weights_only=True)
            assert (stored['step'],stored['seed'],stored['kind'])==(256,seed,key)
            net.load_state_dict(stored['state'],strict=True);net.eval()
        table[str(seed)],delta=compare(proto,nets,data)
        effects.append(delta)
    delta=np.stack(effects); assert delta.shape==(3,32)
    # Each case contains two remaps and four present views per remap.
    units=(delta*8).astype(np.int8); assert np.array_equal(units,delta*8)
    histogram=Counter(tuple(map(int,v)) for v in units.T)
    ordered=sorted(histogram.items())
    paired=np.array([v for v,count in ordered for _ in range(count)],dtype=np.float64).T/8
    rng=np.random.default_rng(188233)
    groups=rng.integers(0,3,size=(20000,3)); case=rng.integers(0,32,size=(20000,32))
    draws=paired[groups[:,:,None],case[:,None,:]].mean((1,2))
    low,high=map(float,np.quantile(draws,[.025,.975])); by=delta.mean(axis=1); mean=float(by.mean())
    raw={'protocol':PROTOCOL+'-summary','execution_lock_sha256':digest(work/'execution-lock.json'),
         'fit_seal_sha256':digest(work/'fit-seal.json'),'predeclared_manifest_sha256':PIR,
         'test_generated_bytes_sha256':test_sha,'generated_episode_count':32,'paired_remaps_per_episode':2,
         'views_per_seed':320,'present_views_per_seed':256,'paired_fit_seeds':list(SEEDS),'test_crossed_tables':table,
         'primary':{'isolated_minus_full_context_on_exact_route':mean,'paired_95':[low,high],'paired_draws':20000,
                    'paired_deltas_by_fit_seed':{str(k):float(v) for k,v in zip(SEEDS,by,strict=True)},
                    'paired_episode_delta_histogram_units_of_one_eighth':[
                        {'fit_seed_delta_vector':list(v),'episode_count':count} for v,count in ordered],
                    'at_least_five_points':mean>=.05,'favorable_two_of_three':bool(np.sum(by>0)>=2),
                    'lower_bound_strictly_positive':low>0,'passes':bool(mean>=.05 and np.sum(by>0)>=2 and low>0)},
         'audit':{'all_nine_checkpoints_verified_before_generating_test_payloads':True,'generated_fit_test_access':0,
                  'deterministic_copy_exact_iff_right_slot_on_all_final_rows':True,'same_writer_every_arm':True,
                  'record_buffer_bytes':320,'max_attempted_bytes_per_observation':8,
                  'all_serialized_routes_and_labels_independently_verified':True,'both_remaps_retain_identical_route_features':True}}
    write(work/'test-summary.json',raw)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('phase',choices=('freeze','fit','score'))
    p.add_argument('work',type=Path); p.add_argument('--code-root',type=Path,required=True); a=p.parse_args()
    assert __debug__
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    repo=a.code_root.resolve(); register,splits=check_registration(repo); lock=execution_lock(repo,register)
    if a.phase=='freeze':
        a.work.mkdir(parents=True,exist_ok=False);write(a.work/'execution-lock.json',lock);return
    assert lock==read(a.work/'execution-lock.json')
    proto=load(repo/PROTO,'revision_slot_copy_prototype'); fixture=load(repo/PACKAGE/'development_fixture.py','revision_slot_copy_features')
    if a.phase=='fit':
        fit(a.work,splits,proto,fixture)
    else:
        score(a.work,splits,proto,fixture)


if __name__=='__main__':
    main()
