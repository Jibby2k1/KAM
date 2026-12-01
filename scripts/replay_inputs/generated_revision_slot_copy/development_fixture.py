#!/usr/bin/env python3
"""Verify generated payload remapping and matching/copy factorization on dev only."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

VIEWS=('before','after','sham','no_op','withheld')


def learnable_copy_model(proto):
    model=proto.LocalMLP(hidden=32)
    assert sum(p.numel() for p in model.parameters())==32049
    return model


def correct_slot_and_payload(records, query):
    slots=[i for i,event in enumerate(records) if event[:5]==query]
    if not slots:
        return 36,None
    slot=slots[-1]
    return slot,records[slot][5:]


def episodes(proto, descriptors):
    samples=[]
    distinction_checks=0
    for entry in descriptors:
        seed=entry['episode_seed']; scenario=proto.example(seed)
        assert scenario['target']==entry['query_address_hex']
        raw={view:[bytes.fromhex(value or scenario['views'][view]['event_slots'][-1]) for value in scenario['views'][view]['event_slots']]
             for view in VIEWS}
        unique=sorted({event for history in raw.values() for event in history})
        mappings=Random(2_470_000+seed*37).sample(range(65536),2*len(unique))
        remap_vectors=[]
        for index in range(2):
            mapping=dict(zip(unique,mappings[index*len(unique):(index+1)*len(unique)],strict=True))
            stored=[]
            for view in VIEWS:
                q=bytes.fromhex(scenario['target']); records=raw[view]
                new=[x[:5]+mapping[x].to_bytes(2,'little') for x in records]
                slot,old_answer=correct_slot_and_payload(records,q)
                s,answer=correct_slot_and_payload(new,q)
                assert len(new)==36 and slot==s
                assert (old_answer.hex() if old_answer is not None else None)==scenario['views'][view]['expected'][scenario['target']]
                if s!=36:
                    assert answer==mapping[records[s]].to_bytes(2,'little')
                    assert all(answer!=x[5:] for j,x in enumerate(new) if j!=s)
                    distinction_checks+=1
                else:
                    assert answer is None
                buffer=bytearray(320)
                for observed in new:
                    cursor=buffer[0]; offset=1+7*cursor
                    prior=bytes(buffer); buffer[offset:offset+7]=observed;buffer[0]=cursor+1
                    assert len(buffer)==320 and sum(a!=b for a,b in zip(buffer,prior,strict=True))<=8
                sliced=[bytes(buffer[1+7*t:1+7*(t+1)]) for t in range(buffer[0])]
                assert correct_slot_and_payload(sliced,q)==(s,answer)
                assert [x[:5] for x in new]==[x[:5] for x in records]
                stored.append((buffer,q,s,answer))
            remap_vectors.append(stored)
        for a,b in zip(*remap_vectors,strict=True):
            assert a[1:3]==b[1:3]
            assert a[3]!=b[3] or a[3] is None and b[3] is None
        samples.extend(item for remap in remap_vectors for item in remap)
    return samples,distinction_checks


def target_features(proto, samples):
    states=torch.tensor([list(x[0]) for x in samples],dtype=torch.uint8)
    query=torch.tensor([list(x[1]) for x in samples],dtype=torch.uint8)
    labels=torch.tensor([x[2] for x in samples])
    values=torch.tensor([list(x[3] or b'\0\0') for x in samples],dtype=torch.uint8)
    present=labels<36
    payload=proto.bits(values)
    features=proto.bits(states[:,1:253].reshape(-1,36,7)[...,:5])
    mismatch=(features-proto.bits(query)[:,None,:]).abs()
    events=torch.cat((mismatch,torch.linspace(1/36.,1.,36)[None,:,None].expand(len(query),-1,-1),
                      torch.ones(len(query),36,1)),dim=-1)
    return states,query,labels,torch.cat((present[:,None],payload),dim=1),events


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--splits',type=Path,required=True); p.add_argument('--prototype',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    raw=json.loads(a.splits.read_bytes()); spec=importlib.util.spec_from_file_location('slot_copy_proto',a.prototype)
    proto=importlib.util.module_from_spec(spec);spec.loader.exec_module(proto)
    torch.set_num_threads(1)
    start=perf_counter()
    sample,n=episodes(proto,raw['splits']['development']['episodes'])
    state,query,target,labels,route=target_features(proto,sample)
    assert route.shape==(160,36,42) and n==128
    assert torch.equal(route.reshape(16,2,5,36,42)[:,0],route.reshape(16,2,5,36,42)[:,1])
    torch.manual_seed(188173)
    router=torch.nn.Linear(42,1); null=torch.nn.Parameter(torch.zeros(())); parameters=list(router.parameters())+[null]
    assert sum(x.numel() for x in parameters)==44
    opt=torch.optim.AdamW(parameters,lr=.03)
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        scores=torch.cat((router(route).squeeze(-1),null.expand(len(target),1)),dim=-1)
        F.cross_entropy(scores,target).backward();opt.step()
    assert torch.isfinite(scores).all()
    copy_mlp_times={}
    for mode in ('isolated_bits','full_context'):
        started=perf_counter()
        model=learnable_copy_model(proto);optimizer=torch.optim.AdamW(model.parameters(),lr=.003)
        raw_bytes=(state.float()/255) if mode=='full_context' else torch.zeros_like(state.float())
        q=(query.float()/255) if mode=='full_context' else torch.zeros_like(query.float())
        padded_query=F.pad(q,(0,2)); ctx=torch.cat((raw_bytes,padded_query),dim=1)
        aux=F.pad(labels.float()*2-1,(320-labels.shape[1],0))
        valid=target<36
        for _ in range(12):
            optimizer.zero_grad(set_to_none=True)
            logits=model.readout(torch.cat((raw_bytes + .1*model.update(ctx).tanh()+aux,q),dim=1))
            loss=F.binary_cross_entropy_with_logits(logits[:,0],valid.float())+F.binary_cross_entropy_with_logits(logits[valid,1:],labels[valid,1:].float())
            assert torch.isfinite(loss); loss.backward();optimizer.step()
        copy_mlp_times[mode]=perf_counter()-started
    receipt={'protocol':'kam-generated-revision-slot-copy-dev-fixture-v1','cases_used':16,'views_with_remaps':len(sample),
        'generated_final_panel_materialized':False,'split_sha256':sha256(a.splits.read_bytes()).hexdigest(),
        'correct_slot_and_output_survive_serialization':True,'paired_remap_route_features_exact':True,
        'present_rows_with_unique_correct_payload_across_slots':n,'byte_budget_per_observation':8,'retained_bytes':320,
        'router_parameters':44,'both_learned_readers_parameters':32049,'cpu_threads':1,
        'finite_router_and_reader_updates':12,'development_fixture_elapsed_seconds':perf_counter()-start,
        'reader_seconds_12_steps_on_160_views':copy_mlp_times}
    a.output.write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
