#!/usr/bin/env python3
"""Generated-only failure localization for a bounded serialized revision-state canary."""

import argparse
from collections import Counter, defaultdict
import copy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

ROOT = Path('/private/tmp/kam-dec01')
CANARY = ROOT/'revision_fit_smoke/persistent_fit_smoke.py'
PROTOTYPE = ROOT/'persistent_revision_generated/revision_smoke.py'
ORIGINAL = ROOT/'revision_fit_smoke/fit-canary.json'
PIN = '88985487d49713af170a22ec4b9cc9d49bdf88e4c61f0cfa205f46fb4c82dffa'
SEED = 188129
SCHEDULE = (0, 8, 16, 32, 64, 96)
VIEWS = ('before', 'after', 'sham', 'no_op', 'withheld')


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def losses(logits, present, labels):
    separate = F.binary_cross_entropy_with_logits(logits[:, 0], present.float())
    payload = F.binary_cross_entropy_with_logits(logits[present, 1:], labels[present])
    return separate, payload


def score(canary, outputs, present, labels):
    return {**canary.score_output(outputs.detach(), present, labels),
            'payload_bit_accuracy':float(((outputs[present, 1:] >= 0) == labels[present].bool()).float().mean())}


def trace_points(model, api, canary, stream, queries):
    state = torch.zeros((len(stream), api.STATE_BYTES), dtype=torch.float32)
    checkpoints = {0:state}
    for t, obs in enumerate(stream.unbind(1), 1):
        state = canary.update_batched(model,state,obs.float(),api.RECORD_BYTES)
        if t in (1, 4, 8, 16, 36):
            checkpoints[t] = state
    logits = model.readout(torch.cat((state,queries.float()),dim=-1)/255)
    return checkpoints, logits


def pair_deltas(states):
    per_case = states.reshape(-1,len(VIEWS),states.shape[-1]).to(torch.int16)
    distances={}
    for index,name in enumerate(VIEWS[1:],1):
        delta=(per_case[:,0]-per_case[:,index]).abs()
        hamming=(delta!=0).sum(-1).tolist()
        l1=delta.sum(-1).tolist()
        distances[name]={'same_as_before_cases':sum(n==0 for n in hamming),
                         'byte_hamming_min_median_max':[min(hamming),median(hamming),max(hamming)],
                         'byte_l1_min_median_max':[min(l1),median(l1),max(l1)]}
    return distances


def ceiling(states, queries, present, payload):
    groups=defaultdict(Counter)
    for state,q,available,value in zip(states.to(torch.uint8),queries,present,payload,strict=True):
        signature=(bytes(state.tolist()),bytes(q.tolist()))
        result=(bool(available),tuple(value.tolist()) if available else ())
        groups[signature][result]+=1
    return {'distinct_state_query_pairs':len(groups), 'different_label_collision_groups':sum(len(v)>1 for v in groups.values()),
            'exact_view_ceiling_by_signature':sum(max(v.values()) for v in groups.values()),
            'largest_signature_multiplicity':max(sum(v.values()) for v in groups.values())}


def collapse(states, queries, present, payload):
    return {str(t):{'before_to_view':pair_deltas(value),'observability':ceiling(value,queries,present,payload),
                   'distinct_dirty_columns':int((value!=0).any(dim=0).sum()),
                   'median_nonzero_bytes':median((value!=0).sum(dim=1).tolist())} for t,value in states.items()}


def train_writer(api, canary, stream, queries, present, payload, labels, original):
    torch.manual_seed(SEED)
    model=api.LocalMLP(hidden=32)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003)
    history={}
    for step in range(SCHEDULE[-1] + 1):
        optimizer.zero_grad(set_to_none=True)
        states,outputs=trace_points(model,api,canary,stream,queries)
        here=losses(outputs,present,labels)
        if step in SCHEDULE:
            standard=canary.score_output(outputs.detach(),present,labels)
            logged=original['fit_trace'][str(step)]
            assert all(standard[name]==logged[name] for name in standard)
            assert abs(float(here[0].detach())-logged['presence_loss'])<2e-6
            assert abs(float(here[1].detach())-logged['payload_loss'])<2e-6
            history[str(step)]={'presence_bce':float(here[0].detach()),'payload_bce':float(here[1].detach()),
                                **score(canary,outputs,present,labels)}
        if step in (0,SCHEDULE[-1]):
            history[str(step)]['state_evidence']=collapse({t:s.detach() for t,s in states.items()},queries,present,payload)
        if step<SCHEDULE[-1]:
            sum(here).backward()
            optimizer.step()
    return model,states[36].detach(),history


def frozen_readout(api,canary,model,state,queries,present,labels):
    raw=torch.cat((state,queries.float()),dim=1)/255
    whitened=(raw-raw.mean(dim=0))/raw.std(dim=0).clamp_min(1./255)
    x=torch.cat((whitened.double(),torch.ones(len(raw),1,dtype=torch.double)),dim=1)
    desired_y=torch.cat((present[:,None],labels.bool()),dim=1).double()*2-1
    pc=torch.linalg.lstsq(x,desired_y[:,0],rcond=1e-12,driver='gelsd')
    vc=torch.linalg.lstsq(x[present],desired_y[present,1:],rcond=1e-12,driver='gelsd')
    linear=torch.cat(((x@pc.solution)[:,None],x@vc.solution),dim=1)

    result={}
    for name,features in (('raw',raw),('fit_standardized',whitened)):
        readout=copy.deepcopy(model.readout)
        optim=torch.optim.AdamW(readout.parameters(),lr=.003)
        for _ in range(SCHEDULE[-1]):
            optim.zero_grad(set_to_none=True)
            y=readout(features)
            sum(losses(y,present,labels)).backward()
            optim.step()
        result[name]=score(canary,readout(features),present,labels)
    return {'original_readout_96_more_steps_fixed_state':result,
            'float64_direct_linear_interpolation':{**score(canary,linear,present,labels),
             'presence_design_rank':int(pc.rank),'present_payload_design_rank':int(vc.rank),
             'presence_max_abs_from_target':float((linear[:,0]-desired_y[:,0]).abs().max()),
             'present_payload_max_abs_from_target':float((linear[present,1:]-desired_y[present,1:]).abs().max())}}


def fixed_append(api, stream):
    count, steps, event_bytes=stream.shape
    assert event_bytes+1==api.RECORD_BYTES and steps*event_bytes+1<=api.STATE_BYTES
    allocated=torch.zeros((count,api.STATE_BYTES),dtype=torch.uint8)
    dirty=0
    for item in stream.unbind(1):
        old=allocated.clone()
        cursor=allocated[:,0].long()
        dest=1+cursor[:,None]*event_bytes+torch.arange(event_bytes)[None,:]
        allocated.scatter_(1,dest,item.to(torch.uint8))
        allocated[:,0]=(cursor+1).to(torch.uint8)
        changed=(old!=allocated).sum(dim=1)
        assert bool((changed<=api.RECORD_BYTES).all())
        dirty=max(dirty,int(changed.max()))
    deployed=[]
    for row in stream:
        serialized=bytearray(api.STATE_BYTES)
        for event in row:
            cursor=serialized[0]
            offset=1+cursor*event_bytes
            serialized[offset:offset+event_bytes]=bytes(event.tolist())
            serialized[0]=cursor+1
        deployed.append(list(serialized))
    assert torch.equal(allocated,torch.tensor(deployed,dtype=torch.uint8))
    return allocated,dirty


def observed_last_match(api, states, queries):
    size=api.RECORD_BYTES-1
    slots=(api.STATE_BYTES-1)//size
    all_records=states[:,1:1+slots*size].reshape(-1,slots,size)
    row=torch.arange(slots)[None,:]
    equal=(all_records[:,:,:api.KEY_BYTES]==queries[:,None,:].to(torch.uint8)).all(dim=-1)
    used=row<states[:,0,None]
    found=torch.where(equal & used,row,-1).max(dim=1).values
    has=found>=0
    bytes_=all_records[torch.arange(len(states)),found.clamp_min(0),api.KEY_BYTES:]
    bytes_=torch.where(has[:,None],bytes_,0)
    return torch.cat((has[:,None],api.bits(bytes_).bool()),dim=1)


def fit_fixed(api, canary, stream, queries, present, payload, labels, original_parameters):
    encoded,dirty=fixed_append(api,stream)
    raw, q=encoded.float()/255, queries.float()/255
    match=observed_last_match(api,encoded,queries)
    assert torch.equal(match[:,0],present) and torch.equal(match[present,1:],labels[present].bool())
    context=torch.cat((raw,q,F.pad(q[:,:0],(0,api.RECORD_BYTES-1-api.KEY_BYTES))),dim=1)
    trace={}
    for name,conditioned in (('fixed_append_raw_reader',False),('fixed_append_typed_conditioning',True)):
        torch.manual_seed(SEED)
        new=api.LocalMLP(hidden=32)
        params=sum(p.numel() for p in new.parameters())
        assert params==original_parameters
        optimizer=torch.optim.AdamW(new.parameters(),lr=.003)
        stats={}
        for step in range(SCHEDULE[-1] + 1):
            optimizer.zero_grad(set_to_none=True)
            features=raw+.1*new.update(context).tanh()
            if conditioned:
                evidence=match.float()*2-1
                features=features+F.pad(evidence,(len(raw[0])-evidence.shape[-1],0))
            logits=new.readout(torch.cat((features,q),dim=1))
            separate=losses(logits,present,labels)
            if step in SCHEDULE:
                stats[str(step)]={**score(canary,logits,present,labels),
                                  'presence_bce':float(separate[0].detach()),'payload_bce':float(separate[1].detach())}
            if step<SCHEDULE[-1]:
                sum(separate).backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.parameters())
                optimizer.step()
        trace[name]=stats
    return {'retained_bytes':api.STATE_BYTES,'retained_clock_bytes':1,'other_persistent_side_bits':0,
            'max_bytes_written_per_observation':api.RECORD_BYTES,'actual_max_dirty_bytes_per_observation':dirty,
            'fit_and_serialized_deployment_state_bitwise':True,'training_parameters_each_arm':original_parameters,
            'state_evidence':{'observability':ceiling(encoded,queries,present,payload),'before_to_view':pair_deltas(encoded)},
            'typed_match_pretraining_exact_views':int((match[:,0]==present).logical_and((~present)|((match[:,1:]==labels.bool()).all(dim=1))).sum()),
            'fit_traces':trace}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--report',type=Path,required=True); a=p.parse_args()
    torch.set_num_threads(1)
    assert digest(PROTOTYPE)==PIN
    api, canary=load(PROTOTYPE),load(CANARY)
    original=json.loads(ORIGINAL.read_bytes())
    stream,queries,present,payload=canary.generated_rows(api)
    labels=api.bits(payload)
    model,hidden,trace=train_writer(api,canary,stream,queries,present,payload,labels,original)
    report={'protocol':'kam-generated-retained-state-diagnosis-v1','scope':'Generated fit views from the original canary.',
            'original_source_hashes':{item.name:digest(item) for item in (PROTOTYPE,CANARY,ORIGINAL)},
            'dimensions':{'cases':len(stream)//len(VIEWS),'views':len(stream),'observations_per_view':stream.shape[1],
                          'retained_bytes':api.STATE_BYTES,'write_bytes_ceiling':api.RECORD_BYTES},
            'query_without_retained_state':ceiling(hidden[:,:0],queries,present,payload),
            'faithful_original_replay':trace,
            'frozen_original_state_readouts':frozen_readout(api,canary,model,hidden,queries,present,labels),
            'fixed_append_control':fit_fixed(api,canary,stream,queries,present,payload,labels,original['comparable_parameters'])}
    a.report.write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
