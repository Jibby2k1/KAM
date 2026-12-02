"""E191 causal fixed-view label logits. The runner never consumes scorer data."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from common import HERE, checked, digest, key, plan, read, require, write
from geometry import build, mask, raw_equal
from legacy_runner import Budget, clear, guard, model_setup, peaks, runtime
from prepare_source import verify_dev_gate

MODES={'full':'full','anchor-window':'local'}


def synthetic(rows,width,seed):
    rng=np.random.default_rng(seed)
    wire=[]
    for j in range(rows):
        length=width-j%5
        tokens=rng.integers(42,500,size=length).tolist()
        keep=sorted(set(range(2,length,7))|set(range(max(length-20,0),length)))
        wire.append({'id':j,'view':0,'context':tokens,'keep':keep})
    return wire


def prepare_batch(torch,rows,width,pad,device,labels):
    base=build(torch,[{'context':r['context'],'target':[labels[0]]} for r in rows],width,pad,device)
    chosen=torch.zeros_like(base.valid)
    for j,row in enumerate(rows):
        left=width-len(row['context'])
        chosen[j,left+torch.tensor(row['keep'],dtype=torch.long,device=device)]=True
    require(bool((chosen<=base.valid).all()) and bool(chosen[:,-1].all()),'retained keys include padding or omit query')
    return replace(base,local_keys=chosen)


def scalar_geometry(torch,batch,rows,width):
    for i,row in enumerate(rows):
        at=width-len(row['context'])
        require(batch.ids[i,at:].tolist()==row['context'] and batch.positions[i,at:].tolist()==list(range(len(row['context'])))
                and batch.target_positions[i].item()==width-1 and batch.target_rows[i].item()==i, 'carrier positions or scoring index changed')
        for path in ('full','anchor-window'):
            true_positions=set(range(at,width)) if path=='full' else {at+p for p in row['keep']}
            tensor=batch.valid if path=='full' else batch.local_keys
            valid=[k in true_positions for k in range(width)]
            want=[[value and k<=q for k,value in enumerate(valid)] for q in range(width)]
            show=mask(torch,tensor)
            require(show.is_contiguous() and show.dtype==torch.bool and show[i,0].tolist()==want, 'explicit causal key truth table differs')
    return True


def label_columns(dec,batch,labels,mode,override=None,stock=False):
    result=dec.logits(batch,MODES[mode],override,stock=stock)
    require(result.dtype==dec.torch.bfloat16 and bool(dec.torch.isfinite(result).all()),'projection must be finite BF16')
    return result[:,labels].float()


def canary(dec,pad,labels,cfg):
    torch=dec.torch; width=64
    rows=synthetic(4,width,cfg['canary']['seed'])
    batch=prepare_batch(torch,rows,width,pad,'cuda',labels)
    scalar=scalar_geometry(torch,batch,rows,width)
    full=label_columns(dec,batch,labels,'full'); stock=label_columns(dec,batch,labels,'full',stock=True)
    delta=float((full-stock).abs().max())
    require(torch.equal(torch.sign(full[:,0]-full[:,1]),torch.sign(stock[:,0]-stock[:,1]))
            and delta<=cfg['canary']['full_stock_max_label_logit_error'],'stock vs explicit full exact choice/tie or label logits differ')
    hidden=batch.valid & ~batch.local_keys
    ids=batch.ids.clone();ids[hidden]=(ids[hidden]%47)+600
    require(bool(hidden.any()) and torch.equal(ids!=batch.ids,hidden),'generated background mutation differs')
    local=dec.logits(batch,'local'); changed=dec.logits(batch,'local',ids)
    full_a=dec.logits(batch,'full'); full_b=dec.logits(batch,'full',ids)
    require(bool(torch.isfinite(local).all() and torch.isfinite(changed).all())
            and raw_equal(torch,local,changed) and not raw_equal(torch,full_a,full_b), 'masked identity leaked or positive control absent')
    future=batch.ids.clone(); future[:,-1]+=503
    prior=replace(batch,target_positions=batch.target_positions-3)
    for mode in MODES.values():
        require(raw_equal(torch,dec.logits(prior,mode),dec.logits(prior,mode,future)),'later token reached earlier causal query')
    return {'scalar_truth_table_exact':scalar,'full_stock_choice_tie_exact':True,'max_stock_label_logit_difference':delta,
            'masked_id_bitwise_invariant':True,'unmasked_positive':True,'future_causal_bitwise_invariant':True}


def profile(dec,pad,labels,width,limits):
    rows=synthetic(8,width,913949)
    torch=dec.torch; out={mode:[] for mode in MODES}
    for j in range(1+limits['repeated_shapes']):
        for mode in (MODES if j%2==0 else reversed(MODES)):
            torch.cuda.synchronize(); start=monotonic()
            b=prepare_batch(torch,rows,width,pad,'cuda',labels)
            _=label_columns(dec,b,labels,mode)
            torch.cuda.synchronize()
            if j>0: out[mode].append(monotonic()-start)
    return out


def validate_inputs(args,cfg):
    role=args.role; src=checked(args.source,args.source_sha)
    require(src['study']==cfg['study'] and src['role']==role and src['native_role']==cfg['source_native_roles'][role]
            and src['rows']==cfg['source_roles'][role] and src['presentations']==2*src['rows']
            and src['source_pin']==cfg['source_qualification_sha256'] and src['plan_sha256']==digest(HERE/'plan.json')
            and src['protocol_sha256']==digest(HERE/'PROTOCOL.md') and src['fixture']['annotated_passage_identical'], 'source role or locked format changed')
    if role=='held':
        verify_dev_gate(args.dev_decision,args.dev_sha,cfg)
        require(src['dev_decision_sha256']==args.dev_sha,'held source prepared against a different dev decision')
    else:
        require(args.dev_decision is None and args.dev_sha is None and src['dev_decision_sha256'] is None
                and src['limited_read']['held_role_parsed_or_digested'] is False,'dev may access only its authorized role')
    require(digest(HERE/'selection.json')==cfg['model']['selection_sha256'] and digest(HERE/'checkpoints.json')==cfg['model']['checkpoint_roster_sha256'], 'frozen model roster differs')
    pins=read(HERE/'checkpoints.json')['models']
    assignments=cfg['checkpoints'][:1] if role=='dev' else cfg['checkpoints']
    require(key(assignments[0])=='0-untouched-pretrained' and len(assignments)==(1 if role=='dev' else 7), 'dev/held checkpoints differ')
    return src,pins,assignments


def validate_wire(path,src,cfg):
    payload=checked(path,src['wire_sha256'])
    require(payload['study']==cfg['study'] and payload['role']==src['role'] and payload['label_ids']==src['label_ids']
            and len(payload['rows'])==src['presentations'],'blinded wire role/layout differs')
    bins={}
    for j,row in enumerate(payload['rows']):
        n=len(row['context']); keep=row['keep']; widths=cfg['bucket_ceilings']
        require(set(row)=={'id','view','context','keep'} and j//2==row['id'] and j%2==row['view'] and 0<n<=widths[-1]
                and all(type(v) is int and 0<=v<128256 for v in row['context'])
                and keep==sorted(set(keep)) and all(type(v) is int and 0<=v<n for v in keep) and n-1 in keep,'blinded row shape or label-free wire differs')
        ceiling=widths[bisect_left(widths,n)];bins.setdefault(ceiling,[]).append(row)
    require(Counter({str(k):len(r) for k,r in bins.items()})==Counter(src['width_buckets']),'serialized width census differs')
    return bins


def main(args):
    import torch
    cfg=plan();src,pins,assignments=validate_inputs(args,cfg); labels=src['label_ids'];limits=cfg['timing']
    started=monotonic()
    args.work.mkdir(mode=0o700)
    terminal=args.work/'terminal.json'
    rt=runtime(torch,args.model_root,cfg,cfg)
    observed={}
    # Generated work for every assigned checkpoint precedes opening the role wire.
    try:
        for assignment in assignments:
            guard(started,limits)
            tag=key(assignment);d,pad,_,load=model_setup(args.model_root,assignment,cfg,pins)
            outcome=canary(d,pad,labels,cfg)
            by_mode=profile(d,pad,labels,src['max_ceiling'],limits)
            use=peaks(torch);d.stack.close();del d
            close=clear(torch)
            observed[tag]={'canary':outcome,'max_width_seconds':by_mode,'load_seconds':load,'unload_seconds':close,'peaks':use}
        seen=monotonic()-started
        batches=sum((count+cfg['batch']-1)//cfg['batch'] for count in src['width_buckets'].values())
        projected=seen+limits['headroom']*sum(x['load_seconds']+x['unload_seconds']+batches*sum(max(v) for v in x['max_width_seconds'].values()) for x in observed.values())+limits['closure_s']
        peak=max(max(x['peaks'].values()) for x in observed.values())
        ok=projected<=limits['max_projected_s'] and peak<=limits['allocator_cap_bytes']
        admission=write(args.work/'generated-admission.json',{'go':ok,'role':args.role,'projected_all_in_seconds':projected,
                        'peak_bytes':peak,'role_wire_opened':False,'checkpoints':observed},sync=True)
        if not ok:
            write(terminal,{'status':'generated-admission-stop','role':args.role,'admission_sha256':admission,'role_wire_opened':False},sync=True)
            return
    except Budget:
        write(terminal,{'status':'generated-budget-stop','role':args.role,'role_wire_opened':False},sync=True)
        return
    bins=validate_wire(args.wire,src,cfg)
    scores={}
    for i,assignment in enumerate(assignments):
        guard(started,limits)
        tag=key(assignment); d,pad,meta,_=model_setup(args.model_root,assignment,cfg,pins)
        values={mode:[] for mode in MODES}; time={mode:0. for mode in MODES}; j=0
        for width in sorted(bins):
            rows=bins[width]
            for start in range(0,len(rows),cfg['batch']):
                guard(started,limits)
                sub=rows[start:start+cfg['batch']]
                for mode in (MODES if (i+j)%2==0 else reversed(MODES)):
                    torch.cuda.synchronize(); t=monotonic()
                    b=prepare_batch(torch,sub,width,pad,'cuda',labels)
                    logits=label_columns(d,b,labels,mode).tolist()
                    torch.cuda.synchronize();time[mode]+=monotonic()-t
                    values[mode].extend({'id':row['id'],'view':row['view'],'label_logits':log} for row,log in zip(sub,logits,strict=True))
                j+=1
                require(max(peaks(torch).values())<=limits['allocator_cap_bytes'],'role device memory cap missed')
        roster=[(x,y) for x in range(src['rows']) for y in (0,1)]
        for entries in values.values():
            entries.sort(key=lambda s:(s['id'],s['view']))
            require([(r['id'],r['view']) for r in entries]==roster,'a labeled score row was lost or doubled')
        scores[tag]=write(args.work/f'private-{tag}.json',{'tag':tag,'role':args.role,'adapter_sha256':meta['adapter_sha256'],
                               'role_wire_sha256':src['wire_sha256'],'by_mode':values,'synchronized_seconds':time,'peak':peaks(torch)},sync=True)
        d.stack.close();del d;clear(torch)
    sealed=write(args.work/'score-seal.json',{'study':cfg['study'],'role':args.role,'model_scoring_complete':True,
                    'role_wire_opened_after_generated_admission':True,'labels_consumed_by_runner':False,'runtime':rt,
                    'plan_sha256':digest(HERE/'plan.json'),'protocol_sha256':digest(HERE/'PROTOCOL.md'),
                    'source_receipt_sha256':args.source_sha,'admission_sha256':admission,'scores':scores},sync=True)
    write(terminal,{'status':'sealed-complete','role':args.role,'score_seal_sha256':sealed},sync=True)
    print('E191 sealed role scores',args.role,sealed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('--role',required=True,choices=('dev','held'))
    for name in ('model-root','work','wire','source'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--source-sha',required=True);parser.add_argument('--dev-decision',type=Path);parser.add_argument('--dev-sha')
    main(parser.parse_args())
