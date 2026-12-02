"""Score one E197 wire after model, shape, and elapsed-time guards."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from math import ceil
from pathlib import Path
from statistics import median
from time import monotonic

import numpy as np

from common import HERE, HEX, bucket_for, checked, digest, key, plan, require, write
from geometry import build, mask, raw_equal
from legacy_runner import Budget, clear, guard, model_setup, peaks, runtime
from prepare_source import verify_dev_gate


def roster(n):
    return [(i,q,v) for i in range(n) for q in range(2) for v in range(2)]


def source_receipt(path,pin,role,cfg):
    src=checked(path,pin)
    n=cfg['source_roles'][role]
    qual=src['input_qualification']
    require(src['study']==cfg['study'] and src['role']==role and src['rows']==n and src['presentations']==4*n
            and src['plan_sha256']==digest(HERE/'plan.json') and src['protocol_sha256']==digest(HERE/'PROTOCOL.md')
            and src['source_corpus_commitment_sha256']==cfg['source_corpus_commitment_sha256']
            and src['only_authorized_role_parsed_or_digested'] and src['scorer_wire_separate']
            and qual['groups']==6 and qual['typed_oracle_source_value_crosschecks']==3*n
            and qual['complete_distractor_matching'] and qual['all_layout_factors_orthogonally_balanced']
            and HEX.fullmatch(src['wire_sha256']) and HEX.fullmatch(src['scorer_sha256']),
            'frozen E197 role source receipt did not verify')
    buckets=src['width_buckets']
    require(buckets and set(buckets)<=set(map(str,cfg['bucket_ceilings']))
            and all(type(n) is int and n>0 for n in buckets.values())
            and sum(buckets.values())==src['presentations'],'authorized shape census differs')
    require(len(src['label_ids'])==4 and len(set(src['label_ids']))==4
            and all(type(x) is int and 0<=x<128256 for x in src['label_ids']),
            'registered one-token choices changed')
    return src


def validate_arguments(args,cfg):
    src=source_receipt(args.source,args.source_sha,args.role,cfg)
    roster_meta=checked(HERE/'checkpoints.json',cfg['model']['checkpoint_roster_sha256'])
    require(roster_meta['selection_sha256']==cfg['model']['selection_sha256']
            and digest(HERE/'selection.json')==roster_meta['selection_sha256']
            and set(roster_meta['models'])=={key(a) for a in cfg['checkpoints']},
            'registered seven checkpoint roster or selection changed')
    if args.role=='held':
        verify_dev_gate(args.dev_decision,args.dev_sha,cfg)
        require(src['dev_decision_sha256']==args.dev_sha,'held wire used a different development decision')
    else:
        require(args.dev_decision is None and args.dev_sha is None and src['dev_decision_sha256'] is None,
                'development does not use a release decision')
    return src,roster_meta['models'],cfg['checkpoints'] if args.role=='held' else cfg['checkpoints'][:1]


def validate_wire(path,src,cfg):
    data=checked(path,src['wire_sha256'])
    rows=data['rows']
    require(set(data)=={'study','role','label_ids','rows'}
            and data['study']==cfg['study'] and data['role']==src['role'] and data['label_ids']==src['label_ids']
            and [(r['id'],r['cutoff'],r['mirror']) for r in rows]==roster(src['rows']),
            'wrong wire envelope, label vocabulary or role roster')
    bins=defaultdict(list)
    for row in rows:
        ctx=row['context']
        require(set(row)=={'id','cutoff','mirror','context'} and isinstance(ctx,list)
                and ctx and all(type(t) is int and 0<=t<128256 for t in ctx),
                'token wire contains unexpected metadata or token IDs')
        bins[bucket_for(len(ctx),cfg)].append(row)
    require({str(w):len(rs) for w,rs in bins.items()}==src['width_buckets'],
            'token wire differs from authorized shape census')
    return bins


def synthetic(batch,width,seed):
    rng=np.random.default_rng(seed)
    return [{'context':rng.integers(127,4096,size=width-i%5).tolist()} for i in range(batch)]


def pack(torch,rows,width,pad,device,labels):
    return build(torch,[{'context':r['context'],'target':[labels[0]]} for r in rows],width,pad,device)


def scalar_truth(torch,b,rows,width,pad):
    matrix=mask(torch,b.valid)
    for i,row in enumerate(rows):
        c=row['context']
        left=width-len(c)
        require(b.ids[i].tolist()==[pad]*left+c and b.target_rows[i].item()==i
                and b.target_positions[i].item()==width-1
                and b.positions[i].tolist()==[0]*left+list(range(len(c)))
                and b.valid[i].tolist()==[False]*left+[True]*len(c),
                'left padding, native positions or answer-token carrier differs')
        want=[[left<=k<=q for k in range(width)] for q in range(width)]
        require(matrix[i,0].tolist()==want,'generated scalar causal predicate differs')
    return True


def logits(d,b,labels,override=None,stock=True):
    values=d.logits(b,'full',override,stock=stock)[:,labels]
    require(values.dtype==d.torch.bfloat16 and bool(d.torch.isfinite(values).all()),
            'label logits are not finite BF16')
    return values


def canary(d,pad,labels,cfg):
    torch=d.torch
    width=64
    generated=synthetic(4,width,cfg['canary']['seed'])
    b=pack(torch,generated,width,pad,'cuda',labels)
    exact_geometry=scalar_truth(torch,b,generated,width,pad)
    standard=logits(d,b,labels)
    explicit=logits(d,b,labels,stock=False)
    max_error=float((standard.float()-explicit.float()).abs().max())
    require(torch.equal(standard==standard.max(1,keepdim=True).values,explicit==explicit.max(1,keepdim=True).values)
            and max_error<=.125,'generated stock and explicit full rank or tie disagree')
    earlier=replace(b,target_positions=b.target_positions-3)
    mutated=b.ids.clone()
    mutated[:,-1]+=500
    changed_last=b.ids.clone()
    changed_last[:,-5]+=700
    initial=logits(d,earlier,labels)
    require(raw_equal(torch,initial,logits(d,earlier,labels,mutated))
            and not raw_equal(torch,initial,logits(d,earlier,labels,changed_last)),
            'stock generated causality or unmasked positive control failed')
    return {'left_padding_positions_exact':exact_geometry,'stock_explicit_top_set_exact':True,
            'max_stock_explicit_bf16_label_error':max_error,'future_causal_bits_exact':True,
            'causal_earlier_token_positive_control':True}


def measured(d,rows,width,pad,labels):
    torch=d.torch
    torch.cuda.synchronize()
    start=monotonic()
    b=pack(torch,rows,width,pad,'cuda',labels)
    values=logits(d,b,labels).float().cpu().tolist()
    torch.cuda.synchronize()
    return values,monotonic()-start


def summary(lts):
    return {'batches':len(lts),'sum_seconds':sum(lts),'mean_seconds':sum(lts)/len(lts),
            'median_seconds':median(lts),'max_seconds':max(lts)}


def profile(d,pad,labels,src,cfg,start):
    out={}
    for width in sorted(map(int,src['width_buckets'])):
        generated=synthetic(cfg['batch'],width,cfg['canary']['seed']+width)
        times=[]
        for i in range(1+cfg['timing']['repeated_shapes']):
            guard(start,cfg['timing'])
            _,timing=measured(d,generated,width,pad,labels)
            if i:
                times.append(timing)
        out[str(width)]=times
    return out


def gpu(args):
    import torch
    start=monotonic()
    cfg=plan()
    src,pins,assignments=validate_arguments(args,cfg)
    labels=src['label_ids']
    limits=cfg['timing']
    args.work.mkdir(mode=0o700)
    rt=runtime(torch,args.model_root,cfg,cfg)
    preflight={}
    for assignment in assignments:
        guard(start,limits)
        desc=key(assignment)
        d,pad,_,load=model_setup(args.model_root,assignment,cfg,pins)
        geometry=canary(d,pad,labels,cfg)
        widths=profile(d,pad,labels,src,cfg,start)
        memory=peaks(torch)
        d.stack.close()
        del d
        unload=clear(torch)
        preflight[desc]={'canary':geometry,'warmed_width_seconds':widths,'peak':memory,
                         'load_seconds':load,'unload_seconds':unload}
    batches={width:ceil(n/cfg['batch']) for width,n in src['width_buckets'].items()}
    estimate=sum(p['load_seconds']+p['unload_seconds']+
                 sum(batches[w]*max(points) for w,points in p['warmed_width_seconds'].items())
                 for p in preflight.values())
    projected=monotonic()-start+limits['headroom']*estimate+limits['closure_s']
    peak=max(max(p['peak'].values()) for p in preflight.values())
    ok=projected<=limits['max_projected_s'] and peak<=limits['allocator_cap_bytes']
    admission=write(args.work/'generated-admission.json',{'study':cfg['study'],'role':args.role,
                    'go':ok,'projected_all_in_seconds':projected,'peak_bytes':peak,'role_wire_opened':False,
                    'source_receipt_sha256':args.source_sha,'checkpoints':preflight},sync=True)
    if not ok:
        write(args.work/'terminal.json',{'status':'generated-admission-stop','role':args.role,
              'admission_sha256':admission,'role_wire_opened':False},sync=True)
        raise SystemExit('E197 generated admission stopped before native wire access.')
    bins=validate_wire(args.wire,src,cfg)
    output={}
    timings={}
    for assignment in assignments:
        guard(start,limits)
        desc=key(assignment)
        d,pad,meta,load=model_setup(args.model_root,assignment,cfg,pins)
        out=[]
        latencies={}
        for width,rows in sorted(bins.items()):
            bucket_times=[]
            for i in range(0,len(rows),cfg['batch']):
                guard(start,limits)
                sub=rows[i:i+cfg['batch']]
                raw,elapsed=measured(d,sub,width,pad,labels)
                bucket_times.append(elapsed)
                out.extend({'id':r['id'],'cutoff':r['cutoff'],'mirror':r['mirror'],'label_logits':z}
                           for r,z in zip(sub,raw,strict=True))
                require(max(peaks(torch).values())<=limits['allocator_cap_bytes'],'native scoring exceeded peak allocation cap')
            latencies[str(width)]=summary(bucket_times)
        out.sort(key=lambda r:(r['id'],r['cutoff'],r['mirror']))
        require([(r['id'],r['cutoff'],r['mirror']) for r in out]==roster(src['rows']),
                'checkpoint did not score each registered view once')
        output[desc]=write(args.work/f'private-{desc}.json',{'study':cfg['study'],'role':args.role,
                           'checkpoint':desc,'adapter_sha256':meta['adapter_sha256'],'wire_sha256':src['wire_sha256'],
                           'source_receipt_sha256':args.source_sha,'scores':out},sync=True)
        peak=peaks(torch)
        d.stack.close()
        del d
        unload=clear(torch)
        timings[desc]={'observed_by_width':latencies,'peak':peak,'load_seconds':load,'unload_seconds':unload}
    guard(start,limits)
    seal=write(args.work/'score-seal.json',{'study':cfg['study'],'role':args.role,'plan_sha256':digest(HERE/'plan.json'),
               'protocol_sha256':digest(HERE/'PROTOCOL.md'),'source_receipt_sha256':args.source_sha,
               'dev_decision_sha256':args.dev_sha,'model_scoring_complete':True,'role_wire_opened_after_generated_admission':True,
               'labels_consumed_by_runner':False,'runtime':rt,'timing_scope':'synchronized native decoder and label projection, tensor preparation and CPU logit copy',
               'scoring_wall_seconds':monotonic()-start,'observed_timings':timings,'admission_sha256':admission,'scores':output},sync=True)
    write(args.work/'terminal.json',{'status':'sealed-complete','role':args.role,'score_seal_sha256':seal},sync=True)
    print('E197 sealed role scores',args.role,seal,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--role',required=True,choices=('dev','held'))
    for k in ('model-root','work','wire','source'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--source-sha',required=True)
    parser.add_argument('--dev-decision',type=Path)
    parser.add_argument('--dev-sha')
    args=parser.parse_args()
    try:
        gpu(args)
    except Budget:
        if args.work.is_dir() and not (args.work/'terminal.json').exists():
            write(args.work/'terminal.json',{'status':'application-budget-stop','role':args.role},sync=True)
        raise SystemExit('E197 application time guard stopped before complete scoring.')
