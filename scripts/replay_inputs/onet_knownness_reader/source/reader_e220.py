"""Score one E220 role and one registered frozen checkpoint after generated B8 admission."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path
import random
from time import monotonic

from common import HERE, HEX, checked, digest, key, plan, require, write
from geometry import build, mask, raw_equal
from legacy_runner import clear, guard, model_setup, peaks, runtime
from source_e220 import ROLE_NAMES, compose, verify_release


def source_receipt(path,pin,role,cfg):
    row=checked(path,pin)
    allowed=set(map(str,cfg['bucket_ceilings']))
    require(row['study']==cfg['study'] and row['role']==role and row['episodes']==cfg['cases_per_role']==96
            and row['candidates_per_episode']==cfg['candidates_per_case']==8 and row['query_views']==480
            and row['true_gpu_b8_batches']==sum(row['width_counts_in_b8_batches'].values())==960
            and set(row['width_counts_in_b8_batches'])<=allowed and
            all(type(v) is int and v>0 for v in row['width_counts_in_b8_batches'].values())
            and row['geometry_lock_sha256']==cfg['geometry_lock_sha256']
            and row['plan_sha256']==digest(HERE/'plan.json') and row['protocol_sha256']==digest(HERE/'PROTOCOL_E220.md')
            and row['checkpoint_selection_sha256']==cfg['model']['selection_sha256']
            and row['all_prompt_text_and_answer_ids_roundtrip'] and row['every_title_token_path_unique_within_episode']
            and row['source_constituent_role_only_opened'] and row['scorer_e219_opened'] is False
            and row['tokenizer_sha256']==cfg['stack_tokenizer_file_pins']['tokenizer.json'] and row['label_ids']==[362,426]
            and all(HEX.fullmatch(row[k]) for k in ('authorized_reader_e219_sha256','scorer_e219_sha256','model_wire_sha256')),
            'frozen role, model or carrier source metadata invalid')
    return row


def frozen_checkpoints(cfg):
    data=checked(HERE/'checkpoints.json',cfg['model']['checkpoint_roster_sha256'])
    require(digest(HERE/'selection.json')==data['selection_sha256']==cfg['model']['selection_sha256'] and
            set(data['models'])=={key(x) for x in cfg['checkpoints']},'checkpoint roster changed')
    return data['models']


def validate_wire(path,row,cfg):
    wire=checked(path,row['model_wire_sha256'])
    require(set(wire)=={'study','role','prompt_parts','deduplicated_canonical_title_ids','episodes'}
            and wire['study']==cfg['study'] and wire['role']==row['role'] and len(wire['episodes'])==96,
            'unregistered model-visible wire metadata')
    token_ids=wire['deduplicated_canonical_title_ids']
    parts=wire['prompt_parts']
    def legal(seq):
        return type(seq) is list and seq and all(type(i) is int and 0<=i<128000 for i in seq)
    require(set(parts)=={'start','sighting','repeat','options'} and parts['start'][0]==128000
            and legal(parts['start'][1:]) and all(legal(parts[k]) for k in ('sighting','repeat'))
            and len(parts['options'])==2 and all(legal(x) for x in parts['options']) and
            len(token_ids)==row['distinct_tokenized_titles'] and all(legal(v) for v in token_ids.values()),
            'pinned canonical or fixed instruction pieces malformed')
    by=Counter()
    queries=set()
    for case in wire['episodes']:
        codes=case['row_codes']
        require(set(case)=={'pair_id','row_codes','cues','width'} and HEX.fullmatch(case['pair_id'])
                and len(codes)==len(set(codes))==len({tuple(token_ids[c]) for c in codes})==8
                and len(case['cues'])==3 and case['width'] in cfg['bucket_ceilings'],
                'shown bank token paths or case geometry invalid')
        counts=[]
        max_width=0
        for cue in case['cues']:
            require(set(cue)=={'sighting','query_ids_by_count'} and legal(cue['sighting']),
                    'visible source cue payload is malformed')
            ids=cue['query_ids_by_count']
            require(set(ids) in ({'1'},{'1','2'}) and all(HEX.fullmatch(x) and x not in queries for x in ids.values())
                    and len(set(ids.values()))==len(ids),'ambiguous scope or repeated query identity')
            queries.update(ids.values())
            counts.append(len(ids))
            max_width=max(max_width,max(len(compose(parts,token_ids[c],cue['sighting'],m)[0]) for c in codes for m in (0,1)))
        require(sorted(counts)==[1,2,2] and max_width<=case['width'] and
                all(w<max_width for w in cfg['bucket_ceilings'] if w<case['width']),
                'query roster or minimum fixed case width changed')
        by[str(case['width'])]+=10
    require(len(queries)==480 and len({r['pair_id'] for r in wire['episodes']})==96
            and dict(by)==row['width_counts_in_b8_batches'],'wire scope differs from pre-admitted B8 census')
    return wire


def make_batch(torch,carrier,width,pad,device,exposure,label):
    require(len(carrier)==8 and exposure in (1,2),'only true B8 and the two declared mask modes')
    batch=build(torch,[{'context':ids,'target':[label]} for ids,_ in carrier],width,pad,device)
    live=batch.valid.clone()
    for i,(ids,(start,end)) in enumerate(carrier):
        offset=width-len(ids)
        require(0<start<end<len(ids)-1 and offset>=0,'repeat span covers another source field or final answer query')
        if exposure==1:
            live[i,offset+start:offset+end]=False
    require(bool(live[:,width-1].all()),'answer readout key lies inside the hidden span')
    return replace(batch,local_keys=live)


def score_batch(d,carrier,width,pad,labels,exposure,device='cuda',override=None):
    torch=d.torch
    b=make_batch(torch,carrier,width,pad,device,exposure,labels[0])
    z=d.logits(b,'local',override=override)[:,labels]
    require(z.shape==(8,2) and z.dtype==torch.bfloat16 and bool(torch.isfinite(z).all()),'BF16 answer score shape or dtype changed')
    return z


def synthetic(width,seed):
    r=random.Random(seed)
    rows=[]
    for j in range(8):
        n=width-1-j%7
        cue=[r.randrange(8,100) for _ in range(5)]
        start=22+j%4
        prefix=[r.randrange(8,100) for _ in range(start)]
        prefix[7:12]=cue
        rows.append((prefix+cue+[r.randrange(8,100) for _ in range(n-start-5)],(start,start+5)))
    return rows


def generated_canary(d,pad,label_ids,cfg,device):
    torch=d.torch
    w=min(cfg['bucket_ceilings'])
    carriers=synthetic(w,cfg['canary']['seed'])
    first=make_batch(torch,carriers,w,pad,device,1,label_ids[0])
    second=make_batch(torch,carriers,w,pad,device,2,label_ids[0])
    require(torch.equal(first.ids,second.ids) and torch.equal(first.positions,second.positions) and
            torch.equal(first.target_positions,second.target_positions) and torch.equal(first.valid,second.valid),
            'physical prompt or answer coordinates depend on exposure')
    first_mask=mask(torch,first.local_keys)
    second_mask=mask(torch,second.local_keys)
    for i,(ids,(a,b)) in enumerate(carriers):
        offset=w-len(ids)
        all_keys=[j>=offset for j in range(w)]
        excluded=[not(offset+a<=j<offset+b) for j in range(w)]
        require(first_mask[i,0].tolist()==[[all_keys[k] and excluded[k] and k<=q for k in range(w)] for q in range(w)]
                and second_mask[i,0].tolist()==[[all_keys[k] and k<=q for k in range(w)] for q in range(w)],
                'explicit Boolean causal tree differs from scalar reference')
    changed=first.ids.clone()
    hidden=second.local_keys & ~first.local_keys
    changed[hidden]=(changed[hidden]%31)+30
    require(torch.equal(changed!=first.ids,hidden),'generated repeat mutation accidentally unchanged or crossed fields')
    z1=score_batch(d,carriers,w,pad,label_ids,1,device=device)
    z2=score_batch(d,carriers,w,pad,label_ids,2,device=device)
    repeat=score_batch(d,carriers,w,pad,label_ids,1,device=device)
    masked_mutation=score_batch(d,carriers,w,pad,label_ids,1,device=device,override=changed)
    visible_mutation=score_batch(d,carriers,w,pad,label_ids,2,device=device,override=changed)
    require(raw_equal(torch,z1,repeat) and raw_equal(torch,z1,masked_mutation) and not raw_equal(torch,z2,visible_mutation),
            'generated repeat-mask mutation or positive exposure control failed')
    return {'actual_batched_rows':8,'bitwise_same_layout_repeat':True,'original_positions_and_token_carrier_match':True,
            'mask_scalar_truth':True,'exact_hidden_repeat_mutation':True,'visible_repeat_mutation_changes_some_score':True}


def measured(d,carriers,w,pad,labels,exposure):
    torch=d.torch
    torch.cuda.synchronize()
    begin=monotonic()
    values=score_batch(d,carriers,w,pad,labels,exposure).float().cpu().tolist()
    torch.cuda.synchronize()
    return values,monotonic()-begin


def run(args):
    import torch
    cfg=plan()
    start=monotonic()
    row=source_receipt(args.source,args.source_sha,args.role,cfg)
    pins=frozen_checkpoints(cfg)
    if args.role=='held':
        require(args.decision and args.decision_sha and row['calibration_release_sha256']==args.decision_sha,
                'held wire release not authenticated')
        verify_release(args.decision,args.decision_sha,cfg)
    else:
        require(args.decision is None and args.decision_sha is None and row['calibration_release_sha256'] is None,
                'calibration cannot take held release')
    fixture=checked(HERE/'cpu-generated-admission.json',args.fixture_sha)
    require(fixture['passed'] and fixture['all_three_adapter_paths_exact_hidden_mutation'],'CPU baseline geometry did not qualify')
    assignment=cfg['checkpoints'][args.arm]
    tag=key(assignment)
    args.work.mkdir(mode=0o700)
    env=runtime(torch,args.model_root,cfg,cfg)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    defaults=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    require(defaults is True,'historical default BF16 reduction policy changed')
    precision={'matmul_allow_tf32':False,'default_bf16_reduced_precision_reduction':defaults,'dtype':'BF16','attention':'SDPA'}
    timing=cfg['timing']
    d,pad,meta,load=model_setup(args.model_root,assignment,cfg,pins)
    try:
        controls=generated_canary(d,pad,row['label_ids'],cfg,'cuda')
        shape_times={}
        for w in sorted(map(int,row['width_counts_in_b8_batches'])):
            carriers=synthetic(w,cfg['canary']['seed']+w)
            for exposed in (1,2):
                measured(d,carriers,w,pad,row['label_ids'],exposed)
            recorded=[]
            for trial in range(timing['repeated_shapes']):
                guard(start,timing)
                _,elapsed=measured(d,carriers,w,pad,row['label_ids'],1+trial%2)
                recorded.append(elapsed)
            shape_times[str(w)]=recorded
        projected=monotonic()-start+timing['closure_s']+timing['headroom']*sum(
            row['width_counts_in_b8_batches'][w]*max(results) for w,results in shape_times.items())
        memory=max(peaks(torch).values())
        go=projected<=timing['max_projected_s'] and memory<=timing['allocator_cap_bytes']
        admitted=write(args.work/'generated-admission.json',{'study':cfg['study'],'role':args.role,'checkpoint':tag,'go':go,
                      'clock_projection_seconds':projected,'max_generated_reserved_or_allocated_bytes':memory,
                      'representative_synchronized_b8_times':shape_times,'role_wire_opened':False,'scope':controls,
                      'source_receipt_sha256':args.source_sha,'checkpoint_load_s':load},sync=True)
        if not go:
            write(args.work/'terminal.json',{'status':'generated-admission-stopped','study':cfg['study'],
                  'role':args.role,'checkpoint':tag,'admission_sha256':admitted,'role_wire_opened':False},sync=True)
            return
        wire=validate_wire(args.wire,row,cfg)
        results=[]
        states=wire['deduplicated_canonical_title_ids']
        for case in sorted(wire['episodes'],key=lambda x:(x['width'],x['pair_id'])):
            for cue in case['cues']:
                base=[[compose(wire['prompt_parts'], states[c], cue['sighting'], m) for c in case['row_codes']] for m in (0,1)]
                for q,entry in sorted(cue['query_ids_by_count'].items()):
                    guard(start,timing)
                    z=[]
                    for columns in base:
                        values,_=measured(d,columns,case['width'],pad,row['label_ids'],int(q))
                        z.append(values)
                    require(max(peaks(torch).values())<=timing['allocator_cap_bytes'],'real scoring went outside allocator cap')
                    results.append({'pair_id':case['pair_id'],'query_id':entry,'columns_in_source_slot_order':z})
        require(len(results)==480 and len({z['query_id'] for z in results})==480,'score denominator incomplete')
        prediction=write(args.work/'private-predictions.json',{'study':cfg['study'],'role':args.role,'checkpoint':tag,
             'adapter_sha256':meta['adapter_sha256'],'source_receipt_sha256':args.source_sha,'wire_sha256':row['model_wire_sha256'],
             'scores':sorted(results,key=lambda r:r['query_id'])},sync=True)
        guard(start,timing)
        write(args.work/'terminal.json',{'status':'complete','study':cfg['study'],'role':args.role,'checkpoint':tag,
             'plan_sha256':digest(HERE/'plan.json'),'protocol_sha256':digest(HERE/'PROTOCOL_E220.md'),
             'source_receipt_sha256':args.source_sha,'wire_sha256':row['model_wire_sha256'],'admission_sha256':admitted,
             'predictions_sha256':prediction,'calibration_release_sha256':args.decision_sha,'scorer_opened':False,
             'actual_b8_prompts':960,'model_output_reuse':False,'precision':precision,'elapsed_s':monotonic()-start,'runtime':env,'peak':peaks(torch)},sync=True)
    finally:
        d.stack.close()
        del d
        clear(torch)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',required=True,choices=ROLE_NAMES)
    p.add_argument('--arm',required=True,type=int,choices=range(7))
    for name in ('source','wire','model-root','work'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--source-sha',required=True)
    p.add_argument('--fixture-sha',required=True)
    p.add_argument('--decision',type=Path)
    p.add_argument('--decision-sha')
    run(p.parse_args())
