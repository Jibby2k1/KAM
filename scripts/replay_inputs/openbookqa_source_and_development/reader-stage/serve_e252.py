"""E252 fixed B8 option-letter scoring with blind role and resource gates."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np

from common import key
from geometry import build, raw_equal
from legacy_runner import Budget,clear,guard,model_setup,peaks,runtime
from roles import KEY,alock,bucket,layout,passing
from transport import file_digest,record,require,verified


HERE=Path(__file__).resolve().parent


def checkpoints(lock):
    cfg=verified(HERE/'plan.json',lock['inherited_plan_sha256'])
    m=verified(HERE/'checkpoints.json',lock['checkpoint_roster_sha256'])
    require(len(cfg['checkpoints'])==7 and tuple(cfg['checkpoints'][0])==(0,'untouched','pretrained') and
            set(m['models'])=={key(v) for v in cfg['checkpoints']} and file_digest(HERE/'selection.json')==cfg['model']['selection_sha256'],
            'Wrong locked E233 checkpoint order or base')
    return cfg,m['models']


def auth_role(a,lock,master):
    if a.role=='held':
        passing(a.dev_decision,a.dev_sha256,lock,a.lock_sha256)
    else:
        require(a.dev_decision is None and a.dev_sha256 is None,'No held credentials belong in development')
    sr=verified(a.role_receipt,a.role_sha256)
    wanted=master['source_roles'][KEY[a.role]]
    shapes=sr['shapes']; rows=lock['expected_rows'][a.role]
    require(sr['study']==lock['study'] and sr['role']==a.role and sr['status']=='reader-only-fixed-role-materialized' and
            sr['source_safe_sha256']==lock['source_safe_sha256'] and sr['reader_lock_sha256']==a.lock_sha256 and
            sr['private_input_sha256']==wanted['private_input_sha256'] and sr['role_rows']==rows and
            sr['dev_decision_sha256']==a.dev_sha256 and not sr['truth_opened'] and sr['batch']==lock['batch']==8 and
            set(sr['option_label_token_ids'])=={'A','B','C','D'} and
            len(set(sr['option_label_token_ids'].values()))==4,
            'Role source, four conditioned option tokens or release differs')
    require([v['width'] for v in shapes]==sorted({v['width'] for v in shapes}) and
            all(v['width'] in lock['widths'] and v['rows']>0 and v['b8_batches']==(v['rows']+7)//8 and
                v['fill_duplicates']==(-v['rows'])%8 for v in shapes) and sum(v['rows'] for v in shapes)==rows,
            'Signed role batch census is invalid')
    return sr


def wire_exact(path,sr,lock):
    x=verified(path,sr['wire_sha256'])
    require(set(x)=={'study','role','rows'} and x['study']==sr['study'] and x['role']==sr['role'] and len(x['rows'])==sr['role_rows'],
            'Wrong frozen blinded wire')
    rows=x['rows']; bins=defaultdict(list)
    for i,r in enumerate(rows):
        require(set(r)=={'code','context','display_labels'} and type(r['code']) is str and len(r['code'])==64 and
                len(r['display_labels'])==4 and set(r['display_labels'])=={'A','B','C','D'} and
                all(type(x) is int and 0<=x<128256 for x in r['context']),
                'Blind reader row has incompatible structure')
        bins[bucket(len(r['context']),lock)].append((i,r))
    order=sha256(json.dumps([[r['code'],r['display_labels']] for r in rows],separators=(',',':')).encode()).hexdigest()
    require(order==sr['source_order_sha256'] and len({r['code'] for r in rows})==len(rows) and layout(rows,lock)==sr['shapes'],
            'Row/choice order or fixed B8 counts differ from sealed source')
    return rows,bins


def synthetic(width,seed):
    rng=np.random.default_rng(seed)
    return [{'code':str(i),'context':rng.integers(29,130,size=width-i%5).tolist(),
             'display_labels':list('ABCD')} for i in range(8)]


def batch_input(torch,rows,width,pad,device,candidate):
    require(1<=len(rows)<=8,'Physical E252 B8 batch changed')
    inp=rows+[rows[0]]*(8-len(rows))
    batch=build(torch,[{'context':r['context'],'target':[candidate]} for r in inp],width,pad,device)
    require(tuple(batch.ids.shape)==(8,width) and bool((batch.target_positions==width-1).all()) and
            bool(batch.valid[:,-1].all()),'Scored query moved from the last valid slot')
    return batch


def columns(dec,batch,options,stock=True,dense=False,override=None):
    z=dec.logits(batch,'full',override=override,stock=stock,dense=dense)
    value=z[:,options]
    require(value.dtype==dec.torch.bfloat16 and bool(dec.torch.isfinite(value).all()),'Nonfinite or wrong-dtype option columns')
    return value


def option_order(z):
    return (z==z.max(dim=1,keepdim=True).values,z.argmax(dim=1))


def parity(dec,pad,tokens,cfg,lock,width,device):
    torch=dec.torch
    choices=[tokens[k] for k in 'ABCD']
    sample=synthetic(width,lock['generated_seed']+width)
    b=batch_input(torch,sample,width,pad,device,choices[0])
    for i,r in enumerate(sample):
        n=len(r['context'])
        require(b.ids[i,-n:].tolist()==r['context'] and b.positions[i,-n:].tolist()==list(range(n)) and
                b.valid[i].tolist()==[False]*(width-n)+[True]*n,'Pinned carrier or position changed')
    native=columns(dec,b,choices)
    alternatives=(columns(dec,b,choices,dense=True),columns(dec,b,choices,stock=False))
    shifts=[]
    for one in alternatives:
        require(all(torch.equal(x,y) for x,y in zip(option_order(native),option_order(one),strict=True)),
                'Generated primary choice or exact tie set differs under an alternate reference')
        d=float((native.float()-one.float()).abs().max()); shifts.append(d)
        require(d<=lock['canary_max_option_logit_difference'],'Generated alternative option discrepancy exceeded tolerance')
    future=b.ids.clone()
    future[:,-1]=(future[:,-1]%47)+229
    early=replace(b,target_positions=b.target_positions-3)
    left=columns(dec,early,choices)
    require(raw_equal(torch,left,columns(dec,early,choices,override=future)) and
            not raw_equal(torch,native,columns(dec,b,choices,override=future)),
            'Generated causal isolation or visible mutation positive control missed')
    return {'same_question_gather_vs_dense_choice_and_ties':True,
            'same_question_stock_vs_explicit_choice_and_ties':True,'dense_head_max_option_logit_diff':shifts[0],
            'explicit_mask_max_option_logit_diff':shifts[1],'future_token_isolation_bits_exact':True,
            'visible_token_change_positive':True,'left_padding_and_score_position_exact':True}


def measure(dec,rows,width,pad,optionmap):
    torch=dec.torch
    ids=sorted(optionmap.items())
    values=[v for _,v in ids]
    torch.cuda.synchronize(); at=monotonic()
    b=batch_input(torch,rows,width,pad,'cuda',values[0])
    raw=columns(dec,b,values)
    raw_cpu=raw.cpu()
    torch.cuda.synchronize()
    elapsed=monotonic()-at
    require(elapsed>0,'Invalid synchronized B8 timing')
    return raw_cpu,elapsed


def generated(dec,pad,sr,lock,cfg,start):
    lim=lock['gpu_limits']; sections={}; work=0.
    for x in sr['shapes']:
        width=x['width']
        guard(start,lim)
        checks=parity(dec,pad,sr['option_label_token_ids'],cfg,lock,width,'cuda')
        rows=synthetic(width,lock['generated_seed']+11*width)
        baseline,_=measure(dec,rows,width,pad,sr['option_label_token_ids'])
        times=[]
        for _ in range(lim['warm_repeats']):
            same,t=measure(dec,rows,width,pad,sr['option_label_token_ids'])
            require(raw_equal(dec.torch,baseline,same),'Same-width B8 raw generated score changed')
            times.append(t)
        order=[5,1,7,3,4,2,6,0]
        perm,_=measure(dec,[rows[j] for j in order],width,pad,sr['option_label_token_ids'])
        require(raw_equal(dec.torch,baseline[order],perm),'B8 batch row permutation changed raw scores')
        sec=max(times)
        sections[str(width)]={**x,'repeat_times_s':times,'worst_repeated_s':sec,'same_shape_repeat_exact':True,
              'permutation_exact':True,'numeric_canary':checks}
        work+=(x['b8_batches']+lim['native_repeats_per_width'])*sec
    alloc=peaks(dec.torch)
    elapsed=monotonic()-start
    proj=elapsed+lim['headroom']*work+lim['closure_s']
    return {'admitted':0<proj<=lim['projection_cap_s'] and 0<max(alloc.values())<=lim['peak_bytes'],
            'native_wire_opened':False,'widths':sections,'peak':alloc,
            'projected_all_in_s':proj,'admission_elapsed_s':elapsed,'summed_native_worst_b8_s':work}


def actual(dec,pad,rows,bins,sr,lock,start):
    lim=lock['gpu_limits']; outputs={}; times={}
    options=sr['option_label_token_ids']; canonical=sorted(options)
    for w,records in sorted(bins.items()):
        measured=[]
        for i in range(0,len(records),8):
            guard(start,lim)
            block=records[i:i+8]; single=[row for _,row in block]
            raw,dt=measure(dec,single,w,pad,options)
            if i==0:
                for _ in range(lim['native_repeats_per_width']):
                    reread,_=measure(dec,single,w,pad,options)
                    require(raw_equal(dec.torch,raw,reread),'Native same-width B8 replay changed')
            for (j,entry),a in zip(block,raw.tolist()[:len(block)],strict=True):
                require(j not in outputs,'B8 duplicate native order')
                outputs[j]={'code':entry['code'],'display_labels':entry['display_labels'],
                            'label_logits':[a[canonical.index(s)] for s in entry['display_labels']]}
            measured.append(dt)
            require(max(peaks(dec.torch).values())<=lim['peak_bytes'],'Physical native allocator exceeded its fixed ceiling')
        times[str(w)]={'batch_s':measured,'batches':len(measured),'input_rows':len(records),
                       'first_batch_bitwise_repeats':lim['native_repeats_per_width']}
    require(set(outputs)==set(range(len(rows))),'Native answers missing from fixed order')
    return [outputs[i] for i in range(len(rows))],times


def main(a):
    import torch

    start=monotonic()
    lock,master,_=alock(a.lock_sha256)
    sr=auth_role(a,lock,master)
    cfg,models=checkpoints(lock)
    require(0<=a.checkpoint<len(cfg['checkpoints']) and (a.role=='held' or a.checkpoint==0),'Wrong calibration checkpoint assignment')
    assignment=cfg['checkpoints'][a.checkpoint]; tag=key(assignment)
    a.out.mkdir(mode=0o700)
    rid={'study':lock['study'],'tag':tag,'role':a.role,'source_safe_sha256':lock['source_safe_sha256'],
         'reader_lock_sha256':a.lock_sha256,'role_receipt_sha256':a.role_sha256,'dev_decision_sha256':a.dev_sha256}
    terminal=a.out/'terminal.json'; phase='generated'
    try:
        rt=runtime(torch,a.model_root,cfg,cfg)
        dec,pad,meta,load=model_setup(a.model_root,assignment,cfg,models)
        admiss=generated(dec,pad,sr,lock,cfg,start)
        asha=record(a.out/'admission.json',{**rid,**admiss,'model_load_s':load,'runtime':rt})
        if not admiss['admitted']:
            record(terminal,{**rid,'status':'generated-resource-stop','admission_sha256':asha,'native_wire_opened':False})
            return 2
        phase='native'
        rows,bins=wire_exact(a.wire,sr,lock)
        results,times=actual(dec,pad,rows,bins,sr,lock,start)
        peak=peaks(torch)
        dec.stack.close(); del dec
        clear(torch)
        guard(start,lock['gpu_limits'])
        pin=record(a.out/'private-four-choice-scores.json',{**rid,'status':'complete-role-score-distributions',
            'labels_consumed':False,'role_wire_sha256':sr['wire_sha256'],'source_order_sha256':sr['source_order_sha256'],
            'model_adapter_sha256':meta['adapter_sha256'],'runtime':rt,'admission_sha256':asha,'native_synchronized_timing':times,
            'peak':peak,'rows':results})
        print(record(terminal,{**rid,'status':'sealed-complete','private_score_sha256':pin,'admission_sha256':asha,
            'native_wire_opened_after_generated_gate':True,'labels_consumed':False,'wall_s':monotonic()-start}))
        return 0
    except (Budget,RuntimeError,ValueError,OSError):
        if not terminal.exists():
            record(terminal,{**rid,'status':phase+'-stop','labels_consumed':False})
        raise


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=KEY,required=True)
    p.add_argument('--checkpoint',type=int,required=True)
    for k in ('model-root','role-receipt','wire','out'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('lock-sha256','role-sha256'):
        p.add_argument('--'+k,required=True)
    p.add_argument('--dev-decision',type=Path); p.add_argument('--dev-sha256')
    raise SystemExit(main(p.parse_args()))
