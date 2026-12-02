"""Score original E191 full mirrored prompts from a label-free E209 role wire."""
from argparse import ArgumentParser
from collections import defaultdict
from math import ceil
from pathlib import Path
from time import monotonic

from common import bucket_for, checked, digest, key, require, write
from legacy_runner import Budget, clear, guard, model_setup, peaks, runtime
from reader import canary, label_columns, prepare_batch, synthetic
from release_e209 import add_release, design, pins, release_args, verify_receipt


def authenticate_wire(path,src,cfg,lock):
    data=checked(path,src['reader_wire_sha256'])
    rows=data['rows']
    require(set(data)=={'study','role','label_ids','rows'} and data['study']==lock['study'] and data['role']==src['role']
            and data['label_ids']==src['label_ids']
            and [(r['id'],r['view']) for r in rows]==[(i,v) for i in range(src['rows']) for v in (0,1)],
            'wire role or frozen row and mirror order changed')
    groups=defaultdict(list)
    for r in rows:
        tok=r['context']
        keep=r['keep']
        require(set(r)=={'id','view','context','keep'} and type(r['id']) is int and type(r['view']) is int
                and tok and all(type(x) is int and 0<=x<128256 for x in tok)
                and keep and list(sorted(set(keep)))==keep and keep[-1]==len(tok)-1 and keep[0]>=0,
                'inference wire contains unexpected metadata, position or token')
        groups[bucket_for(len(tok),cfg)].append(r)
    require({str(w):len(rs) for w,rs in groups.items()}==src['width_buckets'],'frozen B8 size census differs')
    return groups


def measured(dec,rows,width,pad,labels):
    torch=dec.torch
    torch.cuda.synchronize()
    start=monotonic()
    batch=prepare_batch(torch,rows,width,pad,'cuda',labels)
    z=label_columns(dec,batch,labels,'full').cpu().tolist()
    torch.cuda.synchronize()
    return z,monotonic()-start


def score(a):
    import torch
    start=monotonic()
    cfg,lock,models=design()
    src=verify_receipt(a.source,a.source_pin,a.role,cfg,lock)
    release_args(a,lock,src)
    a.output.mkdir(mode=0o700)
    terminal=a.output/'terminal.json'
    limits=lock['limits']
    rt=runtime(torch,a.model_root,cfg,cfg)
    labels=src['label_ids']
    shapes={int(w):ceil(n/cfg['batch']) for w,n in src['width_buckets'].items()}
    history={}
    stage='generated'
    try:
        for item in cfg['checkpoints']:
            guard(start,limits)
            tag=key(item)
            dec,pad,_,load=model_setup(a.model_root,item,cfg,models)
            checks=canary(dec,pad,labels,cfg)
            times={}
            for w in sorted(shapes):
                g=synthetic(cfg['batch'],w,719209+w)
                samples=[]
                for i in range(1+limits['repeated_shapes']):
                    guard(start,limits)
                    _,secs=measured(dec,g,w,pad,labels)
                    if i:
                        samples.append(secs)
                times[str(w)]=samples
            memory=peaks(torch)
            dec.stack.close()
            del dec
            unload=clear(torch)
            history[tag]={'generated_e191_canary':checks,'warmed_full_times_s':times,'peak':memory,
                          'load_seconds':load,'unload_seconds':unload}
        expected=sum(x['load_seconds']+x['unload_seconds']+
                     sum(shapes[int(w)]*max(v) for w,v in x['warmed_full_times_s'].items()) for x in history.values())
        projection=monotonic()-start+limits['headroom']*expected+limits['closure_s']
        peak=max(max(x['peak'].values()) for x in history.values())
        go=projection<=limits['max_projected_s'] and peak<=limits['allocator_cap_bytes']
        admit=write(a.output/'generated-admission.json',{'study':lock['study'],'role':a.role,'go':go,
                   'wire_opened':False,'source_pin':a.source_pin,'all_in_projected_seconds':projection,
                   'peak_bytes':peak,'checkpoints':history},sync=True)
        if not go:
            write(terminal,{'study':lock['study'],'role':a.role,'status':'timing-or-memory-stop','admission_sha256':admit},sync=True)
            raise SystemExit(2)
        stage='native'
        groups=authenticate_wire(a.wire,src,cfg,lock)
        scored={}
        for item in cfg['checkpoints']:
            guard(start,limits)
            tag=key(item)
            dec,pad,meta,load=model_setup(a.model_root,item,cfg,models)
            records=[]
            timing={}
            for width,rows in sorted(groups.items()):
                sample=[]
                for i in range(0,len(rows),cfg['batch']):
                    guard(start,limits)
                    sub=rows[i:i+cfg['batch']]
                    z,t=measured(dec,sub,width,pad,labels)
                    sample.append(t)
                    records.extend({'id':r['id'],'view':r['view'],'label_logits':s} for r,s in zip(sub,z,strict=True))
                    require(max(peaks(torch).values())<=limits['allocator_cap_bytes'],'native role device cap missed')
                timing[str(width)]={'batches':len(sample),'total_s':sum(sample),'max_s':max(sample)}
            records.sort(key=lambda r:(r['id'],r['view']))
            require([(r['id'],r['view']) for r in records]==[(i,v) for i in range(src['rows']) for v in (0,1)],
                    'not every role row scored once per mirror')
            scored[tag]=write(a.output/f'private-{tag}.json',{'study':lock['study'],'role':a.role,'tag':tag,
                               'score_source_pin':a.source_pin,'reader_wire_sha256':src['reader_wire_sha256'],
                               'adapter_sha256':meta['adapter_sha256'],'by_view':records,'timing':timing,
                               'model_load_s':load,'peak':peaks(torch)},sync=True)
            dec.stack.close()
            del dec
            clear(torch)
        guard(start,limits)
        seal=write(a.output/'score-seal.json',{'study':lock['study'],'role':a.role,'frozen_protocol_pins':pins(),
                   'source_receipt_sha256':a.source_pin,'reader_wire_sha256':src['reader_wire_sha256'],
                   'offsets_sha256':a.offset_pin,'calibration_decision_sha256':a.dev_pin,'scorer_labels_available':False,
                   'complete':True,'all_native_access_after_generated_admission':True,'admission_sha256':admit,
                   'scores':scored,'runtime':rt},sync=True)
        write(terminal,{'study':lock['study'],'role':a.role,'status':'sealed-complete','score_seal_sha256':seal,
                        'elapsed_seconds':monotonic()-start},sync=True)
        print('E209 sealed all seven label-free role checkpoints',a.role,seal,flush=True)
    except (Budget,ValueError,RuntimeError,OSError):
        if not terminal.exists():
            write(terminal,{'study':lock['study'],'role':a.role,'status':stage+'-scoring-stop'},sync=True)
        raise


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=('calibration','held'),required=True)
    for name in ('source','wire','model-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source-pin',required=True)
    add_release(p)
    import os
    os.umask(0o077)
    score(p.parse_args())
