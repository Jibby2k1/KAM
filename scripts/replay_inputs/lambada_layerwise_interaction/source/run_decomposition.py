"""Generated admission and sealed E200 scalar reduction on the blind E190 wire."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from common import HERE, checked, digest, key, plan, read, require, validate_public, write
from crossover import MODES, audit
from decomposition import ANCHORS, CENTERS, FIELDS, FLAGS, suite
from distal_geometry import build
from fixture_decomposition import device_fixture
from legacy_runner import clear, guard, peaks, projection, runtime
from probe import full_fixture_rows, timing_rows
from run_crossover import opened
from runner import setup_inputs, validate_distal_wire


def locked():
    cfg=plan()
    lock=read(HERE/'DECOMPOSITION_LOCK.json')
    source,base,models=setup_inputs(cfg)
    require(lock['source_wire_sha256']==source['held_wire_sha256']
            and lock['source_receipt_sha256']==cfg['source_receipt_sha256']
            and lock['limits']==read(HERE/'CROSSOVER_LIMITS.json')
            and tuple(lock['center_slots'])==CENTERS and tuple(lock['required_anchors'])==ANCHORS
            and lock['seed_order']==sorted({a[0] for a in cfg['checkpoints'] if a[0]}),
            'E200 fixed role universe or ancestral stack differs')
    return cfg,lock,source,base,models


def measured(dec,active,width,pad,lock):
    torch=dec.torch
    torch.cuda.synchronize()
    start=monotonic()
    result=suite(dec,build(torch,active,width,pad,'cuda'),lock)
    torch.cuda.synchronize()
    return result,monotonic()-start


def numeric_merge(target,updates):
    for k,v in updates.items():
        target[k]=max(target.get(k,0.),v)


def preflight(args,cfg,lock,source,models,started):
    import torch
    limits=lock['limits']
    cases={}
    shapes=validate_public(source,cfg)
    cpu_cuda=device_fixture(torch,lock)
    for index,assignment in enumerate(cfg['checkpoints']):
        guard(started,limits)
        dec,pad,_,load=opened(args,assignment,cfg,models)
        generated=build(torch,full_fixture_rows(502617),64,pad,'cuda')
        canary=audit(torch,dec,generated)
        original,_,numeric=suite(dec,generated,lock)
        require(all(original[m]==dec.evaluate(generated,m) for m in MODES),
                'generated new scalar controls are not exact historical arithmetic')
        timing={}
        for j,shape in enumerate(shapes):
            width,t=shape['ceiling'],shape['max_target_tokens']
            rows=timing_rows([(width+1-t,t)]*8,502619+j)
            durations=[]
            for k in range(1+limits['repeated_shapes']):
                guard(started,limits)
                result,seconds=measured(dec,rows,width,pad,lock)
                numeric_merge(numeric,result[-1])
                if k:
                    durations.append(seconds)
            timing[str(width)]={'full_ten_mode_two_center_suite':durations}
        peak=peaks(torch)
        dec.stack.close()
        del dec,generated
        unload=clear(torch)
        trial=args.work/'generated-scalar-io-trial.json'
        before=monotonic()
        mock={a:{k:[False,False] if k in FLAGS else [0.1234,0.1234] for k in FIELDS} for a in ANCHORS}
        write(trial,{'original_by_mode':{m:[original[m][i%4] for i in range(cfg['rows'])] for m in MODES},
                     'blind':[{'id':i,'centers':{'a':mock,'b':mock}} for i in range(cfg['rows'])]},sync=True)
        flush=monotonic()-before
        trial.unlink()
        cases[key(assignment)]={'generated':canary,'generated_original_arithmetic_exact':True,
                                'numeric_maxima':numeric,'peak':peak,'load_s':load,'unload_s':unload,'flush_s':flush,
                                'seconds_by_shape_mode':timing}
    spent=monotonic()-started
    return {**projection(cases,spent,shapes,limits,len(cfg['checkpoints'])),
            'checkpoints':cases,'held_wire_opened':False,'roles_available':False,'limits':limits,'modes':MODES,
            'generated_elapsed_s':spent,'generated_cuda_vs_cpu_sufficient_scalar_max_abs':cpu_cuda}


def actual(args,cfg,lock,source,models,started):
    limits=lock['limits']
    wire=checked(args.held,source['held_wire_sha256'])
    vocab=read(args.model_root/'model'/'config.json')['vocab_size']
    by_width=validate_distal_wire(wire,source,cfg,vocab)
    count=source['b8_batches_per_mode']
    hashes={}
    for assignment in cfg['checkpoints']:
        guard(started,limits)
        tag=key(assignment)
        dec,pad,meta,load=opened(args,assignment,cfg,models)
        original={m:[] for m in MODES}
        blind=[]
        times={}
        maxima={}
        batches=0
        for width,incoming in by_width.items():
            durations=[]
            for offset in range(0,len(incoming),8):
                guard(started,limits)
                active=incoming[offset:offset+8]
                (prior,subset,metrics),duration=measured(dec,active,width,pad,lock)
                require(max(peaks(dec.torch).values())<=limits['allocator_cap_bytes'],'live GPU cap exceeded')
                for mode in MODES:
                    original[mode].extend(dict(value,id=row['id']) for value,row in zip(prior[mode],active,strict=True))
                blind.extend(dict(value,id=row['id']) for value,row in zip(subset,active,strict=True))
                numeric_merge(maxima,metrics)
                durations.append(duration)
                batches+=1
            times[str(width)]={'batches':len(durations),'total_seconds':sum(durations),'max_batch_seconds':max(durations)}
        require(batches==count,'original B8 roster shifted')
        for records in [*original.values(),blind]:
            records.sort(key=lambda x:x['id'])
            require([x['id'] for x in records]==list(range(cfg['rows'])),'native scalar roster incomplete')
        hashes[tag]=write(args.work/f'private-{tag}.json',{'checkpoint':tag,'adapter_sha256':meta['adapter_sha256'],
                          'held_wire_sha256':source['held_wire_sha256'],'by_mode':original,'blind':blind,
                          'numeric_maxima':maxima,'timing_by_width':times,'model_load_seconds':load,
                          'peak':peaks(dec.torch)},sync=True)
        dec.stack.close()
        torch=dec.torch
        del dec
        clear(torch)
    return hashes


def main(args):
    import torch
    started=monotonic()
    args.work.mkdir(mode=0o700)
    terminal=args.work/'terminal.json'
    stage='generated'
    try:
        cfg,lock,source,base,models=locked()
        fixture=checked(HERE/'generated-decomposition-fixture.json',args.fixture)
        require(fixture['passed'] and not fixture['native_opened'] and not fixture['weights_loaded']
                and fixture['protocol_sha256']==args.protocol==digest(HERE/'DECOMPOSITION_PROTOCOL.md')
                and fixture['lock_sha256']==args.lock==digest(HERE/'DECOMPOSITION_LOCK.json'),
                'generated scalar fixture or protocol changed')
        observed=runtime(torch,args.model_root,cfg,base)
        admission=preflight(args,cfg,lock,source,models,started)
        admit=write(args.work/'timing-admission.json',admission,sync=True)
        if not admission['go']:
            write(terminal,{'status':'resource-stop-before-wire','held_wire_opened':False,'admission_sha256':admit},sync=True)
            raise SystemExit(2)
        stage='native'
        hashes=actual(args,cfg,lock,source,models,started)
        guard(started,lock['limits'])
        seal=write(args.work/'score-seal.json',{'study':lock['study'],'runtime':observed,'modes':MODES,
                   'protocol_sha256':args.protocol,'lock_sha256':args.lock,'fixture_sha256':args.fixture,
                   'admission_sha256':admit,'held_wire_opened_after_admission':True,'scorer_roles_available':False,
                   'vocabulary_vectors_persisted':False,'same_e190_wire_sha256':source['held_wire_sha256'],
                   'source_receipt_sha256':cfg['source_receipt_sha256'],'scalar_record_sha256':hashes},sync=True)
        write(terminal,{'status':'sealed-complete','held_wire_opened':True,'score_seal_sha256':seal,
                        'elapsed_seconds':monotonic()-started},sync=True)
        print('E200 sealed seven blinded scalar records',seal,flush=True)
    except (AssertionError,ValueError,RuntimeError,OSError):
        if not terminal.exists():
            write(terminal,{'status':stage+'-execution-stop','held_wire_opened':stage=='native','grade_ready':False},sync=True)
        raise


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('model-root','work','held'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('protocol','fixture','lock'):
        p.add_argument('--'+name,required=True)
    main(p.parse_args())
