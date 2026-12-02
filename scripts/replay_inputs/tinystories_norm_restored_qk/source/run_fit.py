"""Fit exactly one E229 seed's four cells using train plus development only."""
from argparse import ArgumentParser
from gc import collect
from hashlib import sha256
from pathlib import Path
from shutil import disk_usage
from time import monotonic

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from fit_common import admissible, make_model, metric, optimizer_age, panel, runtime, score, snapshot
from run_generated_timing import cuda_peak, import_history, move, step as update
from source_qualify import digest, require, signature, write


def loop(seed,cell,net,opt,initial,work,train,starts,dev,pins,source,cfg,fit,start):
    decoder_data=np.frombuffer(train,dtype=np.uint8)
    width=cfg['story_window_bytes']
    max_steps=cfg['fit_steps']
    cap=cfg['timing']['peak_allocated_or_reserved_bytes']
    window=np.arange(width)
    exposures=sha256(); age_records=[]; since=monotonic(); training_seconds=0.; last_loss=None
    for at in range(max_steps+1):
        if at%128==0 or at in fit['checkpoints']:
            require(monotonic()-start<=fit['fit_application_s'] and max(cuda_peak().values())<=cap,
                    'Fit exceeded admitted wall or allocator ceiling')
        if at in fit['checkpoints']:
            torch.cuda.synchronize()
            train_elapsed=0. if at==0 else monotonic()-since
            training_seconds+=train_elapsed
            require(last_loss is None or bool(torch.isfinite(last_loss)),'Nonfinite training loss at fixed checkpoint')
            require(optimizer_age(opt,net,at),'Optimizer state age was not the exact checkpoint update')
            eval_start=monotonic()
            row=metric(*score(net,dev,'cuda',cfg['batch']),width-1)
            torch.cuda.synchronize()
            eval_sec=monotonic()-eval_start
            prefix=exposures.hexdigest()
            begin=monotonic()
            saved=snapshot(work/f'checkpoint-{at}.pt',net,opt,seed,cell,at,pins,prefix,'cuda')
            ckpt_sec=monotonic()-begin
            age_records.append({'step':at,'train_byte_labels':at*cfg['batch']*(width-1),'train_window_prefix_sha256':prefix,
                                'development':row,'train_interval_seconds':train_elapsed,'development_seconds':eval_sec,
                                'checkpoint_seconds':ckpt_sec,**saved})
            net.train()
            torch.cuda.synchronize()
            since=monotonic()
        if at==max_steps:
            break
        raw=np.ascontiguousarray(decoder_data[starts[at,:,None]+window])
        exposures.update(raw.tobytes())
        x,y=move(raw)
        last_loss=update(net,opt,x,y)
    tape=source['fit_ordered_train_stream_commitments'][str(seed)]
    require(exposures.hexdigest()==tape['ordered_train_window_stream_sha256'] and fit['checkpoints']==[r['step'] for r in age_records]
            and training_seconds>0,'This fit saw different training bytes or checkpoint ages')
    return {'status':'complete','seed':seed,'cell':cell,'pins':pins,'initial_tensor_sha256':initial,
            'fit_train_stream_sha256':exposures.hexdigest(),'physical_optimizer_steps':max_steps,
            'train_labels':cfg['fit_label_exposure'],'train_loop_wall_seconds':training_seconds,
            'train_labels_per_loop_second':cfg['fit_label_exposure']/training_seconds,'ages':age_records,
            'held_plan_or_rows_opened':False,'outputs_are_development_only':True,'peak':cuda_peak()}


def main(args):
    start=monotonic()
    fit,cfg,source,_=admissible(args)
    env=runtime(cfg)
    seed=args.seed
    require(seed in cfg['seeds'] and disk_usage(args.output.parent).free>=fit['seed_output_disk_minimum_bytes'],
            'Unregistered seed or insufficient private checkpoint storage')
    require(args.output.name==f'seed-{seed}','Fit output must use its unique fixed seed directory')
    legacy=import_history(args.history,args.ld02,cfg)
    training=args.corpus/cfg['corpus']['train'][0]
    train=training.read_bytes()  # This command has no development or test corpus shard path.
    require(len(train)==cfg['corpus']['train'][1] and signature(train)==cfg['corpus']['train'][2],'Fit prefix identity changed')
    tape=source['fit_ordered_train_stream_commitments'][str(seed)]
    sp=args.source_receipt.parent/'fit-only-private'/f'starts-{seed}.npy'
    require(digest(sp)==tape['ordered_starts_file_sha256'],'Seed-specific frozen start sequence differs')
    starts=np.load(sp,mmap_mode='r',allow_pickle=False)
    require(starts.dtype==np.dtype('<i8') and starts.shape==(cfg['fit_steps'],cfg['batch']) and
            int(starts.min())>=0 and int(starts.max())+cfg['story_window_bytes']<=len(train),'Invalid train window geometry')
    dp=source['fresh_role_counts_and_commits']['development']
    dev=panel(args.source_receipt.parent/'fit-only-private'/'development.npy',dp['private_numpy_file_sha256'],
              dp['ordered_uint8_rows_sha256'],cfg['stories_per_panel'])
    pins={'source_receipt_sha256':args.source_sha,'timing_receipt_sha256':args.timing_sha,'fit_lock_sha256':args.fit_lock,
          'development_raw_sha256':dp['ordered_uint8_rows_sha256'],'train_starts_sha256':tape['ordered_starts_file_sha256']}
    args.output.mkdir(mode=0o700)
    terminal={}; init=set()
    order=fit['execution_order'][str(seed)]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for cell in order:
            child=args.output/cell
            child.mkdir(mode=0o700)
            torch.cuda.reset_peak_memory_stats()
            net,opt,identity=make_model(legacy,cfg,cell,seed)
            init.add(identity)
            require(len(init)==1,'Matched seed initializes a different model')
            r=loop(seed,cell,net,opt,identity,child,train,starts,dev,pins,source,cfg,fit,start)
            terminal[cell]=write(child/'terminal.json',{**r,'runtime':env})
            del net,opt
            collect(); torch.cuda.empty_cache()
    elapsed=monotonic()-start
    require(elapsed<=fit['fit_application_s'],'Complete seed did not fit the booked wall scope')
    print(write(args.output/'seed-terminal.json',{'study':fit['fit_study'],'status':'complete','seed':seed,
         'execution_order':order,'per_cell_terminal_sha256':terminal,'initial_tensor_sha256':next(iter(init)),
         'pins':pins,'runtime':env,'held_plan_or_rows_opened':False,'application_seconds':elapsed}))


def shared(parser):
    for name in ('source-receipt','timing-receipt'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('source-sha','timing-sha','fit-lock'):
        parser.add_argument('--'+name,required=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__); shared(p)
    for name in ('history','ld02','corpus','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    main(p.parse_args())
