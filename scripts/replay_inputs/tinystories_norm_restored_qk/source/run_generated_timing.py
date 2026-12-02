"""E229 generated-only GPU timing and BF16/Flash admission for the four fixed cells."""
from argparse import ArgumentParser
from gc import collect
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from context_qk import CELLS, install
from source_qualify import HERE, LOCK, checked, digest, require, write


def import_history(history,ld02,cfg):
    prior=checked(ld02/'manifest.json',cfg['ld02_manifest_sha256'])
    require(prior['historical_source_snapshot']==cfg['history_commit'],'Invalid registered history snapshot')
    root=history.resolve()
    fingerprints={str(p.relative_to(root)):digest(p) for p in sorted((root/'kam').rglob('*.py'))}
    require(fingerprints==prior['historical_python_files_sha256'],'Wrong full historical Python fingerprint')
    sys.path.insert(0,str(root))
    from kam.phase6 import overnight_runner as legacy
    require(Path(legacy.__file__).resolve().is_relative_to(root),'Loaded a nonhistorical model wrapper')
    return legacy


def raw_equal(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def param_pin(net):
    p=sha256()
    for name,value in net.state_dict().items():
        p.update(name.encode()+b'\0'+value.detach().cpu().contiguous().numpy().tobytes())
    return p.hexdigest()


def model(legacy,cfg,cell):
    seed=cfg['timing']['seed']
    legacy._seed_everything(seed)
    net,_=legacy.build_baseline('T-WIDE',scale='10M',vocab_size=256,max_seq_len=128,num_supports=1024,
                                top_k=4,seed=seed,target_parameters=10_000_000)
    c=net.config
    shape=[c.d_model,c.n_heads,c.n_layers,c.d_ff,c.vocab_size,c.max_seq_len,
           sum(p.numel() for p in net.parameters() if p.requires_grad)]
    require(shape==cfg['model'] and not net.memory_layers,'Stored parameter or source geometry differs')
    net=install(net,cell)
    initial=param_pin(net)
    net=net.to('cuda').train()
    alg,other=legacy._optimization_groups(net,'joint_sgd')
    require(not other and len(alg)==len(list(net.parameters())) and all(w.requires_grad for w in alg),'Wrong optimizer parameter budget')
    optimizer=torch.optim.AdamW(alg,lr=3e-4,weight_decay=.1)
    return net,optimizer,initial


def move(raw):
    return tuple(torch.from_numpy(part).to(device='cuda',dtype=torch.long) for part in (raw[:,:-1].copy(),raw[:,1:].copy()))


def step(net,opt,x,y):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        yhat=net(x).flatten(0,1).float()
        loss=F.cross_entropy(yhat,y.flatten())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    return loss.detach()


@torch.inference_mode()
def canary(net,x,cell,cfg):
    timing=cfg['timing']
    maximum=0.; near_zero=0; zero_activated=0; active_values=0
    handles=[]
    def observe(module,inputs):
        nonlocal maximum,near_zero,zero_activated,active_values
        orig=module.projections(inputs[0])
        new=module.conditioned(*orig)
        for active,raw,changed in zip((*CELLS[cell],False),orig,new,strict=True):
            require(raw.dtype==changed.dtype==torch.bfloat16,'Registered BF16 projection dtype missed')
            if not active:
                require(raw_equal(raw,changed),'An untreated Q/K/V projection changed')
                continue
            n=torch.linalg.vector_norm(raw.float(),dim=-1)
            m=torch.linalg.vector_norm(changed.float(),dim=-1)
            active_mask=n>timing['norm_near_zero']
            errors=(n-m).abs()/n.clamp_min(timing['norm_near_zero'])
            near_zero+=int((~active_mask).sum())
            zero_activated+=int((torch.linalg.vector_norm(F.silu(raw.float()),dim=-1)==0).sum())
            active_values+=n.numel()
            maximum=max(maximum,float(errors.masked_fill(~active_mask,0).max()))
    try:
        for layer in net.blocks:
            handles.append(layer.attn.register_forward_pre_hook(observe))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=net(x)
    finally:
        for h in handles:
            h.remove()
    old=x.clone(); old[:,0]=(old[:,0]+131)%256
    future=x.clone(); future[:,96:]=(future[:,96:]+131)%256
    with torch.autocast('cuda',dtype=torch.bfloat16):
        past=net(old)
        b=net(future)
    require(torch.isfinite(a).all() and raw_equal(a[:,:96],b[:,:96]) and not raw_equal(a[:,:96],past[:,:96]),
            'Native-kernel generated causal mutation guard missed')
    require(maximum<=timing['norm_relative_gate'],'Actual BF16 per-head norm gate missed')
    return {'causal_future_mutation_bitwise_exact':True,'visible_past_mutation_control_changed':True,
            'untreated_projection_bits_exact':True,'active_head_values':active_values,
            'near_zero_input_head_count':near_zero,'zero_nonlinear_denominator_count':zero_activated,
            'max_active_relative_bf16_post_round_norm_error':maximum}


def guard(start,timing):
    require(monotonic()-start<=timing['application_s'],'Generated timing application exceeded clock envelope')


def cuda_peak():
    return {'allocated_bytes':int(torch.cuda.max_memory_allocated()),'reserved_bytes':int(torch.cuda.max_memory_reserved())}


def one_lane(legacy,cfg,raw,cell,mode,start,work):
    timing=cfg['timing']
    torch.cuda.reset_peak_memory_stats()
    begin=monotonic()
    net,opt,initial=model(legacy,cfg,cell)
    torch.cuda.synchronize()
    startup=monotonic()-begin
    care=canary(net,move(raw[0])[0],cell,cfg) if mode=='streamed' else None
    cached=[move(v) for v in raw] if mode=='resident' else None
    if cached is not None:
        torch.cuda.synchronize()

    def run(i):
        x,y=cached[i] if cached is not None else move(raw[i])
        return step(net,opt,x,y)

    observed=[]
    for i in range(timing['warmup']):
        observed.append(run(i))
    torch.cuda.synchronize()
    require(torch.isfinite(torch.stack(observed)).all(),'Generated warmup loss became nonfinite')
    intervals=[]
    for j in range(timing['intervals']):
        guard(start,timing)
        offset=timing['warmup']+j*timing['steps_per_interval']
        count=timing['steps_per_interval']; labels=count*cfg['batch']*(cfg['story_window_bytes']-1)
        torch.cuda.synchronize()
        first=torch.cuda.Event(enable_timing=True); last=torch.cuda.Event(enable_timing=True)
        begin=monotonic(); first.record()
        observed=[run(i) for i in range(offset,offset+count)]
        last.record(); torch.cuda.synchronize()
        wall=monotonic()-begin
        event=first.elapsed_time(last)/1000.
        require(wall>0 and event>0 and torch.isfinite(torch.stack(observed)).all(),'Invalid generated interval or loss')
        intervals.append({'steps':count,'labels':labels,'wall_seconds':wall,'cuda_event_seconds':event,
                          'labels_per_wall_second':labels/wall})
    label_probe=timing['generated_rows']//cfg['batch']
    evaluation=None; close=None
    if mode=='streamed':
        require(timing['generated_rows']%cfg['batch']==0,'Invalid generated eval panel shape')
        begin=monotonic()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for row in raw[-label_probe:]:
                x,y=move(row)
                probe=F.cross_entropy(net(x).flatten(0,1).float(),y.flatten())
        torch.cuda.synchronize()
        evaluation={'wall_seconds':monotonic()-begin,'labels':timing['generated_rows']*(cfg['story_window_bytes']-1)}
        require(torch.isfinite(probe),'Generated evaluation throughput control failed')
        path=work/f'generated-optimizer-closeout-{cell}.pt'
        try:
            begin=monotonic()
            with path.open('xb') as f:
                torch.save({'model':net.state_dict(),'optimizer':opt.state_dict()},f)
                f.flush(); os.fsync(f.fileno())
            close={'wall_seconds':monotonic()-begin,'bytes':path.stat().st_size}
        finally:
            if path.exists():
                path.unlink()
    report={'initial_tensor_sha256':initial,'timing_path':mode,'startup_seconds':startup,'warm_steps':timing['warmup'],
            'intervals':intervals,'canary':care,'evaluation_shape_probe':evaluation,'generated_synced_optimizer_closeout':close,
            'peak':cuda_peak()}
    del net,opt,cached
    collect(); torch.cuda.empty_cache()
    return report


def decision(entries,cfg):
    t=cfg['timing']
    require(set(entries)==set(cfg['cells']) and all(set(row)=={'streamed','resident'} for row in entries.values()),
            'Incomplete four-cell resource pairing')
    per={}
    for arm,r in entries.items():
        r=r['streamed']
        slowest=max(z['wall_seconds']/z['steps'] for z in r['intervals'])
        projection=(r['startup_seconds']+slowest*cfg['fit_steps']+
                    t['checkpoint_writes_per_arm']*(r['evaluation_shape_probe']['wall_seconds']+
                                                   r['generated_synced_optimizer_closeout']['wall_seconds']))
        per[arm]={'conservative_projected_seconds_before_headroom':projection,
                  'minimum_streamed_labels_per_s':min(z['labels_per_wall_second'] for z in r['intervals'])}
    demand=t['closeout_s']+t['headroom']*sum(x['conservative_projected_seconds_before_headroom'] for x in per.values())
    peak=max(max(lane['peak'].values()) for x in entries.values() for lane in x.values())
    good=demand<=t['max_projected_s'] and peak<=t['peak_allocated_or_reserved_bytes'] and all(
         x['minimum_streamed_labels_per_s']>=t['min_streamed_labels_per_s'] for x in per.values())
    return {'full_serial_four_cell_seed_projection_s':demand,'peak_allocator_bytes':peak,'by_cell':per,'generated_admitted':good}


def main(args):
    start=monotonic()
    cfg=checked(LOCK,args.lock); t=cfg['timing']
    require(tuple(cfg['cells'])==tuple(CELLS) and t['force_sdpa_backend']=='FLASH_ATTENTION' and
            torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name()==t['gpu'] and
            torch.__version__==t['torch'] and torch.version.cuda==t['cuda'] and torch.cuda.is_bf16_supported(),
            'Unregistered hardware, software or BF16 backend')
    require(checked(HERE/'generated-attention-fixture.json',args.fixture)['passed'],'CPU attention fixture did not qualify')
    legacy=import_history(args.history,args.ld02,cfg)
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    steps=t['warmup']+t['intervals']*t['steps_per_interval']
    generated=np.random.default_rng(t['seed']).integers(0,256,(steps,cfg['batch'],cfg['story_window_bytes']),dtype=np.uint8)
    result={}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for i,cell in enumerate(cfg['cells']):
            order=('resident','streamed') if i%2==0 else ('streamed','resident')
            result[cell]={}
            for mode in order:
                guard(start,t)
                result[cell][mode]=one_lane(legacy,cfg,generated,cell,mode,start,args.work)
    require(len({r['initial_tensor_sha256'] for cell in result.values() for r in cell.values()})==1,'Initial paired weights differ')
    admit=decision(result,cfg)
    d=write(args.work/'generated-timing-admission.json',{'study':cfg['study'],'lock_sha256':args.lock,'resource':admit,
        'optimizer_schedule':'independent resident and streamed lanes from same initialization',
        'generated_window_stream_sha256':sha256(generated.tobytes()).hexdigest(),
        'all_fit_corpus_and_evaluation_data_remained_closed':True,'real_model_checkpoint_opened':False,
        'synchronized_flash_sdpa_pytorch_backend':t['force_sdpa_backend'],'runtime':{'gpu':t['gpu'],'torch':t['torch'],'cuda':t['cuda']},
        'raw_generated_data_or_checkpoints_exported':False,'cells':result,'application_elapsed_s':monotonic()-start})
    print(d)
    if not admit['generated_admitted']:
        raise SystemExit(2)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('history','ld02','work'):
        p.add_argument('--'+name,required=True,type=Path)
    for name in ('lock','fixture'):
        p.add_argument('--'+name,required=True)
    args=p.parse_args()
    args.work.mkdir(mode=0o700)
    try:
        main(args)
    except (ValueError,RuntimeError,AssertionError,OSError) as exc:
        write(args.work/'generated-execution-stop.json',{
            'status':'generated-timing-fidelity-or-execution-stop','exception_class':type(exc).__name__,
            'lock_sha256':args.lock,'any_native_rows_opened':False,'main_fits_authorized_by_this_receipt':False})
        raise
