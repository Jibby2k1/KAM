"""Readiness and sealed fit runner for the six-arm contextual memory factorial."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import file_digest
import json
from pathlib import Path
from time import monotonic, perf_counter

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from model_e301 import ContextualDecoder, bit_exact, parameter_count, parameter_pin, probe
from source_e301 import fit, fit_development_source, modify, panel, panel_pin


ROOT=Path(__file__).resolve().parent


def require(condition,message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def seal(path,data):
    with path.open('x') as target:
        json.dump(data,target,sort_keys=True,indent=2,allow_nan=False)
        target.write('\n')
    return digest(path)


def lock(pin):
    file=ROOT/'LOCK_E301.json'
    require(digest(file)==pin,'changed E301 execution plan')
    p=read(file)
    require(digest(ROOT/'PROSPECTIVE_E301.md')==p['source_design_sha256'],'changed scientific protocol')
    return p


def runtime(p,device):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    if device=='cpu':
        return {'device':'cpu','torch':torch.__version__,'cuda':None,'precision':'FP32 math'}
    conf=p['runtime']
    require(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name()==conf['gpu'] and
            torch.__version__==conf['torch'] and torch.version.cuda==conf['cuda'],'pinned one-L4 runtime failed')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return {'device':device,'gpu':conf['gpu'],'torch':torch.__version__,'cuda':torch.version.cuda,
            'precision':conf['cuda_precision'],'sdpa':'forced CUDA Flash for BF16 fit and readout; FP32 math parity only','tf32':False}


@contextmanager
def numerics(device,precision='default'):
    cuda_bf16=device=='cuda' and precision=='default'
    kernel=SDPBackend.FLASH_ATTENTION if cuda_bf16 else SDPBackend.MATH
    with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=cuda_bf16,cache_enabled=False),sdpa_kernel(kernel):
        yield


def make(p,seed,arm,device):
    m=ContextualDecoder(p,seed,arm).to(device)
    expected=26066 if arm.startswith('bank-') else 26108
    require(parameter_count(m)==expected,'wrong exact model dimension or parameter count')
    require(all(x.dtype==torch.float32 and x.requires_grad for x in m.parameters()),'expected FP32 jointly optimized stored parameters')
    return m


def synchronize(device):
    if device=='cuda':
        torch.cuda.synchronize()


def measure(device,operation):
    synchronize(device)
    if device=='cuda':
        begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        begin.record()
    start=perf_counter()
    output=operation()
    if device=='cuda':
        end.record()
    synchronize(device)
    return output,{'wall_seconds':perf_counter()-start,'cuda_event_seconds':begin.elapsed_time(end)/1000 if device=='cuda' else None}


def peak(device):
    if device!='cuda':
        return {'allocated_bytes':0,'reserved_bytes':0}
    return {'allocated_bytes':torch.cuda.max_memory_allocated(),'reserved_bytes':torch.cuda.max_memory_reserved()}


def tensor(x,device):
    return torch.from_numpy(x).to(device=device,dtype=torch.long)


def optimize(p,m,device):
    cfg=p['optimizer']
    return torch.optim.AdamW(m.parameters(),lr=cfg['lr'],betas=tuple(cfg['betas']),eps=cfg['eps'],
                       weight_decay=cfg['weight_decay'],fused=device=='cuda' and cfg['fused_cuda'],foreach=False)


def step(p,m,opt,x,y):
    opt.zero_grad(set_to_none=True)
    with numerics(x.device.type):
        value=F.cross_entropy(m(x).float(),y)
    value.backward()
    opt.step()
    return value.detach()


def init_check(p,device):
    counts={}; rows={}
    for seed in p['paired_seeds']:
        models={arm:make(p,seed,arm,device).eval() for arm in p['arms']}
        counts={arm:parameter_count(m) for arm,m in models.items()}
        hashes={parameter_pin(m,shared=True) for m in models.values()}
        require(len(hashes)==1,'shared initialization differs')
        require((max(counts.values())-min(counts.values()))/min(counts.values())<=p['model']['max_stored_parameter_relative_gap'],
                'stored parameter balance failed')
        row={'shared_sha256':next(iter(hashes)),'checked_widths':{},'candidate_pairs':len(models)}
        for w in p['data']['widths']:
            x,_=panel(p,'canary',w)
            sequences=tensor(x[:8].reshape(64,w),device)
            gold={}
            for precision in ('fp32','default') if device=='cuda' else ('fp32',):
                with numerics(device,precision),torch.no_grad():
                    for arm,m in models.items():
                        actual=m(sequences,all_tokens=True)
                        require(torch.isfinite(actual).all().item(),'nonfinite initial shared output')
                        if precision not in gold:
                            gold[precision]=actual
                        require(bit_exact(gold[precision],actual),'initial logits differ across matched arms')
                    require(gold[precision].dtype==(torch.bfloat16 if (device=='cuda' and precision=='default') else torch.float32),
                            'incorrect observed score projection precision')
            row['checked_widths'][str(w)]=list(gold)
        rows[str(seed)]=row
    return {'parameters':counts,'paired':rows,'raw_all_token_logits_equal':True}


def score(m,x,y,device,clamp=False):
    block,rows,width=x.shape
    all_x=tensor(x.reshape(block*rows,width),device)
    all_y=tensor(y.reshape(block*rows),device)
    m.eval()
    with torch.inference_mode(),numerics(device):
        output=torch.cat([m(t,clamp=clamp).float() for t in all_x.split(64)])
        losses=F.cross_entropy(output,all_y,reduction='none')
        correct=output.argmax(-1)==all_y
        ties=output[:,0]==output[:,1]
    require(torch.isfinite(losses).all().item(),'nonfinite readout')
    return {'correct':correct.reshape(block,rows).cpu().numpy(),
            'nll':losses.reshape(block,rows).cpu().numpy(),
            'ties':ties.reshape(block,rows).cpu().numpy()}


def summarize(result):
    c=result['correct']; y=result['nll']; tie=result['ties']
    return {'quartets_per_task':len(c),'equality_accuracy':float(c[:,:4].mean()),'equality_strict':float(c[:,:4].all(1).mean()),
            'first_accuracy':float(c[:,4:].mean()),'first_strict':float(c[:,4:].all(1).mean()),
            'equality_nll':float(y[:,:4].mean(dtype='float64')),'first_nll':float(y[:,4:].mean(dtype='float64')),
            'equality_tie_rate':float(tie[:,:4].mean()),'first_tie_rate':float(tie[:,4:].mean())}


def dev_readout(p,m,source,device):
    out={}
    for width in p['data']['widths']:
        x,y=source[width]
        stats={mode:summarize(score(m,modify(x,y,mode),y,device)) for mode in ('full','query_only')}
        with numerics(device):
            stats['projection']=probe(m,tensor(x[:1].reshape(8,width),device))
        out[str(width)]=stats
    return out


def canary(p,device,dest,plan_pin):
    rt=runtime(p,device)
    design,seen=fit_development_source(p)
    require(len(seen)==len(p['paired_seeds'])*p['updates']*64+2*p['data']['dev_repeats_per_pair']*24*8,'source row census differs')
    initialization=init_check(p,device)
    table={}
    settings=p['runtime']
    w=48
    generated,answer=panel(p,'canary',w)
    warm=settings['canary_warm_steps'] if device=='cuda' else 1
    timed=settings['canary_timed_steps'] if device=='cuda' else 2
    bx,by=tensor(generated[:8].reshape(64,w),device),tensor(answer[:8].reshape(64),device)
    for arm in p['arms']:
        if device=='cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        m=make(p,p['paired_seeds'][0],arm,device)
        before=parameter_pin(m); opt=optimize(p,m,device)
        for i in range(warm):
            loss=step(p,m,opt,bx,by)
        def steps():
            for j in range(timed):
                loss=step(p,m,opt,bx,by)
            return loss
        loss,fit_clock=measure(device,steps)
        require(torch.isfinite(loss).item() and parameter_pin(m)!=before,'real training precision or optimizer step failed')
        require(len(opt.state)==len(list(m.parameters())) and {int(st['step'].item()) for st in opt.state.values()}=={warm+timed},'optimizer step state does not match actual updates')
        data_reads={}
        for width in p['data']['widths']:
            x,y=panel(p,'canary',width)
            _,clock=measure(device,lambda:score(m,x[:32],y[:32],device))
            data_reads[str(width)]=clock
        memory=peak(device)
        with numerics(device):
            geometry=probe(m,bx[:1])
        upper=settings['time_headroom']*(fit_clock['wall_seconds']*p['updates']/timed+
              len(p['ages'])*sum(clock['wall_seconds'] for clock in data_reads.values())*p['data']['dev_repeats_per_pair']*24/32*2)+settings['closeout_headroom_seconds']
        table[arm]={'steps_timed':timed,'training':fit_clock,'eval_32_quartets':data_reads,'memory':memory,
                    'projected_fit_including_development_seconds':upper,'optimizer_nonzero_update':True,
                    'generated_post_update_geometry_outside_timing':geometry}
        del m,opt
    good=all(r['projected_fit_including_development_seconds']<=settings['fit_projected_seconds_max'] and
             max(r['memory'].values())<=settings['memory_bytes_max'] for r in table.values())
    out={'study':p['study'],'plan_sha256':plan_pin,'runtime':rt,'source':design,'initialization':initialization,
         'canary':table,'fit_admission':device=='cuda' and good,'held_opened':False}
    seal(dest,out)
    require(device!='cuda' or good,'L4 resource gate failed')


def read_canary(p,path,pin,plan_pin):
    require(digest(path)==pin,'readiness receipt differs')
    v=read(path)
    require(v['fit_admission'] is True and v['runtime']['device']=='cuda' and v['runtime']['gpu']==p['runtime']['gpu'] and
            v['study']==p['study'] and v['plan_sha256']==plan_pin and v['held_opened'] is False,'readiness authority differs')
    conf=p['runtime']
    require(v['runtime']['torch']==conf['torch'] and v['runtime']['cuda']==conf['cuda'] and v['runtime']['precision']==conf['cuda_precision'],
            'canary GPU stack differs')
    parity=v['initialization']
    require(set(v['canary'])==set(p['arms']) and parity['raw_all_token_logits_equal'] is True and
            set(parity['paired'])==set(map(str,p['paired_seeds'])) and
            all(item['checked_widths']=={'48':['fp32','default'],'80':['fp32','default']} and
                item['candidate_pairs']==len(p['arms']) for item in parity['paired'].values()),'incomplete parity canary')
    require(all(0<row['projected_fit_including_development_seconds']<=conf['fit_projected_seconds_max'] and
                max(row['memory'].values())<=conf['memory_bytes_max'] and row['optimizer_nonzero_update'] is True and
                row['steps_timed']==conf['canary_timed_steps'] for row in v['canary'].values()),'canary timing or memory admission differs')
    return v


def checkpoint(where,m):
    saved={name:v.detach().cpu() for name,v in m.state_dict().items()}
    with where.open('xb') as handle:
        torch.save(saved,handle)
    restored=torch.load(where,map_location='cpu',weights_only=True)
    require(all(bit_exact(before,restored[name]) for name,before in saved.items()),'checkpoint raw reload differs')
    return {'checkpoint_file':where.name,'checkpoint_sha256':digest(where),'tensors_sha256':parameter_pin(m)}


def cells(p):
    return [(seed,arm) for seed in p['paired_seeds'] for arm in p['arms']]


def run_fit(p,args):
    ready=read_canary(p,args.canary,args.canary_pin,args.plan_pin)
    rt=runtime(p,'cuda')
    seed,arm=cells(p)[args.cell]
    work=args.work/f'cell-{args.cell:02d}'
    work.mkdir(exist_ok=False)
    record=ready['source']
    train_x,train_y=fit(p,seed)
    source={w:panel(p,'dev',w) for w in p['data']['widths']}
    require(panel_pin(train_x,train_y)==record['fit'][str(seed)]['sha256'] and
        all(panel_pin(*source[w])==record['development'][str(w)]['sha256'] for w in source),'fit or development source differs')
    gx,gy=tensor(train_x.reshape(p['updates'],64,48),'cuda'),tensor(train_y.reshape(p['updates'],64),'cuda')
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m=make(p,seed,arm,'cuda')
    shared_init=parameter_pin(m,shared=True)
    require(shared_init==ready['initialization']['paired'][str(seed)]['shared_sha256'],'initial shared weights differ from readiness')
    optimizer=optimize(p,m,'cuda')
    last=0; traj=[]; t0=monotonic()
    elapsed=0.
    loss=None
    for age in p['ages']:
        if age>last:
            m.train()
            torch.cuda.reset_peak_memory_stats()
            def interval():
                for j in range(last,age):
                    value=step(p,m,optimizer,gx[j],gy[j])
                return value
            loss,clock=measure('cuda',interval)
            mem=peak('cuda')
            elapsed+=clock['wall_seconds']
            require(torch.isfinite(loss).item() and monotonic()-t0<=p['runtime']['fit_process_seconds'] and
              max(mem.values())<=p['runtime']['memory_bytes_max'],'fit time, memory or numeric gate failed')
            require(len(optimizer.state)==len(list(m.parameters())) and {int(st['step'].item()) for st in optimizer.state.values()}=={age},'stored optimizer ages differ')
        else:
            clock,mem=None,None
        saved=checkpoint(work/f'checkpoint-{age:04d}.pt',m)
        dev,dev_clock=measure('cuda',lambda:dev_readout(p,m,source,'cuda'))
        traj.append({'age':age,'train_elapsed_seconds':elapsed,'training_segment':clock,'training_memory':mem,
                     'last_fit_batch_nll':None if loss is None else float(loss),'development':dev,'development_timing':dev_clock,**saved})
        last=age
    require(monotonic()-t0<=p['runtime']['fit_process_seconds'],'final development/readback exceeds the fit process cap')
    result={'study':p['study'],'plan_sha256':args.plan_pin,'canary_sha256':args.canary_pin,'runtime':rt,
            'seed':seed,'arm':arm,'cell':args.cell,'fit_tape_sha256':record['fit'][str(seed)]['sha256'],
            'development_source_sha256':{w:r['sha256'] for w,r in record['development'].items()},
            'shared_initialization_sha256':shared_init,'stored_parameters':parameter_count(m),
            'optimizer':p['optimizer'],'updates':p['updates'],'labels_seen':p['updates']*64,
            'trajectory':traj,'held_opened':False,'process_wall_seconds':monotonic()-t0,'terminal_status':'complete'}
    seal(work/'receipt.json',result)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--plan-pin',required=True)
    commands=cli.add_subparsers(dest='command',required=True)
    c=commands.add_parser('canary'); c.add_argument('--output',required=True,type=Path); c.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    f=commands.add_parser('fit')
    for k in ('work','canary'):
        f.add_argument('--'+k,type=Path,required=True)
    f.add_argument('--canary-pin',required=True); f.add_argument('--cell',required=True,type=int)
    a=cli.parse_args()
    p=lock(a.plan_pin)
    if a.command=='fit':
        require(0<=a.cell<len(cells(p)),'unexpected fit pair/arm index')
        run_fit(p,a)
    else:
        canary(p,a.device,a.output,a.plan_pin)


if __name__=='__main__':
    main()
