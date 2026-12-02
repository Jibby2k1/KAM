"""Paired generated-only FP64 objective benchmark, with SciPy-compatible CPU outputs."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import resource
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

from objective_e465 import (D, MODES, PROTOCOL, RIDGE, calibration, evaluate, expected_bytes, independent,
                            layout, pack, source, sync, upload)


TOL=2e-10
SHAPES=(1024,5600)
ORDER=tuple(permutations(MODES))


def check(ok,why):
    if not ok:
        raise ValueError(why)


def rss_bytes():
    raw=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(raw if sys.platform=='darwin' else raw*1024)


def disparity(measured,known):
    a,b=measured[:2]
    x,y=known[:2]
    check(type(a) is float and type(x) is float and b.dtype==np.float64 and b.shape==y.shape
          and b.flags.c_contiguous and np.isfinite(a) and np.isfinite(b).all(),'e465 complete finite CPU solver return')
    proof={'absolute_objective_error':abs(a-x),'max_absolute_gradient_error':float(abs(b-y).max()),
           'gradient_l2_error':float(np.linalg.norm(b-y)),
           'normalized_gradient_l2_error':float(np.linalg.norm(b-y)/max(1e-4,np.linalg.norm(y)))}
    check(max(proof['absolute_objective_error'],proof['max_absolute_gradient_error'],proof['normalized_gradient_l2_error'])<=TOL,
          'e465 double objective and gradient parity tolerance')
    return proof


def memory(device):
    return (torch.cuda.memory_allocated(),torch.cuda.memory_reserved()) if device=='cuda' else (0,0)


def setup(src,device):
    start=perf_counter()
    plan={name:layout(src.width,name) for name in MODES}
    durations=perf_counter()-start
    check(all(sum(int(src.width[x.rows].sum()) for x in one)==len(src.key) for one in plan.values()),
          'e465 all physical plan source memberships')
    bytes_={name:expected_bytes(value,src.d) for name,value in plan.items()}
    if device=='cuda':
        available,_=torch.cuda.mem_get_info()
        check(available>=sum(bytes_.values())+src.query.nbytes+512*1024**2,'e465 GPU packed resident readiness')
    common_before=memory(device)
    t=perf_counter()
    q=torch.from_numpy(src.query).to(device)
    sync(device)
    common_elapsed=perf_counter()-t
    common_after=memory(device)
    cpu,packed,details={},{},{}
    for name,step in plan.items():
        t=perf_counter();cpu[name]=pack(src,step);pack_s=perf_counter()-t
        before=memory(device)
        t=perf_counter();packed[name]=upload(cpu[name],device);sync(device);upload_s=perf_counter()-t
        after=memory(device)
        shapes={}
        for slab in step:
            key=str(slab.width)
            shapes[key]=shapes.get(key,0)+len(slab.rows)
        slots=sum(x.width*len(x.rows) for x in step)
        details[name]={'batches':len(step),'planned_rows_by_width':shapes,'physical_candidate_slots':slots,
                       'real_candidate_slots':len(src.key),'padded_slots':slots-len(src.key),
                       'padding_factor':slots/len(src.key),'packed_cpu_bytes':bytes_[name],
                       'cold_host_pack_s':pack_s,'cpu_alias_or_cuda_upload_s':upload_s,
                       'incremental_cuda_source_cache_allocated_bytes':after[0]-before[0] if device=='cuda' else None,
                       'incremental_cuda_source_cache_reserved_bytes':after[1]-before[1] if device=='cuda' else None}
    report={'host_plan_s':durations,'source_raw_cpu_bytes':src.bytes,'packed_host_bytes_all_lanes':sum(bytes_.values()),
            'shared_query_cpu_bytes':src.query.nbytes,'shared_query_cpu_alias_or_cuda_upload_s':common_elapsed,
            'shared_query_cuda_allocated_delta':common_after[0]-common_before[0] if device=='cuda' else None,
            'combined_resident_cuda_allocated_bytes':memory(device)[0] if device=='cuda' else None,
            'combined_resident_cuda_reserved_bytes':memory(device)[1] if device=='cuda' else None,'layouts':details}
    return q,packed,cpu,report


def correctness_and_canary(device):
    tiny=source(11,d=8)
    ref=independent(tiny,tiny.matrix)
    direction=np.random.default_rng(465993).normal(size=tiny.matrix.shape)
    direction/=np.linalg.norm(direction)
    h=1e-5
    fd=(independent(tiny,tiny.matrix+h*direction)[0]-independent(tiny,tiny.matrix-h*direction)[0])/(2*h)
    direct=float(np.sum(ref[1]*direction))
    check(abs(fd-direct)<2e-8,'e465 independent directional finite difference')
    q,tensors,cache,_=setup(tiny,device)
    errors={}
    for mode in MODES:
        got=evaluate(q,tensors[mode],tiny.matrix,device)
        errors[mode]=disparity(got,ref)
    del q,tensors,cache
    canary=calibration()
    ref0=independent(canary,np.zeros_like(canary.matrix))
    check(not np.any(ref0[1]),'e465 exact complementary source stationary anchor')
    ref=independent(canary,canary.matrix)
    norm=float(np.linalg.norm(ref[1]))
    gap=norm*norm/(2*RIDGE)
    check(gap<=1e-6 and norm>0 and ref[0]>=ref0[0],'e465 independently near-optimal nonzero canary')
    q,tensors,cache,_=setup(canary,device)
    runs={}
    for mode in MODES:
        evaluate(q,tensors[mode],canary.matrix,device)
        data=[evaluate(q,tensors[mode],canary.matrix,device) for _ in range(3)]
        errors1=[disparity(rec,ref) for rec in data]
        runs[mode]={'parity':errors1[0],'host_callback_round_trip_s':[r[2] for r in data]}
    return {'tiny_source_sha256':tiny.pin(),'tiny_per_list_gradient_parity':errors,
            'tiny_directional_central_difference_error':abs(fd-direct),'near_optimal_source_sha256':canary.pin(),
            'near_optimal_independent_loss':ref[0],'near_optimal_independent_gradient_l2':norm,
            'near_optimal_independent_gap_upper_nats':gap,'canary_cost':runs,'passed':True}


def raw_metrics(values):
    center=median(values)
    return {'samples_s':values,'median_s':center,'normalized_mad':median([abs(i-center) for i in values])/center}


def compare(stats,base):
    old,new=stats[base],stats['length_bucketed']
    ratio=[a/b for a,b in zip(old['samples_s'],new['samples_s'],strict=True)]
    wins=sum(v>1. for v in ratio)
    value=median(ratio)
    return {'paired_six_ratios':ratio,'median_paired_speedup':value,'bucket_fast_rounds':wins,
            'both_lanes_normalized_mad_le_point10':max(old['normalized_mad'],new['normalized_mad'])<=.10,
            'physical_performance_gate':bool(value>=1.10 and wins>=5
                                              and max(old['normalized_mad'],new['normalized_mad'])<=.10)}


def timing(n,device):
    t=perf_counter()
    src=source(n)
    gen_s=perf_counter()-t
    source_sha=src.pin()
    q,tensors,cache,setup_info=setup(src,device)
    baseline=evaluate(q,tensors['source_chunk_max'],src.matrix,device)
    estimates={name:disparity(evaluate(q,tensors[name],src.matrix,device),baseline) for name in MODES}
    for name in MODES:
        for _ in range(2):
            evaluate(q,tensors[name],src.matrix,device)
    times={m:[] for m in MODES}
    work={m:[] for m in MODES}
    for one in ORDER:
        for mode in one:
            sync(device)
            resident=memory(device)[0]
            if device=='cuda':
                torch.cuda.reset_peak_memory_stats()
            result=evaluate(q,tensors[mode],src.matrix,device)
            times[mode].append(result[2])
            if device=='cuda':
                peak=torch.cuda.max_memory_allocated()
                reserved=torch.cuda.max_memory_reserved()
                work[mode].append({'peak_allocated_bytes_all_resident_lanes':peak,
                                   'peak_reserved_bytes_all_resident_lanes':reserved,
                                   'extra_peak_above_shared_already_resident_bytes':peak-resident})
            disparity(result,baseline)
    metrics={mode:raw_metrics(samples) for mode,samples in times.items()}
    if device=='cuda':
        for mode in MODES:
            resident_mode=setup_info['layouts'][mode]['incremental_cuda_source_cache_allocated_bytes']
            metrics[mode]['gpu_memory_rounds']=work[mode]
            metrics[mode]['cache_plus_extra_workspace_attribution_bytes']=resident_mode+max(
                a['extra_peak_above_shared_already_resident_bytes'] for a in work[mode])
    widths={str(j):int(((src.width>=lo)&(src.width<=hi)).sum()) for j,(lo,hi) in enumerate(((16,48),(49,96),(97,160),(161,256)),1)}
    return {'rows':n,'candidate_features':D,'source_sha256':source_sha,'source_generation_s':gen_s,
            'candidate_count':len(src.key),'source_width_regime_counts':widths,'max_width':int(src.width.max()),
            'fp64_same_full_matrix_abi':True,'numerical_parity_against_source_chunk_max':estimates,
            'cold_setup_and_resident_costs':setup_info,'timing_round_order':[list(i) for i in ORDER],
            'warm_sync_cpu_solver_round_trip':metrics,'paired_bucket_comparisons':{
                name:compare(metrics,name) for name in ('global_uniform','source_chunk_max')},
            'gradient_host_return_bytes':baseline[1].nbytes,'cpu_parameter_and_scalar_return_f64':True,
            'process_max_rss_so_far_bytes':rss_bytes()}


def process(device,profile,threads,match):
    check(sha256(Path(__file__).with_name('PROSPECTIVE_E465.md').read_bytes()).hexdigest()==PROTOCOL,
          'e465 exact registered protocol')
    check(1<=threads<=4 and (device!='cuda' or profile=='full'),'e465 registered evaluation device and threads')
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    if device=='cuda':
        check(torch.cuda.is_available() and torch.cuda.device_count()==1,'e465 one available CUDA device')
        name=torch.cuda.get_device_name(0)
        check(match and match in name,'e465 exact owner-authorized GPU class')
    else:
        name='CPU'
    startup=perf_counter()
    correctness=correctness_and_canary(device)
    if device=='cuda':
        torch.cuda.empty_cache()
    phases=[]
    for n in SHAPES if profile=='full' else ((128,) if profile=='smoke' else ()):
        phases.append(timing(n,device))
        if device=='cuda':
            torch.cuda.empty_cache()
    total=perf_counter()-startup
    return {'study':'kam-e465-generated-full-FP64-solver-timing-v1','protocol_sha256':PROTOCOL,'profile':profile,
            'generated_only':True,'native_data_or_model_opened':False,'production_model_speed_claim':False,
            'runtime':{'torch':str(torch.__version__),'numpy':np.__version__,'python':sys.version.split()[0],
                       'device':device,'actual_device_name':name,'cuda_runtime':torch.version.cuda,'torch_threads':threads,
                       'cupy_or_triton_used':False,'deterministic_algorithms':True},
            'fixture_and_cost_canary':correctness,'phases':phases,'application_s':total,'passed':True}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=('fixture','smoke','full'),required=True)
    p.add_argument('--device',choices=('cpu','cuda'),required=True)
    p.add_argument('--threads',type=int,required=True)
    p.add_argument('--gpu-name-contains')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:
        check(not a.output.exists() and not a.output.is_symlink(),'e465 output path is new')
        answer=process(a.device,a.profile,a.threads,a.gpu_name_contains)
        payload=(json.dumps(answer,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode('ascii')
        fd=os.open(a.output,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        print(sha256(payload).hexdigest())
    except (ValueError,RuntimeError,OSError,OverflowError) as e:
        message=str(e)
        raise SystemExit(message if message.startswith('e465 ') else 'e465 runtime-or-generated-custody-stop') from None


if __name__=='__main__':
    main()
