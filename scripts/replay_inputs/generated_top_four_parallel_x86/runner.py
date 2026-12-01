#!/usr/bin/env python3
"""Run the frozen generated-only, two-core four-arm CPU replication."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter, process_time
from types import FunctionType

STAGE = Path(__file__).resolve().parent
PROTOCOL = 'kam-generated-parallel-top-four-x86-v1'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n')
    pending.replace(path)


def topology(cpu):
    p=Path(f'/sys/devices/system/cpu/cpu{cpu}')
    t=p/'topology'
    nums=sorted(int(node.name[4:]) for node in p.glob('node[0-9]*'))
    return {'cpu':cpu,'core':int((t/'core_id').read_text()),'socket':int((t/'physical_package_id').read_text()),
            'numa':nums,'smt_siblings':(t/'thread_siblings_list').read_text().strip()}


def placement(out, mode, lock):
    allowed=sorted(os.sched_getaffinity(0))
    rows=[topology(c) for c in allowed]
    names={line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
           if line.startswith('model name')}
    cpu = next(iter(names)) if len(names)==1 else sorted(names)
    checks={'linux_x86_64':sys.platform=='linux' and platform.machine()=='x86_64',
            'two_allocated_cpus':len(rows)==2, 'two_distinct_physical_cores':len({(c['socket'],c['core']) for c in rows})==2,
            'same_socket':len({c['socket'] for c in rows})==1, 'same_numa':len({tuple(c['numa']) for c in rows})==1
                and all(len(c['numa'])==1 for c in rows), 'registered_amd_model':cpu==lock['cpu_model']}
    record={'stage':'before_import','mode':mode,'cpu_model':cpu,'cpu_topology':rows,'cpu_mask':allowed,
            'node':platform.node(),'checks':checks,'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
    write(out/'placement.json',record)
    applicable={k:v for k,v in checks.items() if mode=='run' or k!='registered_amd_model'}
    if not all(applicable.values()):
        raise SystemExit(42)
    return record


def thread_masks(allowed, caller, helper):
    masks=Counter()
    for task in Path('/proc/self/task').iterdir():
        try:
            values=tuple(sorted(os.sched_getaffinity(int(task.name))))
            assert set(values).issubset(allowed), (task.name,values)
            masks[values]+=1
        except ProcessLookupError:
            continue
    assert tuple(sorted(os.sched_getaffinity(0)))==(caller,)
    assert masks[(helper,)]>=1 and masks[(caller,)]>=1
    return [{'cpus':list(k),'thread_count':v} for k,v in sorted(masks.items())]


def timing_arm(e, seed, name, serial, parallel):
    if name in ('native','known_indices'):
        return e.arm(seed, name, False)
    selector=serial if name=='serial' else parallel
    # Keep the frozen timing constructor and replace only which guard it invokes.
    code=e.arm
    modified=FunctionType(code.__code__,dict(code.__globals__,guarded=selector),code.__name__)
    return modified(seed,'guarded',False)


def exact_audit(p, seed, data, serial, parallel):
    e=p.engine
    frozen, embeddings, target, order=data
    routes=[]
    arms={name:p.arm(seed,name,serial,parallel) for name in p.ARMS}
    for step, ids in enumerate(order):
        snapshots={}
        for name,(net,opt,ctx) in arms.items():
            if name=='known_indices':
                ctx.indices=routes[step]
            x=embeddings[ids].detach().requires_grad_()
            logits,loss=e.update(frozen,net,opt,x,target[ids])
            route=ctx.last
            if name=='native':
                routes.append(route.indices.detach().clone())
            snapshots[name]=((route.indices,route.scores,route.weights),(logits,loss),
                            (x.grad, [v.grad for v in net.parameters()]),e.record(net,opt))
        for name in p.ARMS[1:]:
            for category,baseline,candidate in zip(('ordered_route','logits_loss','input_parameter_gradients','model_optimizer'),
                                                   snapshots['native'],snapshots[name],strict=True):
                assert e.same(baseline,candidate),(seed,step,name,category)
    route_hash=sha256(p.torch.stack(routes).contiguous().numpy().tobytes()).hexdigest()
    return routes,snapshots['native'][-1],route_hash


def measure(p, seed, data, recorded, state, name, serial, parallel):
    e=p.engine
    frozen,embeddings,target,order=data
    net,opt,ctx=timing_arm(e,seed,name,serial,parallel)
    def update(step, ids):
        if name=='known_indices':
            ctx.indices=recorded[step]
        e.update(frozen,net,opt,embeddings[ids],target[ids])
    for step,ids in enumerate(order[:p.WARMUP]):
        update(step,ids)
    cpu0=process_time(); wall0=perf_counter()
    for step,ids in enumerate(order[p.WARMUP:],start=p.WARMUP):
        update(step,ids)
    wall_us=(perf_counter()-wall0)*1e6/p.TIMED
    cpu_us=(process_time()-cpu0)*1e6/p.TIMED
    assert all(math.isfinite(v) and v>0 for v in (wall_us,cpu_us))
    assert e.same(e.record(net,opt),state),(seed,name,'timed branch final state')
    return wall_us,cpu_us


def compare(p, out, proposal, serial, parallel, serial_paths, parallel_paths, selector, allowed, caller, helper):
    report={}
    for seed in proposal['fresh_seeds']:
        expected=proposal['generated_byte_hashes'][str(seed)]
        data=p.engine.payload(seed,expected,steps=p.WARMUP+p.TIMED)
        sp,pp,hc=serial_paths.copy(),parallel_paths.copy(),selector.helper_calls()
        recorded,final,rdigest=exact_audit(p,seed,data,serial,parallel)
        audit_counts=serial_paths-sp
        assert audit_counts==parallel_paths-pp and sum(audit_counts.values())==p.WARMUP+p.TIMED
        assert selector.helper_calls()-hc==p.WARMUP+p.TIMED
        masks_after_audit=thread_masks(allowed,caller,helper)
        orders=proposal['williams_order_per_seed'][str(seed)]*proposal['williams_cycle_repeats']
        assert len(orders)==p.TRIALS
        wall={arm:[] for arm in p.ARMS}; cpu={arm:[] for arm in p.ARMS}
        loads=[]
        sp,pp,hc=serial_paths.copy(),parallel_paths.copy(),selector.helper_calls()
        for order in orders:
            loads.append(os.getloadavg()[0])
            for name in order:
                ws,cs=measure(p,seed,data,recorded,final,name,serial,parallel)
                wall[name].append(ws); cpu[name].append(cs)
        timing_dispatch=serial_paths-sp
        expected_calls=(p.WARMUP+p.TIMED)*len(orders)
        assert timing_dispatch==parallel_paths-pp and sum(timing_dispatch.values())==expected_calls
        assert selector.helper_calls()-hc==expected_calls
        gains={label:p.engine.saving(wall[base],wall[arm]) for label,base,arm in (
            ('parallel_vs_native','native','parallel'),('parallel_vs_serial','serial','parallel'),
            ('serial_vs_native','native','serial'),('prerecorded_vs_native','native','known_indices'))}
        native=gains['parallel_vs_native']; guard=gains['parallel_vs_serial']
        row={'seed':seed,'raw_generated_sha256':expected,'native_same_slot_id_hash':rdigest,
             'audit_dispatch_both_guards':dict(audit_counts),'timing_dispatch_both_guards':dict(timing_dispatch),
             'audited_samples_exact':(p.WARMUP+p.TIMED)*(len(p.ARMS)-1),
             'timed_final_states_exact':len(orders)*len(p.ARMS),'paired_block_orders':orders,'one_min_placement_load':loads,
             'wall_samples_us_per_update':wall,'process_cpu_samples_us_per_update':cpu,
             'wall_medians_us':{arm:median(t) for arm,t in wall.items()},'contrasts':gains,
             'meets_all_registered_speed_rules':(native['clears_operational_jitter'] and
                 native['fraction_of_native_wall_median']>=0.05 and guard['clears_operational_jitter']),
             'affinity_after_audit':masks_after_audit,'affinity_after_timings':thread_masks(allowed,caller,helper)}
        report[str(seed)]=row
    return report


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=('smoke','run'))
    a.add_argument('--output',type=Path,required=True)
    args=a.parse_args(); out=args.output.resolve()
    lockpath=STAGE/'manifest.json'; lock=json.loads(lockpath.read_bytes())
    assert digest(STAGE/'candidate/proposed-timing-manifest.json')==lock['proposal_sha256']
    assert lock['protocol']==PROTOCOL
    receipt=placement(out,args.mode,lock)
    if args.mode=='run':
        assert os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_CPUS_PER_TASK')=='2'
    os.environ['KAM_TOP_FOUR_REFERENCE']=str(STAGE/'reference')
    sys.path.insert(0,str(STAGE/'candidate'))
    import probe_parallel as p
    assert digest(STAGE/'reference/manifest.json')==lock['original_reference_sha256']
    proposed=json.loads((STAGE/'candidate/proposed-timing-manifest.json').read_bytes())
    assert p.proposal()==proposed
    torch=p.torch
    observed={'python':platform.python_version(),'torch':str(torch.__version__),'numpy':p.np.__version__}
    assert observed==lock['runtime'], observed
    torch.set_num_interop_threads(1)
    p.engine.study.configure(2)
    assert not torch.cuda.is_available() and torch.get_num_threads()==2 and torch.get_num_interop_threads()==1
    assert torch.set_flush_denormal(False)
    torch.ones(262144).sigmoid_()
    caller,helper=receipt['cpu_mask']
    lib=out/'candidate'/'selector.so'
    with p.Selector(lib,helper) as selector:
        assert selector.observed_helper_cpu==helper
        os.sched_setaffinity(0,{caller})
        masks=thread_masks({caller,helper},caller,helper)
        serial,serial_paths=p.guard_with(selector.serial)
        parallel,parallel_paths=p.guard_with(selector.parallel)
        direct=p.direct(serial,parallel,(serial_paths,parallel_paths))
        worker=p.execution_fixtures(selector)
        assert worker['floating_environment_switch_fixture']=='passed'
        if args.mode=='smoke':
            local=p.matched_training(p.SMOKE_SEED,serial,parallel,lock['x86_smoke_updates'])
            rows=None; pass_all=None
        else:
            local=None
            rows=compare(p,out,proposed,serial,parallel,serial_paths,parallel_paths,selector,{caller,helper},caller,helper)
            pass_all=all(row['meets_all_registered_speed_rules'] for row in rows.values())
        summary={'protocol':PROTOCOL,'mode':args.mode,'manifest_sha256':digest(lockpath),'runtime':observed,
                 'placement':receipt,'linux_helper_cpu':helper,'linux_caller_cpu':caller,'thread_masks':masks,
                 'direct_fixture':direct,'worker_fixtures':worker,'local_fit_fixture':local,'rows':rows,
                 'all_seed_registered_speed_gate':pass_all,'selector_binary_sha256':digest(lib),
                 'selector_helper_completions':selector.helper_calls(),
                 'compiler':(out/'candidate/compiler.txt').read_text().strip()}
        write(out/'summary.json',summary)


if __name__=='__main__':
    main()
