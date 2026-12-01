"""Private CPU stage for shared-split modular-pair coverage at equal label exposure."""
import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = Path('/private/tmp/kam-dec01-public.qux912')
HELPERS = REPO/'scripts/replay_inputs/modular_smallprime_fourier'
PLAN_PIN = 'c21d68e89846cfab261d020b746784fa86e167960e1cf2e42f292755c585ee98'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open('x',encoding='utf-8') as handle:
        handle.write(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')


def run_setup():
    assert digest(ROOT/'protocol.json')==PLAN_PIN
    p=read(ROOT/'protocol.json')
    for path,key in ((HELPERS/'fit_study.py','public_smaller_model_helper_sha256'),
                     (HELPERS/'intervene.py','public_fourier_helper_sha256'),
                     (REPO/'scripts/kam_modular_addition_dynamics.py','public_reference_runner_sha256'),
                     (REPO/'kam/memory/sparse_kam.py','public_sparse_bank_sha256')):
        assert digest(path)==p[key]
    sys.path.insert(0,str(HELPERS))
    import fit_study as base
    reference=base.configured_runtime(p)
    return p,base,reference


def hash_array(x):
    return sha256(np.asarray(x,dtype='<i8').tobytes()).hexdigest()


def permuter(seed):
    return np.random.Generator(np.random.PCG64(seed))


def groups(p):
    out=np.asarray([(a,b) for a in range(p['prime']) for b in range(a,p['prime'])],dtype=np.int64)
    frozen=out[permuter(p['global_split_seed']).permutation(len(out))]
    total=p['pool_groups']+p['development_groups']
    pool,dev,final=np.split(frozen,[p['pool_groups'],total])
    sets=[{tuple(pair) for pair in x.tolist()} for x in (pool,dev,final)]
    assert [len(x) for x in sets]==[396,50,50]
    assert sum(map(len,sets))==len(set.union(*sets))==496
    return pool,dev,final


def low_mask(p,pool,seed):
    rng=permuter(seed+p['sampling_seed_offsets']['low_membership'])
    answers=pool.sum(axis=1)%p['prime']
    nond=pool[:,0]<pool[:,1]
    categories={y:iter(rng.permutation(np.flatnonzero((answers==y)&nond))[:-2]) for y in range(p['prime'])}
    needs=p['pool_groups']-p['low_groups']
    picked=[]
    while len(picked)<needs:
        before=len(picked)
        for residue in rng.permutation(p['prime']):
            option=next(categories[int(residue)],None)
            if option is not None:
                picked.append(int(option))
                if len(picked)==needs:
                    break
        assert len(picked)>before
    assert len(set(picked))==needs
    held=np.ones(len(pool),dtype=bool)
    held[picked]=False
    assert held.sum()==p['low_groups'] and not (~held&~nond).any()
    assert min(np.bincount(answers[held&nond],minlength=p['prime']))>=2
    return held


def sampling(p,pool,data,seed):
    x,y,g=(item.numpy() for item in data)
    low=low_mask(p,pool,seed)
    allowed=low[g]
    degrees=np.sign(x[:,1]-x[:,0])
    stream=p['batch_size']*p['maximum_total_steps']
    high_rng=permuter(seed+p['sampling_seed_offsets']['high_cycle'])
    high=np.concatenate([high_rng.permutation(len(x)) for _ in range((stream+len(x)-1)//len(x))])[:stream]
    low_seq=high.copy()
    missing=np.flatnonzero(~allowed[high])
    replacements=permuter(seed+p['sampling_seed_offsets']['low_replacement'])
    for label in range(p['prime']):
        for orient in (-1,1):
            at=missing[(y[high[missing]]==label)&(degrees[high[missing]]==orient)]
            if not len(at):
                continue
            menu=np.flatnonzero(allowed&(y==label)&(degrees==orient))
            assert len(menu)>=2
            cycles=np.concatenate([replacements.permutation(menu) for _ in range((len(at)+len(menu)-1)//len(menu))])
            low_seq[at]=cycles[:len(at)]
    assert allowed[low_seq].all() and (low_seq[allowed[high]]==high[allowed[high]]).all()
    assert (low_seq[missing]!=high[missing]).all()
    assert np.array_equal(y[high],y[low_seq]) and np.array_equal(degrees[high],degrees[low_seq])
    assert len(np.unique(g[high[:len(x)]]))==p['pool_groups']
    assert len(np.unique(g[low_seq[:len(x)]]))==p['low_groups']
    assert np.array_equal(np.bincount(y[high]),np.bincount(y[low_seq]))
    indices={'high':high.reshape(-1,p['batch_size']),'low':low_seq.reshape(-1,p['batch_size'])}
    meta={'low_unordered_group_list_sha256':hash_array(pool[low]),
          'train_sequences_by_coverage_sha256':{k:hash_array(code) for k,code in indices.items()},
          'shared_label_order_sha256':hash_array(y[high]),'shared_orientation_order_sha256':hash_array(degrees[high]),
          'same_low_membership_event_alignment_count':len(high)-len(missing),'substitution_events':len(missing),
          'distinct_ordered_training_rows_by_coverage':{'high':len(x),'low':int(allowed.sum())},
          'fit_groups_by_coverage':{'high':p['pool_groups'],'low':p['low_groups']},
          'first_cycle_covers_every_registered_fit_group_in_both_conditions':True}
    return indices,low,meta


def freeze(p,base,reference):
    tiny=p['toy_preflight']
    prime=tiny['prime']
    pairs=np.asarray([(a,b) for a in range(prime) for b in range(a,prime)],dtype=np.int64)
    x,y,_=base.materialize(prime,pairs)
    weight=np.exp(2j*np.pi*np.arange(prime)/prime)
    scores=(weight[x[:,0].numpy()]*weight[x[:,1].numpy()])[:,None]*weight.conjugate()
    assert np.array_equal(scores.real.argmax(axis=1),y.numpy())
    models,parameters=base.model_pair(reference,p,820931,prime)
    timings={}
    for arm,model in models.items():
        optimizer=base.make_optimizer(model,p)
        for _ in range(tiny['warmup']):
            base.step(model,optimizer,x[:128],y[:128])
        start=perf_counter()
        for _ in range(tiny['timed_steps_each_arm']):
            cost=base.step(model,optimizer,x[:128],y[:128])
        timings[arm]=(perf_counter()-start)/tiny['timed_steps_each_arm']
        assert torch.isfinite(cost)
    secs=sum(timings.values())*2*len(p['fit_seeds'])*p['maximum_total_steps']
    passed=secs<=tiny['ceiling_projected_cpu_serial_seconds']
    preflight={'plan_sha256':PLAN_PIN,'trainer_sha256':digest(Path(__file__)), 'torch':torch.__version__,
        'host_machine':platform.machine(),'torch_threads':torch.get_num_threads(),'toy_prime':prime,'toy_exact_rows':len(y),
        'toy_parameter_counts':parameters,'mean_step_seconds_by_arm':timings,
        'projected_serial_twelve_fit_seconds':secs,'passed':passed,'fresh_p31_scores_or_fit_checkpoints_read':0}
    write(ROOT/'preflight-receipt.json',preflight)
    print(f'Toy fit preflight {"passed" if passed else "missed"}; projected serial 12-fit CPU time {secs:.1f}s.',flush=True)
    if not passed:
        return
    pool,dev,final=groups(p)
    fit=base.materialize(p['prime'],pool)
    phases={}
    previous_counts=None
    for seed in p['fit_seeds']:
        _,_,exposure=sampling(p,pool,fit,seed)
        models,counts=base.model_pair(reference,p,seed,p['prime'])
        assert previous_counts is None or previous_counts==counts
        previous_counts=counts
        with torch.no_grad():
            diff=float((models['T1'](fit[0])-models['K1'](fit[0])).abs().max())
        assert diff<=p['model']['max_initial_logit_difference']
        phases[str(seed)]={**exposure,'initial_high_fit_logit_gap':diff}
    assert len({row['low_unordered_group_list_sha256'] for row in phases.values()})==len(p['fit_seeds'])
    write(ROOT/'frozen-manifest.json',{'protocol':p['protocol'],'plan_sha256':PLAN_PIN,'trainer_sha256':digest(Path(__file__)),
          'preflight_receipt_sha256':digest(ROOT/'preflight-receipt.json'), 'torch':torch.__version__,
          'torch_threads':torch.get_num_threads(),'starting_parameter_counts':previous_counts,
          'unordered_groups_sha256':dict(zip(('pool','development','final'),map(hash_array,(pool,dev,final)),strict=True)),
          'exposure_by_paired_fit_seed':phases, 'final_examples_or_labels_materialized':False})
    print('Matched label and orientation sequences and the grouped final boundary frozen.',flush=True)


def manifest(p):
    file=ROOT/'frozen-manifest.json'
    m=read(file)
    assert m['protocol']==p['protocol'] and m['plan_sha256']==PLAN_PIN
    assert m['trainer_sha256']==digest(Path(__file__))
    assert m['preflight_receipt_sha256']==digest(ROOT/'preflight-receipt.json')
    assert m['torch']==torch.__version__ and m['torch_threads']==torch.get_num_threads()
    assert not m['final_examples_or_labels_materialized']
    return m,digest(file)


def condition_list(p):
    return list(product(p['fit_seeds'],p['coverage_levels'],p['paired_arms']))


def weight_path(seed,coverage,arm,age):
    return ROOT/f'checkpoint-{seed}-{coverage}-{arm}-{age}.pt'


def fit_path(seed,coverage,arm):
    return ROOT/f'fit-{seed}-{coverage}-{arm}.json'


def train(p,base,reference,seed,level,arm):
    lock,pin=manifest(p)
    pool,development,final=groups(p)
    assert list(map(hash_array,(pool,development,final)))==list(lock['unordered_groups_sha256'][phase] for phase in ('pool','development','final'))
    high=base.materialize(p['prime'],pool)
    dev=base.materialize(p['prime'],development)
    schedule,lower,exposure=sampling(p,pool,high,seed)
    shared=lock['exposure_by_paired_fit_seed'][str(seed)]
    assert all(shared[name]==value for name,value in exposure.items())
    fit=high if level=='high' else base.materialize(p['prime'],pool[lower])
    models,counts=base.model_pair(reference,p,seed,p['prime'])
    assert counts==lock['starting_parameter_counts']
    model=models[arm]
    optimizer=base.make_optimizer(model,p)
    trace={0:{'fit':base.score(model,fit),'development':base.score(model,dev)}}
    checkpoints={}
    start=perf_counter()
    for ordinal,row in enumerate(schedule[level],1):
        idx=torch.from_numpy(row)
        base.step(model,optimizer,high[0][idx],high[1][idx])
        if ordinal in p['validation_ages']:
            trace[ordinal]={'fit':base.score(model,fit),'development':base.score(model,dev)}
            assert all(np.isfinite(row['mean_group_nll']) for row in trace[ordinal].values())
            print(f'Seed {seed} {level}/{arm} reached frozen age {ordinal}.',flush=True)
        if ordinal in p['final_snapshot_ages']:
            name=weight_path(seed,level,arm,ordinal)
            with name.open('xb') as handle:
                torch.save({'binding':(seed,level,arm,ordinal,pin),'weights':model.state_dict()},handle)
            checkpoints[ordinal]=digest(name)
    assert {int(state['step']) for state in optimizer.state.values()}=={p['maximum_total_steps']}
    assert set(trace)==set(p['validation_ages']) and set(checkpoints)==set(p['final_snapshot_ages'])
    write(fit_path(seed,level,arm),{'protocol':p['protocol'],'plan_sha256':PLAN_PIN,'frozen_manifest_sha256':pin,
              'seed':seed,'coverage':level,'arm':arm,'parameters':counts[arm],
              'trained_updates':p['maximum_total_steps'],'matched_label_exposures':int(schedule[level].size),
              'coverage_specific_exposure_order_sha256':exposure['train_sequences_by_coverage_sha256'][level],
              'ordered_labels_and_orientation_pins':[exposure['shared_label_order_sha256'],exposure['shared_orientation_order_sha256']],
              'fit_and_development_ages':trace,'checkpoint_sha256_by_ordinal':checkpoints,
              'seconds_optimizer_and_checkpoint_diagnostics':perf_counter()-start,'final_examples_or_labels_materialized':False})


if __name__=='__main__':
    os.umask(0o077)
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('mode',choices=('freeze','fit'))
    arg.add_argument('--index',type=int,choices=range(12))
    args=arg.parse_args()
    plan,base,ref=run_setup()
    if args.mode=='freeze':
        freeze(plan,base,ref)
    else:
        train(plan,base,ref,*condition_list(plan)[args.index])
