"""Private CPU feasibility and fixed-exposure small-prime fit stage."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
REPO = Path('/private/tmp/kam-dec01-public.qux912')
PLAN_PIN = 'ffbf646607726c3d0ba382cdab41546cd7fa686c6874c88ca2fb7bfd64d6e0bf'


def hash_bytes(body):
    return sha256(body).hexdigest()


def file_hash(path):
    return hash_bytes(path.read_bytes())


def write_json(path, record):
    payload=(json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf-8')
    with path.open('xb') as output:
        output.write(payload)
    return hash_bytes(payload)


def read(path):
    return json.loads(path.read_bytes())


def read_plan():
    assert file_hash(ROOT/'protocol.json')==PLAN_PIN
    plan=read(ROOT/'protocol.json')
    assert file_hash(REPO/'scripts/kam_modular_addition_dynamics.py')==plan['public_reference_runner_sha256']
    assert file_hash(REPO/'kam/memory/sparse_kam.py')==plan['public_sparse_bank_sha256']
    return plan


def configured_runtime(plan):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    sys.path.insert(0,str(REPO/'scripts'))
    import kam_modular_addition_dynamics as reference
    reference.WIDTH=plan['model']['width']
    reference.HEADS=plan['model']['heads']
    reference.SUPPORTS=plan['model']['bank_supports']
    return reference


def array_hash(table):
    return hash_bytes(np.asarray(table,dtype='<i8').tobytes())


def split_groups(plan, seed):
    p=plan['prime']
    all_groups=np.asarray([(a,b) for a in range(p) for b in range(a,p)],dtype=np.int64)
    permutation=np.random.Generator(np.random.PCG64(seed+plan['split_seed_offset'])).permutation(len(all_groups))
    fit,dev,final=np.split(all_groups[permutation],[347,421])
    assert [len(x) for x in (fit,dev,final)]==[347,74,75]
    unique=[{tuple(row) for row in x.tolist()} for x in (fit,dev,final)]
    assert len(set.union(*unique))==len(all_groups)==496
    assert not any(unique[i]&unique[j] for i,j in ((0,1),(0,2),(1,2)))
    return fit,dev,final


def materialize(p,groups):
    rows,targets,owners=[],[],[]
    for group,(a,b) in enumerate(groups.tolist()):
        assert 0<=a<=b<p
        for first,second in [(a,b)] if a==b else [(a,b),(b,a)]:
            rows.append((first,second,p))
            targets.append((first+second)%p)
            owners.append(group)
    x,y,g=(torch.tensor(v,dtype=torch.int64) for v in (rows,targets,owners))
    assert torch.equal((x[:,0]+x[:,1]).remainder(p),y)
    for a,b in groups.tolist():
        assert sum((x[:,0].eq(a)&x[:,1].eq(b)).tolist())==1
        assert sum((x[:,0].eq(b)&x[:,1].eq(a)).tolist())==1
    return x,y,g


def model_pair(reference,plan,seed,p):
    model=plan['model']
    width,hidden,extra=model['width'],model['base_hidden'],model['bank_supports']
    k1=reference.GrokkingDecoder(seed,'K1',modulus=p)
    t1=reference.GrokkingDecoder(seed,'T1',modulus=p)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+320711)
        k1.ff_in=nn.Linear(width,hidden,bias=False)
        k1.ff_out=nn.Linear(hidden,width,bias=False)
        t1.ff_in=nn.Linear(width,hidden+extra,bias=False)
        t1.ff_out=nn.Linear(hidden+extra,width,bias=False)
    with torch.no_grad():
        t1.ff_in.weight[:hidden].copy_(k1.ff_in.weight)
        t1.ff_out.weight[:,:hidden].copy_(k1.ff_out.weight)
        t1.ff_out.weight[:,hidden:].zero_()
    arms={'T1':t1,'K1':k1}
    counts={name:sum(var.numel() for var in m.parameters()) for name,m in arms.items()}
    assert abs(counts['K1']-counts['T1'])/counts['K1']<model['max_relative_parameter_difference']
    assert k1.bank.config.top_k==model['bank_top_k']
    return arms,counts


def make_optimizer(model,plan):
    schedule=plan['optimizer']
    return torch.optim.AdamW(model.parameters(),lr=schedule['learning_rate'],betas=tuple(schedule['betas']),
                             weight_decay=schedule['weight_decay'],fused=False,foreach=False)


def step(model,optimizer,inputs,gold):
    optimizer.zero_grad(set_to_none=True)
    loss=F.cross_entropy(model(inputs),gold)
    loss.backward()
    optimizer.step()
    return loss.detach()


def group_values(logits, gold, group):
    per_row=F.cross_entropy(logits,gold,reduction='none').double()
    passed=logits.argmax(-1).eq(gold)
    groups=int(group.max())+1
    size=torch.bincount(group,minlength=groups)
    misses=torch.zeros(groups,dtype=torch.int64).index_add_(0,group,(~passed).to(torch.int64))
    loss=torch.zeros(groups,dtype=torch.float64).index_add_(0,group,per_row)/size
    return loss,misses.eq(0)


@torch.no_grad()
def score(model, split):
    x,y,groups=split
    values=model(x)
    loss,correct=group_values(values,y,groups)
    return {'mean_group_nll':float(loss.mean()),'strict_group_accuracy':float(correct.double().mean()),
            'row_accuracy':float(values.argmax(-1).eq(y).double().mean()),'groups':len(correct),'rows':len(x)}


def sequence(plan,seed,count):
    length=plan['total_steps']*plan['batch_size']
    generator=np.random.Generator(np.random.PCG64(seed+15601720))
    stream=np.concatenate([generator.permutation(count) for _ in range((length+count-1)//count)])[:length]
    assert np.array_equal(np.sort(stream[:count]),np.arange(count))
    return stream.reshape(plan['total_steps'],plan['batch_size'])


def preflight(plan,reference):
    small=plan['toy_preflight']
    p=small['prime']
    seed=820931
    toy=np.asarray([(a,b) for a in range(p) for b in range(a,p)],dtype=np.int64)
    x,y,groups=materialize(p,toy)
    phase=2*np.pi*np.arange(p)/p
    a,b=[phase[x[:,i].numpy()] for i in range(2)]
    product=np.cos(a+b)[:,None]*np.cos(phase)+np.sin(a+b)[:,None]*np.sin(phase)
    assert np.array_equal(product.argmax(1),y.numpy())
    controls,counts=model_pair(reference,plan,seed,p)
    with torch.no_grad():
        difference=float((controls['T1'](x)-controls['K1'](x)).abs().max())
    assert difference<=plan['model']['max_initial_logit_difference']
    stats={}
    for name,model in controls.items():
        optimizer=make_optimizer(model,plan)
        feed=x[:plan['batch_size']],y[:plan['batch_size']]
        for _ in range(small['warmup_each_arm']):
            step(model,optimizer,*feed)
        start=perf_counter()
        for _ in range(small['iterations_each_arm']):
            cost=step(model,optimizer,*feed)
        elapsed=perf_counter()-start
        assert torch.isfinite(cost)
        stats[name]=elapsed/small['iterations_each_arm']
    projected=sum(stats.values())*plan['total_steps']*len(plan['fit_seeds'])
    passed=projected<=small['max_projected_serial_all_fit_seconds']
    record={'protocol_sha256':PLAN_PIN,'runner_sha256':file_hash(Path(__file__)), 'toy_prime':p,
            'toy_groups':int(groups.max())+1,'toy_exact_analytic_rows':len(y),'toy_parameter_counts':counts,
            'toy_maximum_initial_score_gap':difference,'threads_per_fit':torch.get_num_threads(),
            'torch':torch.__version__,'host_machine':platform.machine(),
            'mean_seconds_per_step':stats,'serial_full_fit_seconds_projection':projected,
            'preflight_passed':passed,'fresh_31_phase_data_read':False}
    write_json(ROOT/'preflight-receipt.json',record)
    print(f'Private p=13 CPU preflight {"passed" if passed else "missed"}. Projected six-fit serial time {projected:.1f}s.')
    if not passed:
        return
    panels={}
    planned_counts=None
    for s in plan['fit_seeds']:
        fit,dev,final=split_groups(plan,s)
        training=materialize(plan['prime'],fit)
        qualification=materialize(plan['prime'],dev)
        assert len(training[1].unique())==plan['prime']
        shared=sequence(plan,s,len(training[0]))
        arms,pc=model_pair(reference,plan,s,plan['prime'])
        with torch.no_grad():
            diff=float((arms['T1'](training[0])-arms['K1'](training[0])).abs().max())
        assert diff<=plan['model']['max_initial_logit_difference']
        assert planned_counts is None or planned_counts==pc
        planned_counts=pc
        panels[str(s)]={'groups_fit':array_hash(fit),'groups_development':array_hash(dev),'groups_final':array_hash(final),
                       'fit_rows':len(training[0]),'dev_rows':len(qualification[0]),
                       'shared_training_order_sha256':array_hash(shared),'maximum_initial_score_gap':diff}
    assert len({r['groups_final'] for r in panels.values()})==len(plan['fit_seeds'])
    write_json(ROOT/'frozen-fit-manifest.json',{
        'protocol':plan['protocol'],'plan_sha256':PLAN_PIN,'runner_sha256':file_hash(Path(__file__)),
        'preflight_sha256':file_hash(ROOT/'preflight-receipt.json'), 'model_parameter_counts':planned_counts,
        'phases_by_fit_seed':panels,'final_features_or_labels_materialized':False,
        'torch':torch.__version__,'threads_per_fit':torch.get_num_threads(),
    })


def verify_manifest(plan):
    path=ROOT/'frozen-fit-manifest.json'
    lock=read(path)
    assert lock['protocol']==plan['protocol'] and lock['plan_sha256']==PLAN_PIN
    assert lock['runner_sha256']==file_hash(Path(__file__))
    assert lock['preflight_sha256']==file_hash(ROOT/'preflight-receipt.json')
    assert read(ROOT/'preflight-receipt.json')['preflight_passed']
    assert lock['torch']==torch.__version__ and lock['threads_per_fit']==torch.get_num_threads()
    return lock, file_hash(path)


def train(plan,reference,seed,arm):
    seal,manifest_pin=verify_manifest(plan)
    fit_groups,dev_groups,final_groups=split_groups(plan,seed)
    commitment=seal['phases_by_fit_seed'][str(seed)]
    assert list(map(array_hash,(fit_groups,dev_groups,final_groups)))==[commitment['groups_'+name] for name in ('fit','development','final')]
    fit,dev=[materialize(plan['prime'],groups) for groups in (fit_groups,dev_groups)]
    batches=sequence(plan,seed,len(fit[0]))
    assert array_hash(batches)==commitment['shared_training_order_sha256']
    models,counts=model_pair(reference,plan,seed,plan['prime'])
    assert counts==seal['model_parameter_counts']
    model=models[arm]
    optimizer=make_optimizer(model,plan)
    ages={0:{'training':score(model,fit),'development':score(model,dev)}}
    started=perf_counter()
    for ordinal,raw_batch in enumerate(batches,start=1):
        batch=torch.from_numpy(raw_batch)
        step(model,optimizer,fit[0][batch],fit[1][batch])
        if ordinal in plan['learning_checkpoints']:
            ages[ordinal]={'training':score(model,fit),'development':score(model,dev)}
            assert all(np.isfinite(q['mean_group_nll']) for q in ages[ordinal].values())
            print(f'Paired p=31 seed {seed}, {arm} reached fixed age {ordinal}.',flush=True)
    assert set(ages)==set(plan['learning_checkpoints'])
    last_steps={int(value['step']) for value in optimizer.state.values()}
    assert last_steps=={plan['total_steps']}
    elapsed=perf_counter()-started
    checkpoint=ROOT/f'checkpoint-{seed}-{arm}.pt'
    with checkpoint.open('xb') as output:
        torch.save({'seed':seed,'arm':arm,'manifest_sha256':manifest_pin,'weights':model.state_dict()},output)
    write_json(ROOT/f'fit-{seed}-{arm}.json',{
        'protocol':plan['protocol'],'manifest_sha256':manifest_pin,'seed':seed,'arm':arm,'checkpoint_sha256':file_hash(checkpoint),
        'shared_training_order_sha256':commitment['shared_training_order_sha256'],'parameters':counts[arm],
        'matched_optimizer_updates':plan['total_steps'],'matched_training_labels':plan['total_steps']*plan['batch_size'],
        'final_features_or_labels_materialized':False,'cpu_seconds_training_and_metric_checks':elapsed,'ages':ages,
    })


if __name__=='__main__':
    os.umask(0o077)
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('preflight','train'))
    cli.add_argument('--index',type=int,choices=range(6))
    cli=cli.parse_args()
    protocol=read_plan()
    implementation=configured_runtime(protocol)
    if cli.mode=='preflight':
        preflight(protocol,implementation)
    else:
        seed,arm=[(s,a) for s in protocol['fit_seeds'] for a in protocol['ordered_arms']][cli.index]
        train(protocol,implementation,seed,arm)
