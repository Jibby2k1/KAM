"""Audit complete dev fits and separately materialize the exact held panel inside custody."""
from argparse import ArgumentParser
import json
from math import isfinite
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from fit_common import TAGS, admissible, read_snapshot, valid_metric
from run_fit import shared
from source_qualify import checked, digest, require, signature, write


def check_snapshot(path,cell,state,seed,step,pins,prefix,pin,fit):
    x=read_snapshot(path,seed,cell,step,pins,prefix,pin)
    params=x['model']; opt=x['optimizer']
    schema={name:(tuple(t.shape),t.dtype) for name,t in params.items()}
    require(sum(t.numel() for t in params.values())==state['parameter_count'] and
            params['lm_head.weight'].data_ptr()!=params['token_embedding.weight'].data_ptr() and
            all(t.dtype==torch.float32 and t.device.type=='cpu' for t in params.values()) and
            all(x[k].ndim==1 and x[k].numel()>0 and x[k].dtype==torch.uint8
                for k in ('torch_cpu_rng','torch_cuda_rng')),
            'Checkpoint parameter count, separate master weights, or saved random state changed')
    if state['model_schema'] is None:
        state['model_schema']=schema
    require(schema==state['model_schema'],'Checkpoint model state shapes or ordering changed')
    pg,=opt['param_groups']
    group=pg['params']; slots=opt['state']
    require(pg['lr']==fit['old_optimizer']['lr'] and pg['weight_decay']==fit['old_optimizer']['weight_decay'] and
            len(group)==len(set(group))==len(params) and set(slots)==(set(group) if step else set()) and
            all(set(p)=={'step','exp_avg','exp_avg_sq'} and int(p['step'])==step and
                p['exp_avg'].dtype==p['exp_avg_sq'].dtype==torch.float32 and
                p['exp_avg'].shape==p['exp_avg_sq'].shape==t.shape
                for a,t in zip(group,params.values(),strict=True) if (p:=slots.get(a)) is not None),
            'Checkpoint optimizer configuration or exact state age changed')


def validate_fits(root,pins,source,cfg,fit):
    wanted=set(cfg['seeds'])
    require({p.name for p in root.glob('seed-*') if p.is_dir()}=={f'seed-{s}' for s in wanted},
            'Exactly three complete fixed seed directories required')
    cells=cfg['cells']; env={k:cfg['timing'][k] for k in ('gpu','torch','cuda','force_sdpa_backend')}
    cap=cfg['timing']['peak_allocated_or_reserved_bytes']; roles=source['fresh_role_counts_and_commits']
    expected_dev=roles['development']['scored_labels']
    roster=[]; seed_hashes=set(); count=0
    layout={'parameter_count':cfg['model'][-1],'model_schema':None}
    for seed in cfg['seeds']:
        base=root/f'seed-{seed}'
        sp=base/'seed-terminal.json'
        term=json.loads(sp.read_bytes())
        source_tape=source['fit_ordered_train_stream_commitments'][str(seed)]
        for_seed={**pins,'development_raw_sha256':roles['development']['ordered_uint8_rows_sha256'],
                  'train_starts_sha256':source_tape['ordered_starts_file_sha256']}
        require(term['study']==fit['fit_study'] and term['status']=='complete' and term['seed']==seed and
                term['execution_order']==fit['execution_order'][str(seed)] and term['held_plan_or_rows_opened'] is False and
                term['pins']==for_seed and term['runtime']==env and 0<term['application_seconds']<=fit['fit_application_s'] and
                set(term['per_cell_terminal_sha256'])==set(cells) and {p.name for p in base.iterdir() if p.is_dir()}==set(cells),
                'Missing complete fixed seed or incorrect development custody envelope')
        seed_hashes.add(term['initial_tensor_sha256'])
        prefix_identity=None
        for cell in cells:
            child=base/cell
            tp=term['per_cell_terminal_sha256'][cell]
            d=checked(child/'terminal.json',tp)
            require(d['status']=='complete' and (d['seed'],d['cell'])==(seed,cell) and d['pins']==for_seed and d['runtime']==env and
                    d['held_plan_or_rows_opened'] is False and d['outputs_are_development_only'] is True and
                    d['physical_optimizer_steps']==cfg['fit_steps'] and d['train_labels']==cfg['fit_label_exposure'] and
                    d['fit_train_stream_sha256']==source_tape['ordered_train_window_stream_sha256'] and
                    d['initial_tensor_sha256']==term['initial_tensor_sha256'] and max(d['peak'].values())<=cap,
                    'A cell missed training fidelity or source binding')
            records=d['ages']
            require([r['step'] for r in records]==fit['checkpoints'] and
                    {p.name for p in child.glob('checkpoint-*.pt')}=={f'checkpoint-{x}.pt' for x in fit['checkpoints']},
                    'Missing an exact fixed age artifact')
            for r in records:
                k=r['step']; p=child/f'checkpoint-{k}.pt'
                require(p.stat().st_size==r['checkpoint_bytes'] and
                        r['train_byte_labels']==k*cfg['batch']*(cfg['story_window_bytes']-1) and valid_metric(r['development'],expected_dev) and
                        all(isfinite(r[a]) and r[a]>=0 for a in ('train_interval_seconds','development_seconds','checkpoint_seconds')),
                        'Checkpoint bytes, source label exposure or absolute dev metrics do not match')
                check_snapshot(p,cell,layout,seed,k,for_seed,r['train_window_prefix_sha256'],r['checkpoint_sha256'],fit)
                count+=1
            controls=[r['train_window_prefix_sha256'] for r in records]
            require(controls[0]==sha256().hexdigest() and controls[-1]==d['fit_train_stream_sha256'],
                    'Wrong initial/final exposure fingerprints')
            if prefix_identity is None:
                prefix_identity=controls
            require(controls==prefix_identity and d['train_loop_wall_seconds']>0 and
                    abs(d['train_loop_wall_seconds']-sum(r['train_interval_seconds'] for r in records))<1e-6 and
                    isfinite(d['train_labels_per_loop_second']) and
                    abs(d['train_labels_per_loop_second']*d['train_loop_wall_seconds']-cfg['fit_label_exposure'])<1e-6,
                    'Unequal matched prefix exposure or timing')
            roster.append({'tag':f'{seed}-{cell}','seed':seed,'cell':cell,'initial_tensor_sha256':term['initial_tensor_sha256'],
                           'terminal_sha256':tp,'final_checkpoint_sha256':records[-1]['checkpoint_sha256'],
                           'final_prefix_sha256':controls[-1],'pins':for_seed,
                           'train_labels_per_loop_second':d['train_labels_per_loop_second'],'peak':d['peak'],
                           'development_curve':[{'step':r['step'],'training_labels':r['train_byte_labels'],**r['development']} for r in records]})
    require(len(seed_hashes)==len(wanted) and [r['tag'] for r in roster]==list(TAGS) and count==fit['required_checkpoint_count'],
            'Final ordered 12-cell and 84-artifact stage checks failed')
    return roster,count


def fit_release(path,pin,pins,source,cfg,fit):
    x=checked(path,pin)
    require(x['study']==fit['fit_study'] and x['status']=='twelve-complete-fits-held-release-eligible' and
            x['pins']==pins and x['checkpoint_files_verified']==fit['required_checkpoint_count'] and
            x['serialized_states_verified'] is True and
            x['no_held_opened_at_fit_audit'] is True and x['same_held_offset_plan_sha256']==source['held_private_offset_plan_commitment'] and
            x['final_age']==cfg['fit_steps'] and [w['tag'] for w in x['ordered_cells']]==list(TAGS) and
            all(w['tag']==f"{w['seed']}-{w['cell']}" for w in x['ordered_cells']),
            'No exact complete fixed-order fit release')
    return x


def precheck(a):
    fit,cfg,source,_=admissible(a)
    pins={'source_receipt_sha256':a.source_sha,'timing_receipt_sha256':a.timing_sha,'fit_lock_sha256':a.fit_lock}
    return fit,cfg,source,pins


def audit(a):
    fit,cfg,s,pins=precheck(a)
    rows,n=validate_fits(a.fit_root,pins,s,cfg,fit)
    reference={r['seed']:r['train_labels_per_loop_second'] for r in rows if r['cell']=='identity'}
    ratios={r['tag']:r['train_labels_per_loop_second']/reference[r['seed']] for r in rows}
    receipt={'study':fit['fit_study'],'status':'twelve-complete-fits-held-release-eligible','pins':pins,
             'checkpoint_files_verified':n,'serialized_states_verified':True,'no_held_opened_at_fit_audit':True,
             'same_held_offset_plan_sha256':s['held_private_offset_plan_commitment'],
             'final_age':cfg['fit_steps'],'ordered_cells':rows,'training_throughput_ratio_to_same_seed_identity':ratios}
    print(write(a.output,receipt))


def release(a):
    fit,cfg,s,pins=precheck(a)
    fit_release(a.fit_release,a.fit_release_sha,pins,s,cfg,fit) # Verify before any held plan or corpus read.
    p=a.source_receipt.parent/'custodian-unreleased-held-plan'/'held-replay-plan-private.json'
    private=checked(p,s['held_private_offset_plan_commitment'])
    m=s['fresh_role_counts_and_commits']['held']
    require(private['study']==cfg['study'] and private['lock_sha256']==fit['source_timing_lock_sha256'] and
            private['expected_source_split']=='test' and private['release_requires_separate_complete_fit_receipt_for_all_twelve_cells'] is True and
            private['source_file_sha256']==cfg['corpus']['test'][2] and private['ordered_held_rows_sha256']==m['ordered_uint8_rows_sha256'] and
            private['row_width']==cfg['story_window_bytes'],'Wrong private held plan')
    offsets=private['private_ordered_offsets']; width=private['row_width']
    require(len(offsets)==len(set(offsets))==cfg['stories_per_panel'] and all(type(x) is int and x>=0 for x in offsets) and
            signature(np.asarray(offsets,dtype='<i8').tobytes())==m['ordered_private_offsets_sha256'] and
            all(b-a>=width for a,b in zip(sorted(offsets),sorted(offsets)[1:])), 'Wrong held source order, count or disjointness')
    n,declared,h=cfg['corpus']['test']
    source=(a.corpus/n).read_bytes()
    require(len(source)==declared and signature(source)==h and max(offsets)+width<=len(source),'Held source changed after fit')
    by=[source[i:i+width] for i in offsets]; raw=b''.join(by)
    require(len(set(by))==cfg['stories_per_panel'] and signature(raw)==m['ordered_uint8_rows_sha256'],'Wrong exact held array')
    a.output.mkdir(mode=0o700)
    matrix=a.output/'held.npy'
    with matrix.open('xb') as f:
        np.save(f,np.frombuffer(raw,dtype=np.uint8).reshape(-1,width),allow_pickle=False)
    matrix.chmod(0o600)
    print(write(a.output/'held-wire-receipt.json',{'study':fit['fit_study'],'status':'sealed-private-held-after-twelve-fits',
           'pins':pins,'fit_release_sha256':a.fit_release_sha,'rows':len(by),'width':width,
           'raw_held_sha256':signature(raw),'private_npy_sha256':digest(matrix),'all_fit_cells_complete_before_any_held_materialization':True,
           'model_scores_opened':False}))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    q=p.add_subparsers(dest='act',required=True)
    for mode in ('audit','release'):
        t=q.add_parser(mode); shared(t)
        t.add_argument('--output',type=Path,required=True)
        if mode=='audit':
            t.add_argument('--fit-root',type=Path,required=True)
        else:
            for key in ('fit-release','corpus'):
                t.add_argument('--'+key,type=Path,required=True)
            t.add_argument('--fit-release-sha',required=True)
    a=p.parse_args()
    (audit if a.act=='audit' else release)(a)
