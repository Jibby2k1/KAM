"""Shared readiness authentication and exact E229 snapshot/final metric helpers."""
import json
from math import exp, isfinite, log
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from run_generated_timing import decision, import_history, model
from source_qualify import HERE, LOCK, checked, digest, require, signature


FIT=HERE/'FIT_LOCK.json'
CELL_KEYS=('identity','query','key','both')
TAGS=tuple(f'{s}-{c}' for s in (229071,229079,229093) for c in CELL_KEYS)
FIELDS={'labels','nll','byte_perplexity','bits_per_byte','accuracy'}


def locks(fit_sha):
    fit=checked(FIT,fit_sha)
    cfg=checked(LOCK,fit['source_timing_lock_sha256'])
    require(fit['checkpoints']==cfg['fit_checkpoints'] and fit['checkpoints'][-1]==cfg['fit_steps'] and
            fit['required_terminal_count']==len(TAGS)==len(cfg['cells'])*len(cfg['seeds']) and
            fit['required_checkpoint_count']==len(TAGS)*len(fit['checkpoints']) and tuple(cfg['cells'])==CELL_KEYS,
            'Frozen fit or archive topology changed')
    return fit,cfg


def source_gate(path,pin,cfg,fit):
    s=checked(path,pin)
    require(s['study']==cfg['study'] and s['source_and_timing_lock_sha256']==fit['source_timing_lock_sha256'] and
            s['status']=='source-capacity-admitted-private' and s['archive_corpus_pins']==cfg['corpus'] and
            s['ld02_manifest_sha256']==cfg['ld02_manifest_sha256'] and s['old_registries_and_complete_ld02_roles_verified'] is True and
            s['ld02_panel_commitments_match'] is True and s['ld02_exact_extra_story_and_window_counts']==[384,384] and
            s['held_model_readable_array_written'] is False and s['source_roles_fit_dev_custodian_separated'] is True and
            s['model_or_historical_prediction_opened'] is False and s['no_held_release_tool_present'] is True and
            set(s['fresh_role_counts_and_commits'])=={'development','held'} and s['held_private_offset_plan_commitment'],
            'Native source roles or prior archive receipts did not qualify')
    for row in s['fresh_role_counts_and_commits'].values():
        require(row['capacity_gate_met'] is True and row['new_complete_stories_selected']==cfg['stories_per_panel'] and
                row['scored_labels']==cfg['stories_per_panel']*(cfg['story_window_bytes']-1),'Wrong fresh panel size')
    require(set(s['fit_ordered_train_stream_commitments'])=={str(k) for k in cfg['seeds']} and
            all(x['steps']==cfg['fit_steps'] and x['next_byte_labels']==cfg['fit_label_exposure']
                for x in s['fit_ordered_train_stream_commitments'].values()),'Wrong matched fit seed tape')
    return s


def timing_gate(path,pin,cfg,fit):
    r=checked(path,pin); env=cfg['timing']
    require(r['study']==cfg['study'] and r['lock_sha256']==fit['source_timing_lock_sha256'] and
            r['all_fit_corpus_and_evaluation_data_remained_closed'] is True and r['real_model_checkpoint_opened'] is False and
            r['synchronized_flash_sdpa_pytorch_backend']==env['force_sdpa_backend'] and
            r['runtime']=={k:env[k] for k in ('gpu','torch','cuda')} and r['application_elapsed_s']<=env['application_s'] and
            r['resource']==decision(r['cells'],cfg) and r['resource']['generated_admitted'] is True,
            'Generated BF16/Flash time and memory admission did not pass')
    require(len({p['initial_tensor_sha256'] for row in r['cells'].values() for p in row.values()})==1 and
            all(len(p['intervals'])==env['intervals'] and p['warm_steps']==env['warmup'] and
                all(v['steps']==env['steps_per_interval'] for v in p['intervals'])
                for row in r['cells'].values() for p in row.values()),'Generated timing tapes or fixed parameters differ')
    for p in r['cells'].values():
        note=p['streamed']['canary']
        require(all(note[k] is True for k in ('causal_future_mutation_bitwise_exact','visible_past_mutation_control_changed',
                'untreated_projection_bits_exact')) and 0<=note['max_active_relative_bf16_post_round_norm_error']<=env['norm_relative_gate'],
                'Generated norm and causal controls did not pass')
    return r


def admissible(args):
    fit,cfg=locks(args.fit_lock)
    require((args.source_sha,args.timing_sha)==(fit['accepted_source_readiness_sha256'],fit['accepted_timing_readiness_sha256']),
            'Readiness receipt is outside the frozen original pair')
    source=source_gate(args.source_receipt,args.source_sha,cfg,fit)
    timing=timing_gate(args.timing_receipt,args.timing_sha,cfg,fit)
    return fit,cfg,source,timing


def runtime(cfg):
    t=cfg['timing']
    require(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name()==t['gpu'] and
            torch.__version__==t['torch'] and torch.version.cuda==t['cuda'] and torch.cuda.is_bf16_supported(),
            'Only the physically admitted backend/runtime is allowed')
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    return {k:t[k] for k in ('gpu','torch','cuda','force_sdpa_backend')}


def make_model(legacy,cfg,cell,seed):
    return model(legacy,{**cfg,'timing':{**cfg['timing'],'seed':seed}},cell)


def panel(path,npypin,rawpin,rows):
    require(digest(path)==npypin,'Private panel container digest changed')
    out=np.load(path,mmap_mode='r',allow_pickle=False)
    require(out.dtype==np.uint8 and out.shape==(rows,129) and signature(out.tobytes())==rawpin,
            'Private row order, dtype or complete-story byte identity changed')
    return out


def snapshot(path,net,opt,seed,cell,step,pins,prefix,device):
    pending=path.with_suffix('.pending')
    state={'kind':'E229-fit-snapshot-v1','seed':seed,'cell':cell,'step':step,'pins':pins,'exposure':prefix,
           'model':net.state_dict(),'optimizer':opt.state_dict(),'torch_cpu_rng':torch.get_rng_state(),
           'torch_cuda_rng':torch.cuda.get_rng_state(device) if device=='cuda' else None}
    with pending.open('xb') as f:
        torch.save(state,f)
        f.flush(); os.fsync(f.fileno())
    require(not path.exists(),'Output state already exists')
    pending.replace(path)
    path.chmod(0o600)
    return {'checkpoint_sha256':digest(path),'checkpoint_bytes':path.stat().st_size}


def optimizer_age(opt,net,step):
    expected=len(list(net.parameters())) if step else 0
    return len(opt.state)==expected and {int(r['step']) for r in opt.state.values()}==({step} if step else set())


def read_snapshot(path,seed,cell,step,pins,prefix,pin):
    require(digest(path)==pin,'Checkpoint content differs at reload')
    x=torch.load(path,map_location='cpu',weights_only=True)
    require((x['kind'],x['seed'],x['cell'],x['step'],x['pins'],x['exposure'])==
            ('E229-fit-snapshot-v1',seed,cell,step,pins,prefix),'Checkpoint restoration inherited the wrong fit identity')
    return x


def load_snapshot(path,net,opt,seed,cell,step,pins,prefix,pin,device,restore_rng=False):
    x=read_snapshot(path,seed,cell,step,pins,prefix,pin)
    net.load_state_dict(x['model'],strict=True)
    opt.load_state_dict(x['optimizer'])
    require(optimizer_age(opt,net,step),'Reloaded optimizer slots do not have the exact age')
    if restore_rng:
        torch.set_rng_state(x['torch_cpu_rng'])
        if device=='cuda':
            torch.cuda.set_rng_state(x['torch_cuda_rng'],device)


@torch.inference_mode()
def score(net,rows,device,batch=16):
    from run_generated_timing import move

    nlls=[]; correct=[]
    net.eval()
    for i in range(0,len(rows),batch):
        source=rows[i:i+batch]
        x,y=move(source) if device=='cuda' else tuple(torch.from_numpy(v.copy()).long() for v in (source[:,:-1],source[:,1:]))
        with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
            z=net(x).float()
        loss=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').view_as(y)
        require(bool(torch.isfinite(loss).all()),'Nonfinite fixed-source byte loss')
        nlls.extend(loss.double().sum(1).cpu().tolist())
        correct.extend((z.argmax(-1)==y).sum(1).cpu().tolist())
    return np.asarray(nlls,dtype=np.float64),np.asarray(correct,dtype=np.int64)


def metric(nlls,correct,width=128):
    labels=len(nlls)*width
    nll=float(nlls.sum(dtype=np.float64))/labels
    return {'labels':labels,'nll':nll,'byte_perplexity':exp(nll),'bits_per_byte':nll/log(2),
            'accuracy':float(correct.sum())/labels}


def valid_metric(m,labels):
    return (set(m)==FIELDS and m['labels']==labels and all(isfinite(float(v)) for v in m.values()) and
            m['nll']>=0 and 0<=m['accuracy']<=1 and m['byte_perplexity']>=1 and abs(log(m['byte_perplexity'])-m['nll'])<1e-12 and
            abs(m['bits_per_byte']*log(2)-m['nll'])<1e-12)
