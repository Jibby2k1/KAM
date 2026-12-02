"""Open an authenticated private final eval role after the sealed complete fit roster."""
from argparse import ArgumentParser
from gc import collect
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from fit_common import CELL_KEYS,load_snapshot,make_model,metric,panel,runtime,score
from held_release import fit_release,precheck
from run_fit import shared
from run_generated_timing import cuda_peak,import_history
from source_qualify import checked,digest,require,write


def reduce(nll,correct,cfg,fit):
    seeds=cfg['seeds']; n=cfg['stories_per_panel']; w=cfg['story_window_bytes']-1
    require(nll.shape==correct.shape==(len(seeds),4,n) and np.isfinite(nll).all() and (nll>=0).all() and
            np.isfinite(correct).all() and (correct>=0).all() and (correct<=w).all(),
            'Fixed story/seed/cell denominator changed')
    absolute={str(seed):{name:metric(nll[i,j],correct[i,j],w) for j,name in enumerate(CELL_KEYS)}
              for i,seed in enumerate(seeds)}
    l=nll/w
    effects={'identity_minus_both':l[:,0]-l[:,3],'identity_minus_query':l[:,0]-l[:,1],
             'identity_minus_key':l[:,0]-l[:,2],'query_minus_both':l[:,1]-l[:,3],
             'key_minus_both':l[:,2]-l[:,3],'signed_factorial_loss_interaction':l[:,3]-l[:,1]-l[:,2]+l[:,0]}
    p=fit['primary']; count=p['bootstrap_draws']; rng=np.random.default_rng(p['bootstrap_seed'])
    ix=rng.integers(0,n,size=(count,n))
    estimates={}
    for name,arr in effects.items():
        paired=arr.mean(0)
        pos=int((arr.mean(1)>0).sum())
        estimates[name]={'fixed_seed_mean':float(paired.mean()),'by_seed':{str(k):float(v) for k,v in zip(seeds,arr.mean(1),strict=True)},
                         'shared_story_bootstrap95_conditional_on_fixed_seeds':np.quantile(paired[ix].mean(1),[.025,.975]).tolist(),
                         'positive_seed_count':pos}
    primary=estimates['identity_minus_both']
    ci=primary['shared_story_bootstrap95_conditional_on_fixed_seeds']
    promoted=(primary['fixed_seed_mean']>=p['minimum_positive_nll_gain'] and ci[0]>0 and
              primary['positive_seed_count']>=p['minimum_positive_seed_count'])
    return {'held_absolute_by_fixed_fit':absolute,'held_fixed_seed_effects':estimates,'primary_material_gate_passed':bool(promoted),
            'frozen_primary_gate':p,'held_stories':n,'held_labels_per_fit':n*w,'bootstrap_resampling_unit':'one complete story per held window'}


def main(a):
    start=monotonic()
    require(not a.output.exists() and a.output.parent.is_dir(),'Held aggregate requires a fresh output path')
    fit,cfg,s,pins=precheck(a)
    frozen=fit_release(a.fit_release,a.fit_release_sha,pins,s,cfg,fit)
    w=checked(a.wire_receipt,a.wire_sha)
    require(w['study']==fit['fit_study'] and w['status']=='sealed-private-held-after-twelve-fits' and w['pins']==pins and
            w['fit_release_sha256']==a.fit_release_sha and w['rows']==cfg['stories_per_panel'] and
            w['width']==cfg['story_window_bytes'] and w['raw_held_sha256']==s['fresh_role_counts_and_commits']['held']['ordered_uint8_rows_sha256'] and
            w['all_fit_cells_complete_before_any_held_materialization'] is True and w['model_scores_opened'] is False,
            'Held panel not bound to the complete source and fit release')
    env=runtime(cfg)
    legacy=import_history(a.history,a.ld02,cfg)
    cap=cfg['timing']['peak_allocated_or_reserved_bytes']
    records=frozen['ordered_cells']; endpoint=cfg['fit_steps']
    files=[a.fit_root/f"seed-{row['seed']}"/row['cell']/f'checkpoint-{endpoint}.pt' for row in records]
    require(all(digest(path)==row['final_checkpoint_sha256'] for path,row in zip(files,records,strict=True)),
            'A fixed final checkpoint changed since release')
    data=panel(a.wire_receipt.parent/'held.npy',w['private_npy_sha256'],w['raw_held_sha256'],cfg['stories_per_panel'])
    collected=[]; exact=[]; audit_tables={}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for path,row in zip(files,records,strict=True):
            require(monotonic()-start<=fit['held_scoring_application_s'],'Held scoring exceeded booked scope')
            torch.cuda.reset_peak_memory_stats()
            seed,cell=row['seed'],row['cell']
            net,opt,identity=make_model(legacy,cfg,cell,seed)
            require(identity==row['initial_tensor_sha256'],'Frozen seed initialization cannot be reproduced')
            load_snapshot(path,net,opt,seed,cell,endpoint,row['pins'],row['final_prefix_sha256'],row['final_checkpoint_sha256'],'cuda')
            torch.cuda.synchronize()
            before=monotonic()
            n,c=score(net,data,'cuda',cfg['batch'])
            torch.cuda.synchronize()
            peak=cuda_peak()
            require(max(peak.values())<=cap,'Held allocator exceeded scope')
            collected.append(n); exact.append(c)
            audit_tables[row['tag']]={'held_forward_wall_s':monotonic()-before,'peak':peak,'exact_final_state_reloaded':True}
            del net,opt
            collect(); torch.cuda.empty_cache()
    elapsed=monotonic()-start
    require(elapsed<=fit['held_scoring_application_s'],'Held scoring exceeded booked scope')
    shape=(len(cfg['seeds']),4,cfg['stories_per_panel'])
    result=reduce(np.stack(collected).reshape(shape),np.stack(exact).reshape(shape),cfg,fit)
    print(write(a.output,{'study':fit['fit_study'],'status':'sealed-final-held-complete','pins':pins,'runtime':env,
           'fit_release_sha256':a.fit_release_sha,'held_wire_receipt_sha256':a.wire_sha,
           'exact_ordered_fits':[r['tag'] for r in records],'held_evaluated_only_at_final_age':endpoint,
           'held_rows_scores_or_weights_persisted':False,'per_checkpoint_runtime_checks':audit_tables,
           'fit_dev_curves_and_throughputs_are_in_the_sealed_fit_release':True,'application_elapsed_s':elapsed,**result}))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__); shared(p)
    for name in ('history','ld02','fit-root','fit-release','wire-receipt','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--fit-release-sha',required=True); p.add_argument('--wire-sha',required=True)
    main(p.parse_args())
