"""Exercise generated fit continuation, real serialized envelopes, and fail-closed release."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import held_release
from context_qk import install
from fit_common import CELL_KEYS, FIT, admissible, load_snapshot, metric, score, snapshot
from run_generated_timing import param_pin
from score_held import reduce
from source_qualify import digest, signature, write


def tiny(seed,cell):
    from kam.transformer.config import TransformerConfig
    from kam.transformer.decoder import ModernDecoder
    torch.manual_seed(seed)
    cfg=TransformerConfig(d_model=8,n_heads=2,n_layers=1,d_ff=12,vocab_size=256,max_seq_len=128)
    net=install(ModernDecoder(cfg),cell)
    return net,torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.1)


def update(net,opt,rows):
    a=torch.from_numpy(rows.copy()).long()
    opt.zero_grad(set_to_none=True)
    z=net(a[:,:-1]).flatten(0,1)
    loss=F.cross_entropy(z,a[:,1:].flatten())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    opt.step()
    return loss.detach()


def resumes(root):
    rng=np.random.default_rng(41)
    tape=rng.integers(0,256,size=(4,2,17),dtype=np.uint8)
    probes=rng.integers(0,256,size=(3,129),dtype=np.uint8)
    pins={'fixture':'generated'}
    initial=set()
    for c in CELL_KEYS:
        net,opt=tiny(5,c)
        initial.add(param_pin(net))
        for raw in tape[:2]:
            update(net,opt,raw)
        path=root/f'generated-{c}.pt'
        saved=snapshot(path,net,opt,5,c,2,pins,'gen','cpu')
        first_expected=torch.rand(5)
        continuation=[update(net,opt,row) for row in tape[2:]]
        nll,correct=score(net,probes,'cpu',2)
        restored,restored_opt=tiny(273,c)
        load_snapshot(path,restored,restored_opt,5,c,2,pins,'gen',saved['checkpoint_sha256'],'cpu',True)
        assert torch.equal(first_expected,torch.rand(5))
        assert all(torch.equal(loss,update(restored,restored_opt,row)) for loss,row in zip(continuation,tape[2:],strict=True))
        assert param_pin(net)==param_pin(restored)
        re_nll,re_correct=score(restored,probes,'cpu',2)
        assert np.array_equal(nll,re_nll) and np.array_equal(correct,re_correct)
        first,second=opt.state_dict(),restored_opt.state_dict()
        assert first['param_groups']==second['param_groups']
        assert all(torch.equal(x,second['state'][i][k]) for i,p in first['state'].items() for k,x in p.items())
        try:
            load_snapshot(path,restored,restored_opt,6,c,2,pins,'gen',saved['checkpoint_sha256'],'cpu',True)
        except ValueError as err:
            assert 'wrong fit identity' in str(err)
        else:
            raise AssertionError('Checkpoint seed identity could be changed')
    assert len(initial)==1


def terminal(root,source,cfg,fit,pins):
    env={k:cfg['timing'][k] for k in ('gpu','torch','cuda','force_sdpa_backend')}
    dev=source['fresh_role_counts_and_commits']['development']
    curves=metric(np.full(dev['scored_labels']//128,128.),np.full(dev['scored_labels']//128,64))
    for seed in cfg['seeds']:
        base=root/f'seed-{seed}'
        base.mkdir()
        tape=source['fit_ordered_train_stream_commitments'][str(seed)]
        seedpins={**pins,'development_raw_sha256':dev['ordered_uint8_rows_sha256'],
                  'train_starts_sha256':tape['ordered_starts_file_sha256']}
        by={}
        for cell in CELL_KEYS:
            child=base/cell
            child.mkdir()
            net,opt=tiny(seed,cell)
            initial=param_pin(net)
            records=[]
            for j,age in enumerate(fit['checkpoints']):
                if j==1:
                    update(net,opt,np.zeros((1,17),dtype=np.uint8))
                for p in opt.state.values():
                    p['step'].fill_(age)
                prefix=([sha256().hexdigest()]+[signature(str(n).encode()) for n in fit['checkpoints'][1:-1]]+
                        [tape['ordered_train_window_stream_sha256']])[j]
                state={'kind':'E229-fit-snapshot-v1','seed':seed,'cell':cell,'step':age,'pins':seedpins,'exposure':prefix,
                       'model':net.state_dict(),'optimizer':opt.state_dict(),'torch_cpu_rng':torch.get_rng_state(),
                       'torch_cuda_rng':torch.arange(1,5,dtype=torch.uint8)}
                file=child/f'checkpoint-{age}.pt'
                torch.save(state,file)
                records.append({'step':age,'checkpoint_bytes':file.stat().st_size,'checkpoint_sha256':digest(file),
                                'train_byte_labels':age*cfg['batch']*128,'development':curves,
                                'train_interval_seconds':float(j>0),'development_seconds':0.,'checkpoint_seconds':0.,
                                'train_window_prefix_sha256':prefix})
            by[cell]=write(child/'terminal.json',{'status':'complete','seed':seed,'cell':cell,'pins':seedpins,'runtime':env,
              'held_plan_or_rows_opened':False,'outputs_are_development_only':True,'physical_optimizer_steps':cfg['fit_steps'],
              'train_labels':cfg['fit_label_exposure'],'fit_train_stream_sha256':tape['ordered_train_window_stream_sha256'],
              'initial_tensor_sha256':initial,'peak':{'allocated':1024,'reserved':2048},'ages':records,
              'train_loop_wall_seconds':6.,'train_labels_per_loop_second':cfg['fit_label_exposure']/6})
        write(base/'seed-terminal.json',{'study':fit['fit_study'],'status':'complete','seed':seed,
           'execution_order':fit['execution_order'][str(seed)],'held_plan_or_rows_opened':False,'pins':seedpins,
           'runtime':env,'application_seconds':30.,'per_cell_terminal_sha256':by,'initial_tensor_sha256':initial})


def custody(root,fit,cfg,source,pins,args):
    net,_=tiny(1,'identity')
    generated={**cfg,'model':[*cfg['model'][:-1],sum(p.numel() for p in net.parameters())]}
    terminal(root,source,generated,fit,pins)
    out=root/'authorized-test-fixture-release.json'
    with patch.object(held_release,'precheck',return_value=(fit,generated,source,pins)),redirect_stdout(StringIO()):
        held_release.audit(SimpleNamespace(fit_root=root,output=out))
    seal=held_release.fit_release(out,digest(out),pins,source,generated,fit)
    assert seal['checkpoint_files_verified']==84 and len(seal['ordered_cells'])==12
    t=root/'seed-229071'/'identity'/'checkpoint-123.pt'
    t.rename(t.with_suffix('.off'))
    try:
        held_release.validate_fits(root,pins,source,generated,fit)
    except ValueError as err:
        assert 'fixed age' in str(err)
    else:
        raise AssertionError('Missing checkpoint admitted')
    t.with_suffix('.off').rename(t)
    forged=root/'forged-receipt.json'
    write(forged,{**seal,'ordered_cells':seal['ordered_cells'][:-1]})
    deny=SimpleNamespace(**vars(args),fit_release=forged,fit_release_sha=digest(forged))
    try:
        held_release.release(deny)
    except ValueError as err:
        assert 'fixed-order fit release' in str(err)
    else:
        raise AssertionError('Incomplete roster accessed a held source')
    t.write_bytes(b'explicitly generated mismatched checkpoint bytes')
    try:
        held_release.validate_fits(root,pins,source,generated,fit)
    except ValueError as err:
        assert 'Checkpoint bytes' in str(err) or 'content differs' in str(err)
    else:
        raise AssertionError('Modified checkpoint admitted')


def intervals(cfg,fit):
    n=cfg['stories_per_panel']; w=cfg['story_window_bytes']-1
    u=np.linspace(2,4,n)
    a=np.broadcast_to(u,(3,4,n)).copy()
    a[:,1]-=.01; a[:,2]-=.02
    a[:,3]-=np.asarray([.05,.04,-.02])[:,None]
    matched=reduce(a*w,np.zeros_like(a),cfg,fit)
    e=matched['held_fixed_seed_effects']
    assert matched['primary_material_gate_passed'] and e['identity_minus_both']['positive_seed_count']==2
    np.testing.assert_allclose(e['identity_minus_both']['fixed_seed_mean'],.07/3,atol=1e-14)
    np.testing.assert_allclose(e['signed_factorial_loss_interaction']['fixed_seed_mean'],.02/3,atol=1e-14)
    assert e['identity_minus_both']['shared_story_bootstrap95_conditional_on_fixed_seeds'][0]>0
    a[:,3]=a[:,0]-.005
    assert not reduce(a*w,np.zeros_like(a),cfg,fit)['primary_material_gate_passed']
    a[:,3]=a[:,0]-np.asarray([.08,0.,0.])[:,None]
    assert not reduce(a*w,np.zeros_like(a),cfg,fit)['primary_material_gate_passed']


def main(args):
    sys.path.insert(0,str(args.history))
    actual=SimpleNamespace(fit_lock=digest(FIT),source_receipt=args.safe/'qualified-source/source-qualification.json',
        timing_receipt=args.safe/'generated-timing/generated-timing-admission.json')
    actual.source_sha=digest(actual.source_receipt)
    actual.timing_sha=digest(actual.timing_receipt)
    fit,cfg,src,_=admissible(actual)
    pins={'fit_lock_sha256':actual.fit_lock,'source_receipt_sha256':actual.source_sha,'timing_receipt_sha256':actual.timing_sha}
    torch.set_num_threads(1)
    with TemporaryDirectory() as scratch,sdpa_kernel(SDPBackend.MATH):
        root=Path(scratch)
        resumes(root)
        custody(root,fit,cfg,src,pins,actual)
        intervals(cfg,fit)
    receipt={'passed':True,'scope':'generated tiny CPU tensors and pre-authorized positive capacity/timing aggregate schemas only',
        'anchors':pins,'scoped_cpu_torch':torch.__version__,'identical_cpu_initial_tensor_hashes_four_cells':True,
        'exact_save_restore_rng_optimizer_subsequent_updates_and_final_scores_four_cells':True,
        'twelve_complete_generated_cells_and_84_real_serialized_generated_envelopes':True,
        'missing_or_modified_checkpoint_and_incomplete_forged_fit_release_rejected':True,
        'synthetic_interaction_bootstrap_shared_pairing_and_gate_sign_fixture':True,
        'native_source_tapes_roles_checkpoints_and_outcomes_opened':False}
    print(write(args.output,receipt))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('history','safe','output'):
        p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
