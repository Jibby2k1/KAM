#!/usr/bin/env python3
"""Fit matched TinyShakespeare residuals, qualify on dev, then score sealed test."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import kam
from kam.transformer.config import TransformerConfig
from kam.transformer.decoder import ModernDecoder
import kam_native_support_fixture as fixture

PROTOCOL = 'kam-ld06-public-native-support-v1'
CODE = Path(__file__).resolve()
REPO = Path(kam.__file__).resolve().parents[1]
SEEDS = (119231,119233,119237,119243,119251)
ARMS = ('top_four','local_mlp')
STEPS = (128,256,384,512)
SMOKE_STEPS = (4,16)
BATCH = 8
CACHED_BATCH = 32
DEPTH,HEADS,FFN = 1,4,96
AMBIENT_DIRECTION_COUNT = 4
BOOTSTRAP = 20000
BOOT_SEED = 119257
DONOR_FLOOR, CHANGE_FLOOR, DEGENERACY_CEILING = .95,.25,.01
NLL_FLOOR, MIN_SIGN = .01,4
WIDTH = fixture.WIDTH


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle,'sha256').hexdigest()


def hash_bytes(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write_json(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.part')
    temporary.write_text(json.dumps(payload,sort_keys=True,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def write_state(path,payload):
    temporary = path.with_suffix(path.suffix+'.part')
    torch.save(payload,temporary)
    temporary.replace(path)
    return digest(path)


def source_pins():
    return {'runner_sha256':digest(CODE),'source_fixture_sha256':digest(Path(fixture.__file__)),
            'package_sha256':{str(p.relative_to(REPO)):digest(p) for p in sorted((REPO/'kam').rglob('*.py'))}}


def runtime():
    return {'python':platform.python_version(),'torch':torch.__version__,
            'numpy':np.__version__,'cpu_threads':torch.get_num_threads()}


def configure(threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')


def schedule(stage,seed,n,steps):
    stream = 1 if stage=='backbone' else 2
    rng = np.random.default_rng(np.random.SeedSequence([119259,stream,seed]))
    needed = steps*BATCH
    draws = [rng.permutation(n) for _ in range((needed+n-1)//n)]
    return np.concatenate(draws)[:needed].astype('<i8').reshape(steps,BATCH)


def materialize(source,work):
    raw = source.read_bytes()
    assert hash_bytes(raw)==fixture.SOURCE_SHA256
    reference = fixture.source_report(source)
    _all, groups, _speakers, _limit = fixture.split_docs(raw)
    text = {key:b'\x00'.join(raw[doc.start:doc.stop] for doc in eligible) for key,eligible in groups.items()}
    panel_pins = {}
    for split,docs in groups.items():
        dir_ = work/'panels'/split
        dir_.mkdir(parents=True,exist_ok=True)
        samples,meta,identities = fixture.lock_panel(raw,docs,{k:v for k,v in text.items() if k!=split},split,return_speakers=True)
        assert meta['ordered_129_byte_sha256']==reference['panels'][split]['ordered_129_byte_sha256']
        assert len(samples)==reference['panels'][split]['complete_speech_windows']
        speakers = {identity:i for i,identity in enumerate(sorted(set(identities)))}
        speaker_idx = np.asarray([speakers[k] for k in identities],dtype='<i8')
        windows_file = dir_/'windows.npy'
        speaker_file = dir_/'speakers.npy'
        np.save(windows_file,samples,allow_pickle=False)
        np.save(speaker_file,speaker_idx,allow_pickle=False)
        panel_pins[split] = {'windows_npy_sha256':digest(windows_file),'speaker_npy_sha256':digest(speaker_file),
                             'speaker_groups':len(speakers),'rows':len(samples),'targets':len(samples)*WIDTH,
                             'ordered_window_sha256':meta['ordered_129_byte_sha256'],
                             'conditional_donor_sha256':reference['panels'][split].get('conditional_donor_sha256')}
    return panel_pins,reference


def freeze(source,work):
    panel_pins,reference = materialize(source,work)
    invariant = fixture.fixture() | fixture.frozen_decoder_fixture()
    invariant.pop('maximum_absolute_chord_error')
    invariant.pop('tokens_with_different_ordered_route')
    source = source_pins()
    plans = {
        str(seed):{name:hash_bytes(schedule(name,seed,panel_pins['fit']['rows'],STEPS[-1]).tobytes())
                   for name in ('backbone','branch')} for seed in SEEDS
    }
    write_json(work/'manifest.json',{'protocol':PROTOCOL,'sources':source,'dataset':reference,'panels':panel_pins,
        'seeds':SEEDS,'arms':ARMS,'width':WIDTH,'batch':BATCH,'checkpoints':STEPS,'steps_per_phase':STEPS[-1],
        'same_input_schedule_branch_sha256':plans,'fit_precision':'FP32 CPU, deterministic algorithms',
        'configured_optimizer':{'optimizer':'AdamW','backbone_lr':.002,'branch_lr':.001,'weight_decay':.01,'clip_norm':1},
        'causal_precision':'FP64 frozen readout with FP32 native selected IDs and weights held fixed',
        'trained_parameter_count_per_branch':invariant['exact_matched_trainable_parameters'],
        'common_backbone_parameter_count':invariant['frozen_backbone_parameter_count'],'cpu_invariants':invariant,
        'thresholds':{'donor_coverage':DONOR_FLOOR,'min_changed_set':CHANGE_FLOOR,'max_degenerate':DEGENERACY_CEILING,
                      'nll_delta_nats_per_byte':NLL_FLOOR,'min_favorable_seed_signs':MIN_SIGN,'draws':BOOTSTRAP},
        'test_release':'require a separate development-only seal authenticating every complete fit receipt',
        'report_scope':'paired fit seed and speaker cluster bootstrap; speaker-held-out TinyShakespeare only'})


def locked_study(work):
    path = work/'manifest.json'
    lock = read(path)
    if lock['protocol']!=PROTOCOL or lock['sources']!=source_pins():
        raise ValueError('frozen source lock does not match imported package and runner')
    if (lock['seeds'],lock['arms'],lock['checkpoints']) != (list(SEEDS),list(ARMS),list(STEPS)):
        raise ValueError('fit seeds, arms or ages differ from declaration')
    return path,lock


def panel(directory,lock):
    windows = directory/'windows.npy'
    speakers = directory/'speakers.npy'
    assert digest(windows)==lock['windows_npy_sha256'] and digest(speakers)==lock['speaker_npy_sha256']
    seq = np.load(windows,allow_pickle=False)
    groups = np.load(speakers,allow_pickle=False)
    assert seq.shape==(lock['rows'],WIDTH+1) and seq.dtype==np.uint8
    assert groups.shape==(lock['rows'],) and np.array_equal(np.unique(groups),np.arange(lock['speaker_groups']))
    assert hash_bytes(seq.tobytes())==lock['ordered_window_sha256']
    return seq,groups


def make_backbone(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return ModernDecoder(TransformerConfig(d_model=fixture.MODEL_DIM,n_layers=DEPTH,n_heads=HEADS,d_ff=FFN,
                                               vocab_size=256,max_seq_len=WIDTH,dropout=0))


def make_branches(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+119263)
        bank,mlp,count = fixture.capacity_matched(key_seed=seed+119267)
    return dict(zip(ARMS,(bank,mlp),strict=True)),count


@torch.no_grad()
def contextual_states(model,current):
    captured = []
    handle = model.final_norm.register_forward_pre_hook(lambda _,args:captured.append(args[0].detach().contiguous()))
    first_prediction = None
    try:
        for data in current.split(CACHED_BATCH):
            prediction = model(data)
            if first_prediction is None:
                first_prediction = prediction
    finally:
        handle.remove()
    reconstructed = model.lm_head(model.final_norm(captured[0]))
    assert torch.equal(reconstructed,first_prediction)
    hidden = torch.cat(captured).contiguous()
    assert hidden.shape[:2]==current.shape
    return hidden


def nll(logits,targets):
    return F.cross_entropy(logits.flatten(0,1),targets.flatten())


def train_loop(module, example, labels, use, indices, *, lr, ages, on_checkpoint):
    optimizer = torch.optim.AdamW(module.parameters(),lr=lr,weight_decay=.01)
    train_time = write_time = 0.
    for step,row in enumerate(indices,1):
        started = perf_counter()
        index = torch.from_numpy(row)
        optimizer.zero_grad(set_to_none=True)
        loss = nll(use(example[index]),labels[index])
        if not torch.isfinite(loss):
            raise FloatingPointError('encountered non-finite fit loss')
        loss.backward()
        nnorm = torch.nn.utils.clip_grad_norm_(module.parameters(),1.)
        if not torch.isfinite(nnorm):
            raise FloatingPointError('encountered non-finite fit gradients')
        optimizer.step()
        train_time += perf_counter()-started
        if step in ages:
            started = perf_counter()
            on_checkpoint(step)
            write_time += perf_counter()-started
    targets = len(indices)*BATCH*WIDTH
    return {'steps':len(indices),'labels':targets,'optimizer_seconds':train_time,
            'optimizer_labels_per_second':targets/train_time,'checkpoint_serialization_seconds':write_time}


def fit(work,fit_dir,seed,threads,*,smoke=False):
    configure(threads)
    manifest,lock = locked_study(work)
    identity = digest(manifest)
    phase = 'smoke' if smoke else 'fit'
    if seed not in SEEDS:
        raise ValueError('unregistered seed')
    run = work/phase/str(seed)
    run.mkdir(parents=True,exist_ok=True)
    if (run/'fit-receipt.json').exists():
        validate_fit(work,identity,seed,smoke=smoke)
        return
    samples,_groups = panel(fit_dir,lock['panels']['fit'])
    ages = SMOKE_STEPS if smoke else STEPS
    if smoke:
        samples = samples[:32]
    current = torch.from_numpy(samples[:,:-1].copy()).long()
    target = torch.from_numpy(samples[:,1:].copy()).long()
    fit_order = schedule('backbone',seed,len(samples),ages[-1])
    branch_order = schedule('branch',seed,len(samples),ages[-1])
    schedule_pins = {'backbone':hash_bytes(fit_order.tobytes()),'branch':hash_bytes(branch_order.tobytes())}
    if not smoke:
        assert schedule_pins==lock['same_input_schedule_branch_sha256'][str(seed)]
    base = make_backbone(seed).train()
    assert sum(p.numel() for p in base.parameters())==lock['common_backbone_parameter_count']
    basic = train_loop(base,current,target,base,fit_order,lr=.002,ages=(),on_checkpoint=lambda _i:None)
    base.zero_grad(set_to_none=True)
    base.eval().requires_grad_(False)
    saved_at = perf_counter()
    backbone_pin = write_state(run/'backbone.pt',{'manifest_sha256':identity,'phase':phase,'seed':seed,
                                'steps':ages[-1],'weight':base.state_dict()})
    base_save_seconds = perf_counter()-saved_at
    begin = perf_counter()
    states = contextual_states(base,current)
    frozen_capture = perf_counter()-begin
    records = {}
    branches,count = make_branches(seed)
    assert count==lock['trained_parameter_count_per_branch']
    for name,branch in branches.items():
        checkpoint_hashes = {}
        head = lambda h:base.lm_head(base.final_norm(h+branch(h)))
        assert torch.equal(head(states[:2]),base.lm_head(base.final_norm(states[:2])))
        def checkpoint(age):
            path = run/f'{name}-{age}.pt'
            checkpoint_hashes[str(age)] = write_state(path,{'manifest_sha256':identity,'phase':phase,'seed':seed,
                                                           'arm':name,'step':age,'weight':branch.state_dict()})
        timings = train_loop(branch,states,target,head,branch_order,lr=.001,ages=ages,on_checkpoint=checkpoint)
        assert all(p.grad is None for p in base.parameters())
        check_base = torch.load(run/'backbone.pt',weights_only=True,map_location='cpu')['weight']
        assert all(torch.equal(value,check_base[key]) for key,value in base.state_dict().items())
        records[name] = {'checkpoint_sha256':checkpoint_hashes,'fit':timings,
                         'gate_changed_from_zero':bool(branch.gate.scale.detach().item()!=0)}
    write_json(run/'fit-receipt.json',{'protocol':PROTOCOL,'phase':phase,'manifest_sha256':identity,'seed':seed,
        'backbone_sha256':backbone_pin,'backbone':basic,'backbone_serialization_seconds':base_save_seconds,
        'frozen_fit_feature_replay_seconds':frozen_capture,'fit_source_windows_sha256':lock['panels']['fit']['windows_npy_sha256'],
        'fit_only':True,'data_order_sha256':schedule_pins,'branches':records,'runtime':runtime()})
    validate_fit(work,identity,seed,smoke=smoke)


def validate_fit(work,identity,seed,*,smoke=False):
    phase = 'smoke' if smoke else 'fit'
    path = work/phase/str(seed)
    receipt_file = path/'fit-receipt.json'
    receipt = read(receipt_file)
    assert (receipt['protocol'],receipt['phase'],receipt['manifest_sha256'],receipt['seed'],receipt['fit_only']) == (
        PROTOCOL,phase,identity,seed,True)
    ages = SMOKE_STEPS if smoke else STEPS
    assert receipt['backbone']['steps']==ages[-1] and receipt['backbone']['labels']==ages[-1]*BATCH*WIDTH
    assert digest(path/'backbone.pt')==receipt['backbone_sha256']
    assert set(receipt['branches'])==set(ARMS)
    for name,branch in receipt['branches'].items():
        assert branch['fit']['steps']==ages[-1] and branch['fit']['labels']==ages[-1]*BATCH*WIDTH
        assert set(map(int,branch['checkpoint_sha256']))==set(ages)
        assert all(digest(path/f'{name}-{n}.pt')==stamp for n,stamp in branch['checkpoint_sha256'].items())
    return path,receipt,digest(receipt_file)


def restore(work,identity,seed,*,smoke=False):
    phase = 'smoke' if smoke else 'fit'
    path,record,_sig = validate_fit(work,identity,seed,smoke=smoke)
    step = SMOKE_STEPS[-1] if smoke else STEPS[-1]
    base = make_backbone(seed).eval().requires_grad_(False)
    checkpoint = torch.load(path/'backbone.pt',weights_only=True,map_location='cpu')
    assert (checkpoint['manifest_sha256'],checkpoint['phase'],checkpoint['seed'],checkpoint['steps']) == (identity,phase,seed,step)
    base.load_state_dict(checkpoint['weight'],strict=True)
    branches,_ = make_branches(seed)
    for arm,net in branches.items():
        state = torch.load(path/f'{arm}-{step}.pt',weights_only=True,map_location='cpu')
        assert (state['manifest_sha256'],state['phase'],state['seed'],state['arm'],state['step']) == (identity,phase,seed,arm,step)
        net.load_state_dict(state['weight'],strict=True)
        net.eval()
    return base,branches,record


def build_donors(seq,expected_pin):
    current = seq[:,:-1].ravel()
    pos = np.tile(np.arange(WIDTH),len(seq))
    doc = np.repeat(np.arange(len(seq)),WIDTH)
    mapping,eligible,buckets = fixture.donor_indices(current,pos,doc,fixture.DONOR_SEED)
    if expected_pin is not None:
        assert hash_bytes(mapping.astype('<i8').tobytes()+eligible.tobytes())==expected_pin
    return mapping,eligible,buckets


def read_values(bank,ids,weights):
    values = bank.experts.values.detach().double()
    return bank.gate.scale.detach().double()*(weights.unsqueeze(-1)*values[ids]).sum(dim=1)


@torch.no_grad()
def intervene(bank,hidden,donors,seed):
    mapping,eligible,buckets = donors
    shape = hidden.shape
    features = hidden.reshape(-1,shape[-1])
    route = bank.route(features,return_diagnostics=False)
    ids,weights = route.indices,route.weights.double()
    after = ids[mapping]
    native = read_values(bank,ids,weights)
    raw = read_values(bank,after,weights)
    original_output = bank(features)
    torch.testing.assert_close(native,original_output.double(),rtol=2.e-6,atol=2.e-7)
    # Simultaneous relabel of values and addresses preserves the exact gathered sequence.
    pi = (torch.arange(fixture.SUPPORTS)+19)%fixture.SUPPORTS
    values = bank.experts.values.detach().double()
    relabeled = torch.empty_like(values)
    relabeled[pi] = values
    relabel_out = bank.gate.scale.detach().double()*(weights.unsqueeze(-1)*relabeled[pi[ids]]).sum(1)
    assert torch.equal(relabel_out,native)
    unedited,ambient_zero,identical = fixture.angle_control(native,native,torch.Generator().manual_seed(119273))
    assert torch.equal(unedited,native) and torch.equal(ambient_zero,native) and not bool(identical.any())
    altered,ambient,displaced = None,[],None
    for i in range(AMBIENT_DIRECTION_COUNT):
        gen = torch.Generator().manual_seed(119279+seed*41+i)
        shifted,direction,usable = fixture.angle_control(native,raw,gen)
        if altered is not None:
            assert torch.equal(altered,shifted) and torch.equal(displaced,usable)
        altered,displaced = shifted,usable
        ambient.append(direction.reshape(shape))
    assert altered is not None and displaced is not None
    kept = torch.from_numpy(eligible)
    assert torch.equal(altered[~kept],native[~kept])
    changed_order = (after!=ids).any(1)
    changed_set = (after.sort(1).values!=ids.sort(1).values).any(1)
    denomin = int(eligible.sum())
    if not denomin:
        raise ValueError('zero condition-matched donors')
    allocated = 0.
    address = ids.numpy()
    copied = after.numpy()
    magnitude = weights.numpy()
    for docrows in buckets.values():
        sub = np.asarray(docrows)
        assert np.array_equal(np.sort(address[sub],axis=0),np.sort(copied[sub],axis=0))
        mass_a = np.bincount(address[sub].ravel(),weights=magnitude[sub].ravel(),minlength=fixture.SUPPORTS)
        mass_b = np.bincount(copied[sub].ravel(),weights=magnitude[sub].ravel(),minlength=fixture.SUPPORTS)
        allocated += float(np.abs(mass_b-mass_a).sum())
    chord = (altered-native).norm(dim=1)
    controls = {'predeclared_donor_coverage':float(eligible.mean()),
        'ordered_route_changed_fraction_on_eligible':float(changed_order[kept].double().mean()),
        'unordered_route_changed_fraction_on_eligible':float(changed_set[kept].double().mean()),
        'degenerate_changed_route_fraction_on_eligible':float((changed_order & ~displaced & kept).sum().item()/denomin),
        'weighted_address_mass_tv_by_group':allocated/(2*len(eligible)),
        'conditional_ordered_address_histograms_preserved':True,'unchanged_read_exact':True,
        'match_native_residual_norm_and_ambient_chord':True,
        'mean_eligible_matched_displacement':float(chord[kept].mean())}
    conditions = {'native':native.reshape(shape),'donor':altered.reshape(shape),'ambient':ambient}
    return conditions,controls


def qualifies(controls):
    return (controls['predeclared_donor_coverage']>=DONOR_FLOOR and
            controls['unordered_route_changed_fraction_on_eligible']>=CHANGE_FLOOR and
            controls['degenerate_changed_route_fraction_on_eligible']<=DEGENERACY_CEILING and
            controls['conditional_ordered_address_histograms_preserved'] and
            controls['unchanged_read_exact'] and controls['match_native_residual_norm_and_ambient_chord'])


def seal(work,dev_dir,threads):
    configure(threads)
    manifest,lock = locked_study(work)
    identity = digest(manifest)
    starts = perf_counter()
    seq,_groups = panel(dev_dir,lock['panels']['development'])
    inputs = torch.from_numpy(seq[:,:-1].copy()).long()
    donors = build_donors(seq,lock['panels']['development']['conditional_donor_sha256'])
    pairs,receipts = {},{}
    for seed in SEEDS:
        _path,_r,pin = validate_fit(work,identity,seed)
        receipts[str(seed)] = pin
        base,branches,record = restore(work,identity,seed)
        for key in ('backbone','branch'):
            assert record['data_order_sha256'][key]==lock['same_input_schedule_branch_sha256'][str(seed)][key]
        assert record['fit_source_windows_sha256']==lock['panels']['fit']['windows_npy_sha256']
        contextual = contextual_states(base,inputs)
        _updates,controls = intervene(branches['top_four'],contextual,donors,seed)
        pairs[str(seed)] = {'registered_fit_receipt_sha256':pin,'mechanism_checks':controls,'control_gate':qualifies(controls)}
    write_json(work/'development-seal.json',{'protocol':PROTOCOL,'phase':'development_only','manifest_sha256':identity,
        'fit_receipt_sha256':receipts,'development_panels_sha256':lock['panels']['development'],
        'development_controls':pairs,'test_ready':all(r['control_gate'] for r in pairs.values()),
        'model_nll_scores_computed':False,'analysis_seconds':perf_counter()-starts,'runtime':runtime()})


def release_test(work,identity,lock):
    path = work/'development-seal.json'
    record = read(path)
    if (record['protocol'],record['phase'],record['manifest_sha256'],record['test_ready']) != (PROTOCOL,'development_only',identity,True):
        raise ValueError('test requires a passing development-only seal for this frozen study')
    assert record['development_panels_sha256']==lock['panels']['development']
    assert set(record['fit_receipt_sha256'])=={str(seed) for seed in SEEDS}
    for seed in SEEDS:
        _study,_receipt,stamp = validate_fit(work,identity,seed)
        assert stamp==record['fit_receipt_sha256'][str(seed)]
    return digest(path)


def losses(logits,target):
    return F.cross_entropy(logits.reshape(-1,logits.shape[-1]).double(),target.flatten(),reduction='none').numpy()


def speaker_sums(data,speakers,g,mask):
    return np.bincount(speakers[mask],weights=data[mask],minlength=g)


def estimate(nll_deltas,counts,seed_draw,speaker_draw):
    assert nll_deltas.ndim==2 and counts.shape==nll_deltas.shape[1:]
    if not (counts>0).all():
        raise ValueError('every paired test speaker must have eligible labels')
    boot = nll_deltas[seed_draw].mean(axis=1)
    vals = np.take_along_axis(boot,speaker_draw,axis=1).sum(1)/counts[speaker_draw].sum(1)
    per_seed = nll_deltas.sum(1)/counts.sum()
    return {'mean_nll_delta':float(per_seed.mean()),'crossed_seed_speaker_paired95':np.quantile(vals,[.025,.975]).tolist(),
            'favorable_seed_count':int((per_seed>0).sum()),'per_fit_seed_mean_nll_delta':per_seed.tolist()}


def passes(row):
    return row['mean_nll_delta']>=NLL_FLOOR and row['crossed_seed_speaker_paired95'][0]>0 and row['favorable_seed_count']>=MIN_SIGN


@torch.no_grad()
def evaluate(work,test_dir,threads):
    configure(threads)
    manifest,lock = locked_study(work)
    identity = digest(manifest)
    permit = release_test(work,identity,lock)
    start = perf_counter()
    seq,groups = panel(test_dir,lock['panels']['test'])
    current = torch.from_numpy(seq[:,:-1].copy()).long()
    labels = torch.from_numpy(seq[:,1:].copy()).long()
    speakers = np.repeat(groups,WIDTH)
    n_groups = lock['panels']['test']['speaker_groups']
    donor_plan = build_donors(seq,lock['panels']['test']['conditional_donor_sha256'])
    retained = donor_plan[1]
    all_ = np.ones(len(retained),dtype=bool)
    counts = {'all':np.bincount(speakers,minlength=n_groups),
              'eligible':np.bincount(speakers[retained],minlength=n_groups)}
    differences = {'mlp_minus_bank':[],'donor_minus_ambient':[],'donor_minus_native':[]}
    descriptor = {}
    for seed in SEEDS:
        base,branches,_ = restore(work,identity,seed)
        h = contextual_states(base,current)
        full = {k:losses(base.lm_head(base.final_norm(h+branch(h))),labels) for k,branch in branches.items()}
        frozen_read,control = intervene(branches['top_four'],h,donor_plan,seed)
        norm,head = base.final_norm.double(),base.lm_head.double()
        def score(delta):
            return losses(head(norm(h.double()+delta)),labels)
        intact = score(frozen_read['native'])
        donor = score(frozen_read['donor'])
        ambient = np.mean([score(d) for d in frozen_read['ambient']],axis=0)
        native_error = float(np.max(abs(full['top_four']-intact)))
        if native_error>5.e-4:
            raise ValueError('direct native fp32/locked-route fp64 parity did not qualify')
        descriptor[str(seed)] = {'test_heldout_native_nll_nats_per_byte':{k:float(v.mean()) for k,v in full.items()},
                                 'paired_eligible_causal_nll_nats_per_byte':{'native':float(intact[retained].mean()),
                                     'donor':float(donor[retained].mean()),'ambient':float(ambient[retained].mean())},
                                 'max_native_head_fp32_fp64_nll_delta':native_error,'controls':control}
        differences['mlp_minus_bank'].append(speaker_sums(full['local_mlp']-full['top_four'],speakers,n_groups,all_))
        differences['donor_minus_ambient'].append(speaker_sums(donor-ambient,speakers,n_groups,retained))
        differences['donor_minus_native'].append(speaker_sums(donor-intact,speakers,n_groups,retained))
    rng = np.random.default_rng(BOOT_SEED)
    seeds = rng.integers(len(SEEDS),size=(BOOTSTRAP,len(SEEDS)))
    boot_speakers = rng.integers(n_groups,size=(BOOTSTRAP,n_groups))
    estimates = {k:estimate(np.stack(v),counts['all' if k=='mlp_minus_bank' else 'eligible'],seeds,boot_speakers)
                 for k,v in differences.items()}
    quality_gate = passes(estimates['mlp_minus_bank'])
    condition = all(qualifies(row['controls']) for row in descriptor.values())
    causal_gate = condition and all(passes(estimates[k]) for k in ('donor_minus_ambient','donor_minus_native'))
    write_json(work/'test-aggregate.json',{'protocol':PROTOCOL+'-aggregate','manifest_sha256':identity,'selection_sha256':permit,
        'fits':descriptor,'crossed_seed_speaker_contrasts':estimates,'capacity_comparison_passed':quality_gate,
        'support_specificity_passed':causal_gate,'both_passed':quality_gate and causal_gate,
        'test_speaker_clusters':n_groups,'test_scored_labels':int(counts['all'].sum()),
        'test_donor_eligible_labels':int(counts['eligible'].sum()),'runtime':runtime() | {'test_seconds':perf_counter()-start}})


def receipt_fixture(work,fit_dir,seed,threads):
    if (work/'panels'/'development').exists() or (work/'panels'/'test').exists():
        raise ValueError('fit-only smoke workspace should not contain either holdout pack')
    manifest,lock = locked_study(work)
    fit(work,fit_dir,seed,threads,smoke=True)
    started = perf_counter()
    base,branches,r = restore(work,digest(manifest),seed,smoke=True)
    reload_seconds = perf_counter()-started
    started = perf_counter()
    smoke_windows,_ = panel(fit_dir,lock['panels']['fit'])
    smoke_windows = smoke_windows[:32]
    smoke_input = torch.from_numpy(smoke_windows[:,:-1].copy()).long()
    expected_fit_labels = torch.from_numpy(smoke_windows[:,1:].copy()).long()
    h = contextual_states(base,smoke_input)
    causal,controls = intervene(branches['top_four'],h,build_donors(smoke_windows,None),seed)
    with torch.no_grad():
        original = base.lm_head(base.final_norm(h+branches['top_four'](h)))
        wider = base.lm_head(base.final_norm(h+branches['local_mlp'](h)))
        norm64,head64 = base.final_norm.double(),base.lm_head.double()
        native64 = head64(norm64(h.double()+causal['native']))
        wrong64 = head64(norm64(h.double()+causal['donor']))
        assert all(np.isfinite(losses(z,expected_fit_labels)).all() for z in (original,wider,native64,wrong64))
        parity_error = float(np.max(abs(losses(original,expected_fit_labels)-losses(native64,expected_fit_labels))))
        assert parity_error<=5.e-4
    causal_seconds = perf_counter()-started
    try:
        release_test(work,digest(manifest),lock)
    except FileNotFoundError as error:
        if Path(error.filename).name!='development-seal.json':
            raise
    else:
        raise AssertionError('test should remain sealed after fit-only smoke')
    boot = np.array([[0,1],[1,0]])
    counts = np.array([8,8])
    score = estimate(np.array([[.8,1.6],[.8,1.6]]),counts,boot,boot)
    assert abs(score['mean_nll_delta']-.15)<1.e-9 and score['favorable_seed_count']==2
    write_json(work/'cpu-fit-only-fixture.json',{'protocol':PROTOCOL,'manifest_sha256':digest(manifest),'seed':seed,
        'holdout_files_physically_absent':True,'uses_only_fit_labels':True,'test_release_refused_without_dev_seal':True,
        'strict_replay_of_saved_base_and_branches':True,'checkpoint_reload_seconds':reload_seconds,
        'causal_fit_panel_controls_passed':controls['conditional_ordered_address_histograms_preserved'],
        'causal_fit_panel_replay_seconds':causal_seconds,'maximum_fp32_fp64_native_nll_disagreement':parity_error,
        'backbone':r['backbone'],'backbone_serialization_seconds':r['backbone_serialization_seconds'],
        'frozen_fit_feature_replay_seconds':r['frozen_fit_feature_replay_seconds'],
        'branches':{name:x['fit'] for name,x in r['branches'].items()},'runtime':runtime()})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('prepare','fit','smoke','seal','evaluate'))
    cli.add_argument('work',type=Path)
    cli.add_argument('--source',type=Path)
    cli.add_argument('--fit-dir',type=Path)
    cli.add_argument('--dev-dir',type=Path)
    cli.add_argument('--test-dir',type=Path)
    cli.add_argument('--seed',type=int,choices=SEEDS)
    cli.add_argument('--threads',type=int,default=2)
    args = cli.parse_args()
    if args.phase=='prepare':
        freeze(args.source,args.work)
    elif args.phase=='fit':
        fit(args.work,args.fit_dir,args.seed,args.threads)
    elif args.phase=='smoke':
        receipt_fixture(args.work,args.fit_dir,args.seed,args.threads)
    elif args.phase=='seal':
        seal(args.work,args.dev_dir,args.threads)
    else:
        evaluate(args.work,args.test_dir,args.threads)
