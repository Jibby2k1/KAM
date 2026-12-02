"""Observe matched E340 factor directions without editing the registered AdamW step."""
from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import torch

from alignment_e349 import SAMPLES, align, cosine, require


HERE = Path(__file__).resolve().parent
STUDY = 'kam-e349-actual-adamw-factor-direction-v1'
PROTOCOL_SHA = '2b48cfc622051f87fb5b8a1fb6f99e3c562ea4537002968f43fbd738be159edf'
PARENT_STAGE_SHA = '042f12d1ddd12b877acdf62ca8840d3852868eb52871767ed83b1a3300832e35'
PARENT_PREPARED_SHA = '9413bd0ed46ccdcbb7fd260f8879e4f05155a7262c043b9a45330b8a87506be8'
PARENT_SCORED_STEPS = (0,255,767,1535)


def parent_context(args):
    import hashlib

    require(hashlib.sha256((HERE/'PROSPECTIVE_E349.md').read_bytes()).hexdigest() == PROTOCOL_SHA,
            'locked_E349_prospective_changed')
    stage = args.e340_stage.resolve()
    sys.path.insert(0,str(stage))
    parent = import_module('run_e340')
    source = import_module('step_e340')
    decisions = import_module('balance_e340')
    expected = [(parent,'run_e340.py'),(source,'step_e340.py'),(decisions,'balance_e340.py')]
    require(all(Path(m.__file__).resolve() == stage/file for m,file in expected), 'frozen_E340_import_shadowed')
    args.stage_pin = PARENT_STAGE_SHA
    args.prepare_pin = PARENT_PREPARED_SHA
    args.prepare = args.prepared
    manifest_files = parent.check_manifest(parent.MANIFEST,PARENT_STAGE_SHA)
    require({'run_e340.py','step_e340.py','balance_e340.py'} <= manifest_files,
            'E340_training_manifest_targets_changed')
    spec = parent.plan()
    context = parent.inputs(args,spec)
    prepared = parent.authenticate_prepared(args,spec)
    runtime = context.prior.runtime(context.model_plan,'cuda')
    require(runtime == context.physical['runtime'], 'E349_requires_original_deterministic_E340_L4_runtime')
    return parent,source,decisions,context,prepared,runtime


def same_bits(a,b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.detach().contiguous().reshape(-1).view(torch.uint8),
        b.detach().contiguous().reshape(-1).view(torch.uint8))


def gradients(params):
    return tuple((p._version,None if p.grad is None else p.grad.detach().clone()) for p in params)


def same_persistent_state(params,saved):
    return all(p._version == version and (p.grad is None if old is None else
               p.grad is not None and same_bits(p.grad,old)) for p,(version,old) in zip(params,saved,strict=True))


def flat(params, get):
    return torch.cat([get(p).detach().double().reshape(-1) for p in params]).cpu().numpy()


def plain_step(parent,source,context,model,opt,batch,arm,counters):
    return source.train_step(model,context.reader.predictor,opt,batch,context.adaptive,arm,context.lock,counters)


def observed(parent,source,context,model,opt,batch,arm,counters,step):
    all_leaves = tuple(model.parameters())
    encoder = tuple(p for p in model.encoder.parameters() if p.requires_grad)
    before = tuple(p.detach().clone() for p in all_leaves)
    saved_encoder = tuple(p.detach().clone() for p in encoder)
    original_vector = source._vector
    original_prepare = source.prepare
    collection = []
    scalar_vjp = None

    def tap(t,objective,params):
        require(len(params) == len(encoder) and all(a is b for a,b in zip(params,encoder,strict=True)),
                'capture_scope_is_not_exact_shared_encoder')
        rv = original_vector(t,objective,params)
        collection.append(rv)
        return rv

    def prepare(*args,**kwargs):
        nonlocal scalar_vjp
        before_vjp = gradients(all_leaves)
        with patch.object(source,'_vector',tap):
            captured = original_prepare(*args,**kwargs)
        scalar_vjp = original_vector(torch,captured.scalar_loss,encoder)
        require(same_persistent_state(all_leaves,before_vjp), 'extra_direction_gradient_wrote_optimization_state')
        return captured

    with patch.object(source,'prepare',prepare):
        out = plain_step(parent,source,context,model,opt,batch,arm,counters)
    weights = out.decision.for_arm(arm)
    require(scalar_vjp is not None and len(collection) == (3 if weights is None else 4),
            'frozen_native_or_selected_VJP_sequence_changed')
    g0,g1,ref = [v.cpu().numpy() for v in collection[:3]]
    actual_applied = ref if weights is None else collection[3].cpu().numpy()
    objective_used = flat(encoder,lambda p:p.grad)
    # FP32 parameter subtraction is exact for nearby same-sign values. Compute the full real
    # difference of the stored endpoints in binary64, including opposite sign or tiny values.
    negative_step = torch.cat([(p0.double()-p.detach().double()).reshape(-1)
                               for p0,p in zip(saved_encoder,encoder,strict=True)]).cpu().numpy()
    measured = align(g0,g1,scalar_vjp.cpu().numpy(),ref,actual_applied,objective_used,negative_step,
                     weights=weights,alpha=context.lock['training_law']['teacher_weight'])
    same_state = {'native':[cosine(v,g0+g1) for v in (g0,g1)]}
    for other in ('balanced','reversed'):
        other_weights = out.decision.for_arm(other)
        u = g0+g1 if other_weights is None else other_weights[0]*g0 + other_weights[1]*g1
        same_state[other] = [cosine(v,u) for v in (g0,g1)]

    parity = {
        'same_update_pre_step_scalar_mse':float(out.scalar_loss.detach()),
        'native_auxiliary_loss':float(out.native_auxiliary_loss.detach()),
        'selected_auxiliary_loss':float(out.selected_auxiliary_loss.detach()),
        'factor_losses':[float(x.detach()) for x in out.block_losses],
        'native_aux_gradient_norm':out.decision.reference_norm,
        'realized_aux_gradient_norm':out.realized_auxiliary_norm,
        'composite_parameter_gradient_norm':parent.norm([p.grad for p in all_leaves]),
        'actual_AdamW_parameter_step_norm':parent.norm([p-x for p,x in zip(all_leaves,before,strict=True)]),
        'symmetric_gate_reason':out.decision.reason,
    }
    return {'step':step,'decision_reason':out.decision.reason,'same_state_auxiliary_factor_cosines':same_state,
            'applied_policy_weights':None if weights is None else list(weights),
            'selected_parent_observation_exact':None,'measurement':measured},parity


def exact_opt(left_model,left_opt,right_model,right_opt,prior):
    l,r = list(left_model.parameters()),list(right_model.parameters())
    require(len(l) == len(r) and prior.weight_pin(left_model) == prior.weight_pin(right_model), 'canary_weights_changed')
    for a,b in zip(l,r,strict=True):
        require(a.grad is not None and b.grad is not None and same_bits(a.grad,b.grad), 'canary_persistent_grad_differs')
        la,rb = left_opt.state[a],right_opt.state[b]
        require(la.keys() == rb.keys() and all(same_bits(la[k],rb[k]) for k in la), 'canary_AdamW_state_differs')


def canary(args,parent,source,decisions,c,runtime):
    start = perf_counter()
    # The generated source tape contains the parent canary's warm+timed updates.
    seed = c.lock['generated_canary_seed']
    deck = parent.tape(c,'generated_canary',seed)
    samples = [v.to('cuda') for v in deck.fields()[:3]]
    sz = c.lock['batch_episodes']
    n = min(60,len(samples[0])//sz)
    require(n == 60,'generated_warm_and_timed_scope_changed')
    torch.cuda.reset_peak_memory_stats()
    lanes = {}
    for arch in c.lock['architectures']:
        for arm in c.lock['arms']:
            models = [c.prior.model(c.model_plan,seed,arch,'cuda').train() for _ in range(2)]
            opt = [c.prior.optimize(c.model_plan,model,'cuda') for model in models]
            counters = [decisions.CounterAudit(),decisions.CounterAudit()]
            audited_steps = (0,2,4,8,12,22,36,59)
            comparisons = []
            clocks = [0.,0.]
            for step in range(n):
                b = tuple(v[step*sz:(step+1)*sz] for v in samples)
                def left():
                    return plain_step(parent,source,c,models[0],opt[0],b,arm,counters[0])
                _,dt,_ = c.prior.clocks('cuda',left)
                clocks[0] += dt
                def right():
                    if step in audited_steps:
                        return observed(parent,source,c,models[1],opt[1],b,arm,counters[1],step)
                    return plain_step(parent,source,c,models[1],opt[1],b,arm,counters[1])
                _,dt,_ = c.prior.clocks('cuda',right)
                clocks[1] += dt
                if step in audited_steps:
                    exact_opt(models[0],opt[0],models[1],opt[1],c.prior)
                    comparisons.append(step)
            require(comparisons == list(audited_steps) and counters[0].report() == counters[1].report(),
                    'canary_exact_optimizer_or_branch_denominator_changed')
            projected = 2.0*(clocks[1]/n)*c.lock['fit_updates']+35
            require(0 < clocks[0] <= 180 and 0 < clocks[1] <= 180 and 0 < projected < 400,
                    'generated_projection_exceeds_frozen_E340_receipt')
            lanes[f'{arch}/{arm}'] = {'optimizer_updates':n,'audited_steps':comparisons,
                                     'observer_wall_s':clocks[1],'control_wall_s':clocks[0],'conservative_projected_s':projected,
                                     'model_optimizer_gradient_bits_equal':True,'generated_tape_sha256':deck.receipt['x_sha256']}
    peak = c.prior.memory('cuda')
    require(0<peak['allocated_bytes']<=peak['reserved_bytes']<=c.lock['admission']['cuda_reserved_bytes_max'] and
            perf_counter()-start < c.lock['admission']['max_application_s'],'generated_physical_budget_exceeded')
    return parent.write(args.output,{'study':STUDY,'protocol_sha256':PROTOCOL_SHA,'parent_stage_sha256':PARENT_STAGE_SHA,
                         'parent_prepare_sha256':PARENT_PREPARED_SHA,'generated_only':True,
                         'all_six_lanes_bit_identical':True,'no_parent_weight_or_held_files_opened':True,
                         'passed':True,'runtime':runtime,'lanes':lanes,'verified_lanes':len(lanes),
                         'allocator_peak':peak,'application_wall_s':perf_counter()-start})


def replay(args,parent,source,decisions,c,prepared,runtime):
    start = perf_counter()
    admission = parent.read(args.e349_canary,args.e349_canary_sha256)
    require(admission['study'] == STUDY and admission['protocol_sha256'] == PROTOCOL_SHA and
            admission['parent_stage_sha256'] == PARENT_STAGE_SHA and
            admission['parent_prepare_sha256'] == PARENT_PREPARED_SHA and admission['runtime'] == runtime and
            admission['passed'] is admission['all_six_lanes_bit_identical'] is admission['generated_only'] is True and
            admission['no_parent_weight_or_held_files_opened'] is True and admission['verified_lanes'] == 6,
            'generated_E349_canary_not_admitted')
    owner = parent.read(args.parent_development,args.parent_development_sha256)
    require(owner['study'] == c.lock['study'] and owner['stage_pin'] == PARENT_STAGE_SHA and
            owner['prepare_sha256'] == PARENT_PREPARED_SHA and owner['all_30_matched_fit_terminals_authenticated'] is True
            and owner['all_parent_held_roles_remain_closed'] is True and
            len(owner['terminal_safe_fit_sha256']) == 30,'qualified_E340_safe_aggregate_not_admitted')
    require(type(args.cell) is int and 0 <= args.cell < 30,'unregistered_E340_cell')
    seed, arch, arm = parent.exact_cell_order(c.lock)[args.cell]
    cell_name = '/'.join((str(seed),arch,arm))
    terminal_pin = owner['terminal_safe_fit_sha256'][cell_name]
    terminal = parent.read(args.parent_cells/f'cell-{args.cell:02d}'/'terminal.safe.json',terminal_pin)
    require(terminal['status'] == 'complete' and terminal['runtime'] == runtime and
            (terminal['cell'],terminal['seed'],terminal['architecture'],terminal['arm']) == (args.cell,seed,arch,arm) and
            terminal['prepare_sha256'] == PARENT_PREPARED_SHA and terminal['stage_pin'] == PARENT_STAGE_SHA and
            terminal['old_model_or_held_access'] is False and
            terminal['actual_optimizer_updates'] == c.lock['fit_updates'], 'registered_fit_terminal_changed')
    tape = parent.tape(c,'fit',seed)
    require(tape.receipt == terminal['same_seed_fit_commitment'] == prepared['roles']['fit'][str(seed)],
            'matched_fit_tape_commitment_changed')
    model = c.prior.model(c.model_plan,seed,arch,'cuda').train()
    opt = c.prior.optimize(c.model_plan,model,'cuda')
    csum = decisions.CounterAudit()
    data = tuple(v.to('cuda') for v in tape.fields()[:3])
    sz = c.lock['batch_episodes']
    samples = []
    age_pins = {}
    torch.cuda.reset_peak_memory_stats()

    def check_age(age):
        pin = c.prior.weight_pin(model)
        require(pin == terminal['ages'][str(age)]['new_checkpoint']['tensor_sha256'],
                'exact_frozen_E340_parameter_fingerprint_changed')
        age_pins[str(age)] = pin
    check_age(0)
    for i in range(c.lock['fit_updates']):
        if i%64 == 0:
            parent.time_guard(c,start,'cuda')
        mini = tuple(v[i*sz:(i+1)*sz] for v in data)
        if i in SAMPLES:
            row, selected = observed(parent,source,c,model,opt,mini,arm,csum,i)
            if i in PARENT_SCORED_STEPS:
                require(selected == terminal['actual_selected_composite_gradient_and_AdamW_update'][str(i)],
                        'exact_same_update_E340_objective_or_norm_changed')
                row['selected_parent_observation_exact'] = True
            samples.append(row)
        else:
            plain_step(parent,source,c,model,opt,mini,arm,csum)
        if i+1 in c.lock['ages']:
            check_age(i+1)
    parent.optimizer_age(model,opt,c.lock['fit_updates'])
    parent.time_guard(c,start,'cuda')
    require([s['step'] for s in samples] == list(SAMPLES) and set(age_pins) == set(map(str,c.lock['ages'])),
            'incomplete_E349_registered_sampling_schedule')
    peak = c.prior.memory('cuda')
    return parent.write(args.output,{'study':STUDY,'protocol_sha256':PROTOCOL_SHA,
                'parent_development_sha256':args.parent_development_sha256,'parent_terminal_sha256':terminal_pin,
                'parent_prepare_sha256':PARENT_PREPARED_SHA,'parent_stage_sha256':PARENT_STAGE_SHA,
                'cell':args.cell,'seed':seed,'architecture':arch,'arm':arm,'status':'complete','samples':samples,
                'checkpoint_tensor_sha256':age_pins,'parent_four_stage_bit_parity':True,'fit_updates':c.lock['fit_updates'],
                'timings':{'application_wall_s':perf_counter()-start,'peak_allocated_bytes':peak['allocated_bytes'],
                           'peak_reserved_bytes':peak['reserved_bytes']},'opened_parent_weight_or_held_files':False})


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ('e340-stage','e337-stage','e337-safe','canary','prepared'):
        parser.add_argument('--'+field,type=Path,required=True)
    flow = parser.add_subparsers(dest='action',required=True)
    generate = flow.add_parser('canary')
    fit = flow.add_parser('replay')
    for v in (generate,fit):
        v.add_argument('--output',type=Path,required=True)
    for field in ('e349-canary','parent-development','parent-cells'):
        fit.add_argument('--'+field,type=Path,required=True)
    for field in ('e349-canary-sha256','parent-development-sha256'):
        fit.add_argument('--'+field,required=True)
    fit.add_argument('--cell',type=int,required=True)
    args = parser.parse_args()
    parent,source,decisions,c,prepared,runtime = parent_context(args)
    if args.action == 'canary':
        print(canary(args,parent,source,decisions,c,runtime))
    else:
        print(replay(args,parent,source,decisions,c,prepared,runtime))


if __name__=='__main__':
    main()
