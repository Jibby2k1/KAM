"""Audit sealed E290 encoder weights and collect aggregate-only E316 cue moments."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from bare_e316 import CENSUS_ROWS, PHYSICAL_BATCH_ROWS
from moments_e316 import census, check_identity, coefficients, contrasts, expected_features, feature_report, require

HERE = Path(__file__).resolve().parent
LOCK_PIN = '2059b1ab7f819dfbae10871cd47e8242e6c95faad0f08b06ac7415f6cf095be3'
OLD = HERE / 'parent_e308'
STUDY = 'kam-e316-balanced-cue-walsh-frozen-feature-census-v1'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load_lock():
    lockfile = HERE / 'LOCK_E316.json'
    require(digest(lockfile) == LOCK_PIN, 'E316 lock digest changed')
    lock = read(lockfile)
    require(lock['study'] == STUDY and lock['e290_source_bindings']['predictor_response_access'] is False and
            lock['run']['no_optimization_or_probe_fits'] is True, 'Frozen no-response design changed')
    for name, sha in lock['source_sha256'].items():
        require(digest(HERE / name) == sha, 'E316 source pin changed: ' + name)
    return lock


def ancestry(lock):
    manifest = OLD / 'E308_STAGE.sha256'
    require(digest(manifest) == lock['e308_manifest_sha256'], 'E308 ancestor manifest changed')
    for line in manifest.read_text().splitlines():
        want, name = line.split(maxsplit=1)
        location = (OLD / name).resolve()
        require(location.is_relative_to(OLD) and digest(location) == want, 'E308 ancestor source changed: ' + name)
    sys.path.insert(0, str(OLD))
    import run_e290 as e290
    import adaptive_readout as original
    from source_e303 import authenticated_fits
    from source_e308 import verify_stage

    require(Path(e290.__file__).resolve().parent == Path(original.__file__).resolve().parent == OLD,
            'Imported inherited files from wrong source root')
    bound = {}
    for name, pin in lock['e308_safe_receipt_sha256'].items():
        f = HERE / 'attested_e308' / name
        require(digest(f) == pin, 'E308 safe receipt differs: ' + name)
        bound[name] = read(f)
    endpoint = bound['endpoint-replay.json']
    calibrated = bound['calibration-seal.json']
    outcome = bound['aggregate.json']
    all_pins = lock['e308_safe_receipt_sha256']
    inherited_cfg, e303, plan, canary, dev, _ = verify_stage()
    e290_binding = lock['e290_source_bindings']
    require(
        e290.LOCK_PIN == e290_binding['plan_sha256'] and
        e303['e290_l4_canary_sha256'] == e290_binding['cuda_canary_sha256'] and
        e303['e290_failed_development_sha256'] == e290_binding['development_seal_sha256'] and
        plan['paired_seeds'] == e290_binding['paired_seeds'] and
        plan['ordered_arms'] == e290_binding['terminal_arms'] and
        plan['fit_updates'] == e290_binding['terminal_checkpoint_age'] and
        plan['checkpoint_ages'][0] == e290_binding['initial_checkpoint_age'] == 0 and
        [plan['batch_episodes'], plan['episode_length'], 9] == lock['geometry']['physical_episode_shape'],
        'Inherited model, runtime or parsing geometry changed',
    )
    require(
        endpoint['study'] == outcome['study'] == calibrated['study'] == inherited_cfg['study'] and
        endpoint['runtime'] == outcome['runtime'] == canary['runtime'] and
        endpoint['frozen_checkpoints'] == 20 and endpoint['e290_original_held_opened'] is False and
        endpoint['e308_production_roles_constructed'] is False and
        outcome['status'] == 'sealed-generated-teacher-coordinate-diagnostic' and
        outcome['assessments_use_picks_from_calibration_only'] is True and
        outcome['original_e290_held_constructed'] is False and
        outcome['frozen_encoder_parameters_changed'] is False and
        calibrated['original_e290_held_constructed'] is False and
        calibrated['assessment_constructed'] is False and
        outcome['endpoint_replay_sha256'] == calibrated['endpoint_replay_sha256'] == all_pins['endpoint-replay.json'] and
        outcome['calibration_sha256'] == all_pins['calibration-seal.json'] and
        calibrated['checkpoint_tensors_sha256'] == {
            key: details['model_tensor_sha256'] for key, details in endpoint['initialization_and_endpoint_checks'].items()
        }, 'Scoped E308 final endpoint and calibration provenance do not agree',
    )
    return e290, original, authenticated_fits, e303, plan, canary, dev, endpoint


def listed_snapshot(path, receipt, age):
    note = receipt['terminal']['checkpoints'][str(age)]
    require(path.stat().st_size == note['bytes'] and digest(path) == note['sha256'],
            'Terminal-bound checkpoint file changed')
    return note


def checkpoint_files(rows, bindings, canary, endpoint):
    snapshots, initial_twins = {}, {}
    final = bindings['terminal_checkpoint_age']
    first = bindings['initial_checkpoint_age']
    same_initial = {'T1-static': 'T1-adaptive', 'K1-static': 'K4-adaptive'}
    previous = endpoint['e290_checkpoint_files_sha256']
    for (seed, arm), row in rows.items():
        key = f'{seed}-{arm}'
        path = row['directory'] / f'checkpoint-{final}.pt'
        note = listed_snapshot(path, row, final)
        saved = endpoint['initialization_and_endpoint_checks'][key]
        require(note['sha256'] == previous[key] and note['tensor_sha256'] == saved['model_tensor_sha256'] and
                row['terminal']['development_curve'][str(final)] == saved['metrics'],
                'Archived final tensor or endpoint differs from E308 attestation')
        snapshots[seed, arm, final] = (path, note)
        if arm not in bindings['initialization_arms']:
            continue
        twin = same_initial[arm]
        initial_pair = canary['initial_audits'][str(seed)]
        other = rows[seed, twin]
        path = row['directory'] / f'checkpoint-{first}.pt'
        note = listed_snapshot(path, row, first)
        other_path = other['directory'] / f'checkpoint-{first}.pt'
        other_note = listed_snapshot(other_path, other, first)
        seed_audit = initial_pair['initial_tensor_sha256']
        require(
            note['tensor_sha256'] == other_note['tensor_sha256'] == seed_audit[arm] == seed_audit[twin] and
            row['terminal']['binding']['initial_tensors_sha256'] == note['tensor_sha256'] and
            other['terminal']['binding']['initial_tensors_sha256'] == other_note['tensor_sha256'] and
            initial_pair['same_readout_modes_share_state'] is True,
            'Family-specific shared initial tensor commitment differs',
        )
        snapshots[seed, arm, first] = (path, note)
        initial_twins[seed, twin, first] = (other_path, other_note)
    return snapshots, initial_twins


def frozen_model(e290, p, seed, arm, age, terminal, snap, device):
    path, note = snap
    require(digest(path) == note['sha256'], 'Checkpoint file changed before load')
    state = torch.load(path, weights_only=True, map_location='cpu')
    require(set(state) == {'model', 'binding'} and
            state['binding'] == {**terminal['binding'], 'age': age}, 'Loaded checkpoint binding changed')
    m = e290.model(p, seed, arm, device).eval().requires_grad_(False)
    m.load_state_dict(state['model'], strict=True)
    observed = e290.weight_pin(m)
    require(observed == note['tensor_sha256'], 'Loaded model tensor bytes differ')
    if age == 0:
        require(bool((m.prior == 0).all()), 'Nonzero admitted age-zero prior')
    return m, observed


def bits_equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.reshape(-1).contiguous().view(torch.uint8), b.reshape(-1).contiguous().view(torch.uint8))


def valid_rows(x):
    return (x[:, 4:8] != 6).any(dim=-1, keepdim=True)


@torch.no_grad()
def capture_once(m, x, normalize):
    pre = []

    def watch(_, args):
        require(len(args) == 1 and args[0].shape == (PHYSICAL_BATCH_ROWS, 9, 32) and
                args[0].dtype == torch.float32, 'Unexpected exact terminal pre-head geometry')
        pre.append(args[0][:, -1].clone())

    require(x.shape == (PHYSICAL_BATCH_ROWS, 9) and x.dtype == torch.long and not m.training,
            'The native encoder input shape, dtype or frozen mode changed')
    hook = m.encoder.lm_head.register_forward_pre_hook(watch)
    try:
        raw = m.encoder(x)[:, -1]
    finally:
        hook.remove()
    require(len(pre) == 1 and raw.dtype == torch.float32 and raw.shape == (PHYSICAL_BATCH_ROWS, 4),
            'Unexpected native projection hook count or output geometry')
    post = normalize(raw.reshape(12, 24, 4)).reshape(PHYSICAL_BATCH_ROWS, 4) * valid_rows(x)
    return {'pre32': pre[0], 'raw4':raw, 'post4':post}


def extracted(m, inputs, normalize, guard):
    widths = {'pre32':32, 'raw4':4, 'post4':4}
    full = {k: torch.empty((len(inputs), PHYSICAL_BATCH_ROWS, w), dtype=torch.float32, device=inputs.device)
            for k, w in widths.items()}
    for i, block in enumerate(inputs):
        for k, value in capture_once(m, block, normalize).items():
            full[k][i].copy_(value)
        if i % 32 == 0:
            guard()
    return full


def canary_capture(m, inputs, full, normalize, native, limit, pad_count):
    first = capture_once(m, inputs[0], normalize)
    perm = torch.arange(PHYSICAL_BATCH_ROWS - 1, -1, -1, device=inputs.device)
    permuted = capture_once(m, inputs[0][perm], normalize)
    require(bits_equal(first['post4'], native(m, inputs[0].reshape(12, 24, 9)).reshape(-1, 4)) and
            bits_equal(full['post4'][-1], native(m, inputs[-1].reshape(12, 24, 9)).reshape(-1, 4)),
            'Inherited same-layout post4 extractor differs')
    result = {}
    for key, reference in first.items():
        replay = full[key][0]
        reversed_back = permuted[key][perm]
        padded = full[key][-1, -pad_count:]
        original = replay[:pad_count]
        require(bits_equal(reference, replay), 'Repeated first batch extraction is not bitwise deterministic')
        trial = {}
        for a, b, name in ((reference, reversed_back, 'fixed_within_batch_permutation'), (original,padded,'repeated_tail_pad')):
            error = check_identity(a.detach().cpu().numpy().astype(np.float64),
                                   b.detach().cpu().numpy().astype(np.float64), limit,
                                   'Registered batching or pad location drift exceeded tolerance')
            trial[name] = {'bitwise_same': bits_equal(a, b), 'scaled_max_difference': error}
        result[key] = trial
    return {'first_batch_replay_bitwise': True, 'first_and_last_native_post4_exact': True, 'comparisons': result}


def reduce_model(features, scalar, teacher, q, rays, checks, head):
    all_locations = {}
    transformed = {}
    for name, h in features.items():
        w = coefficients(h)
        all_locations[name] = feature_report(h, w, scalar, teacher, q, rays, checks)
        if name in ('pre32', 'raw4'):
            transformed[name] = w
    # The per-world normalization and zero guard enter after the unnormalized linear bridge.
    pred = transformed['pre32'] @ head.T
    errors = [
        check_identity(pred[:, m], transformed['raw4'][:, m], checks['max_scaled_linear_head_bridge_error'],
                       'Raw head coefficient disagrees with the inherited linear projection')
        for m in range(16)
    ]
    require(np.all(features['post4'][q == 0] == 0), 'Inherited zero-scalar post feature was not zero')
    return all_locations, {'maskwise_max_scaled_error': errors, 'largest_mask_error': max(errors)}


def run(fit_work, output, lock):
    start = perf_counter()
    bare_receipt = read(HERE / 'generated-cpu-safe.json')['source']
    inputs, centered, q, rays = census(bare_receipt)
    dims = lock['geometry']
    require(inputs.shape == (dims['physical_batches_per_model'], *dims['encoder_input_shape']),
            'Physical input batches changed')
    e290, original, authentic_fits, e303, plan, original_canary, dev, endpoint = ancestry(lock)
    runtime = e290.runtime(plan, 'cuda')
    require(runtime == endpoint['runtime'], 'FP32 one-L4 runtime differs from E308')
    torch.cuda.reset_peak_memory_stats()

    def guard():
        require(perf_counter() - start <= lock['run']['max_application_seconds'] and
                torch.cuda.max_memory_reserved() <= lock['run']['max_cuda_reserved_bytes'],
                'Registered E316 application or allocator budget exceeded')

    bindings = lock['e290_source_bindings']
    rows, commits = authentic_fits(e303, plan, dev, fit_work)
    require(commits == endpoint['e290_terminal_pins'] and len(commits) == 20, 'E290 sealed terminal commitments differ')
    files, twins = checkpoint_files(rows, bindings, original_canary, endpoint)
    require(len(files) == dims['model_count'] and len(twins) == 10, 'Incomplete frozen checkpoint roster')
    initial_twin_readback = {}
    for (seed, twin, age), snapshot in twins.items():
        weights, verified = frozen_model(e290, plan, seed, twin, age,
                                         rows[seed, twin]['terminal'], snapshot, 'cpu')
        initial_twin_readback[f'{seed}-{twin}-{age}'] = {
            'file_sha256': snapshot[1]['sha256'], 'tensor_sha256': verified,
        }
        del weights
        guard()
    guard()
    # Put only the registered bare wires on device; no reader mode takes a response.
    inputs = torch.from_numpy(inputs).to('cuda')
    scalar, teacher = expected_features(centered)
    raw = np.broadcast_to(scalar[:, None, :], teacher.shape)
    checks = lock['reference_and_checks']
    reference = {
        'normalized_teacher': feature_report(teacher, coefficients(teacher), scalar, teacher, q, rays, checks),
        'raw_no_cue': feature_report(raw, coefficients(raw), scalar, teacher, q, rays, checks),
    }
    oracle = reference['normalized_teacher']['all_tuples']
    require(check_identity(oracle['teacher_mask_energy'], 6560 / 6561,
                           checks['maximum_scaled_moment_identity_error'], 'Normalized teacher census energy changed')
            <= checks['maximum_scaled_moment_identity_error'] and
            reference['raw_no_cue']['all_tuples']['within_tuple_cue_energy'] == 0,
            'Analytic teacher or raw no-cue fixture changed')
    release = e290.seal(output / 'checkpoint-roster.json', {
        'study':STUDY, 'lock_sha256':LOCK_PIN, 'runtime':runtime, 'all_bare_observations':bare_receipt,
        'original_attested_sealed_terminals': commits, 'inherited_e308_receipts':lock['e308_safe_receipt_sha256'],
        'registered_30_snapshots':{f'{s}-{a}-{age}':n for (s,a,age),(_,n) in files.items()},
        'verified_adaptive_age_zero_twins_cpu_only':initial_twin_readback,
        'original_held_read':False, 'response_labels_generated_or_read':False,
    })
    views, by_model = {}, {}
    for (seed, arm, age), snapshot in files.items():
        guard()
        model, expected = frozen_model(e290, plan, seed, arm, age, rows[seed, arm]['terminal'], snapshot, 'cuda')
        require(isinstance(model.encoder.lm_head, torch.nn.Linear) and model.encoder.lm_head.bias is None and
                not any(p.requires_grad for p in model.parameters()), 'Inherited head is not frozen linear no-bias')
        full, forward_wall, forward_gpu = e290.clocks(
            'cuda', lambda: extracted(model, inputs, original.normalize, guard))
        canary, canary_wall, canary_gpu = e290.clocks('cuda', lambda: canary_capture(
            model, inputs, full, original.normalize, e290.features, checks['max_scaled_rebatched_or_pad_drift'],
            dims['logical_tail_padding_rows_excluded']))
        def transfer():
            return {k: v.flatten(0, 1)[:CENSUS_ROWS].cpu().numpy().astype(np.float64).reshape(-1, 16, v.shape[-1])
                    for k, v in full.items()}
        cpu_features, transfer_wall, transfer_gpu = e290.clocks('cuda', transfer)
        cpu_start = perf_counter()
        views[seed, arm, age], bridge = reduce_model(cpu_features, scalar, teacher, q, rays, checks,
                                                    model.encoder.lm_head.weight.detach().cpu().numpy().astype(np.float64))
        cpu_seconds = perf_counter() - cpu_start
        path, note = snapshot
        require(e290.weight_pin(model) == expected and digest(path) == note['sha256'],
                'Frozen checkpoint mutated during evaluation')
        by_model[f'{seed}-{arm}-{age}'] = {
            'seed':seed, 'arm':arm, 'age':age, 'tensor_sha256':expected, 'file_sha256':note['sha256'],
            'feature_locations':views[seed, arm, age], 'raw_head_walsh_bridge':bridge, 'capture_canary':canary,
            'timing':{'physical_forward_batches':len(inputs), 'forward_sync_wall_seconds':forward_wall,
                      'forward_event_seconds':forward_gpu, 'canary_sync_wall_seconds':canary_wall,
                      'canary_event_seconds':canary_gpu, 'transfer_sync_wall_seconds_including_CPU_FP64_cast':transfer_wall,
                      'transfer_cuda_bracket_seconds_including_CPU_enqueuing':transfer_gpu, 'CPU_moments_wall_seconds':cpu_seconds},
        }
        del model, cpu_features, full
        guard()
    require(len(by_model) == dims['model_count'], 'Incomplete census models')
    return e290.seal(output / 'aggregate.json', {
        'status':'sealed_response_free_frozen_cue_census', 'study':STUDY, 'lock_sha256':LOCK_PIN,
        'checkpoint_roster_sha256': release, 'finite_bare_census': bare_receipt,
        'observation_counts': {'checkpoint_census_panels':len(by_model),
                               'main_forward_batches':len(inputs) * len(by_model),
                               'bare_model_row_pairs':CENSUS_ROWS * len(by_model)},
        'original_held_read':False, 'response_labels_generated_or_read':False,
        'checkpoint_parameter_updates':0, 'probe_fits':0, 'raw_rows_or_feature_arrays_exported':False,
        'runtime':runtime, 'peak_allocator':e290.memory('cuda'), 'wall_seconds':perf_counter() - start,
        'analytic_reference':reference, 'by_checkpoint':by_model, 'frozen_paired_comparisons':contrasts(lock, views),
    })


def main():
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument('--fit-work', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    a.output.mkdir(mode=0o700)
    try:
        f = a.fit_work.resolve()
        g = a.output.resolve()
        require(f.is_dir() and not f.is_relative_to(g) and not g.is_relative_to(f),
                'Read-only input and fresh output must be distinct')
        sealed = run(f, g, load_lock())
    except (ValueError, OSError, RuntimeError, AssertionError, KeyError, TypeError, AttributeError) as error:
        # Source is generated and only the error class is emitted. No tensor value or sample may enter stderr.
        receipt = json.dumps({
            'status':'stopped', 'exception_type':type(error).__name__, 'study':STUDY, 'lock_sha256':LOCK_PIN,
            'census_completed':False, 'original_held_read':False, 'response_labels_generated_or_read':False,
            'safe_message':str(error).split('\n',1)[0][:350]
        }, sort_keys=True, separators=(',',':'), allow_nan=False)
        data = (receipt+'\n').encode()
        with (a.output / 'stop.json').open('xb') as target:
            target.write(data)
        print('E316 stopped', sha256(data).hexdigest(), flush=True)
        raise SystemExit(2) from None
    print('E316 exact aggregate', sealed, flush=True)


if __name__ == '__main__':
    main()
