"""E249 train/development fit; validate the separately generated same-shape E243 probe."""

from argparse import ArgumentParser
from collections import OrderedDict
from gc import collect
from hashlib import file_digest, sha256
import json
from math import ceil, exp, fsum, isfinite, log
import os
from pathlib import Path
from shutil import disk_usage
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from fit_schedule_e243 import TimeMatch, boundaries, need
from geometry_e243 import LAYER_CELLS, install


HERE = Path(__file__).resolve().parent
FIT_CONFIG_SHA = 'd812a5819e49615db0d5845840a5d732890fafd6e4f6410a4fba8bf028ee2f82'
SOURCE_STUDY = 'kam-e249-wt103-unique-window-key-direction-replication-v1'
SOURCE_LOCK_SHA = 'f882e067c5908ce3d5a50f935c8251bfcd9e1664f260426ecefb17eb13439910'
GEOMETRY_FIXTURE_SHA = '59ed177178e95f18743f62ac1168c955610c43328a1d855e4076e14dc32db188'


def hash_path(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def checked(path, pin):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin, 'registered file digest changed')
    return raw


def write(path, record):
    raw = (json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    with open(path, 'xb', opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(raw).hexdigest()


def import_model(history, manifest, config):
    receipt = json.loads(checked(manifest, config['history_manifest_sha256']))
    need(receipt['historical_source_snapshot'] == config['history_commit'], 'source snapshot revision changed')
    root = history.resolve()
    files = {str(p.relative_to(root)): hash_path(p) for p in sorted((root / 'kam').rglob('*.py'))}
    need(files == receipt['historical_python_files_sha256'], 'historical Python tree differs from E229')
    sys.path.insert(0, str(root))
    from kam.phase6 import overnight_runner as legacy
    need(Path(legacy.__file__).resolve().is_relative_to(root), 'ambiguous historical model import')
    return legacy


def runtime(config):
    req = config['runtime']
    need(torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == req['gpu']
         and torch.__version__ == req['torch'] and torch.version.cuda == req['cuda'] and torch.cuda.is_bf16_supported(),
         'registered exclusive L4/BF16 software stack missing')
    need(req['backend'] == 'FLASH_ATTENTION', 'registered backend changed')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    return req


def peak():
    return {'allocated_bytes': int(torch.cuda.max_memory_allocated()), 'reserved_bytes': int(torch.cuda.max_memory_reserved())}


def raw_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def param_pin(net):
    value = sha256()
    for key, param in net.state_dict().items():
        value.update(key.encode() + b'\0' + param.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def build(legacy, cfg, arm, seed, device='cuda'):
    legacy._seed_everything(seed)
    net, _ = legacy.build_baseline('T-WIDE', scale='10M', vocab_size=256, max_seq_len=128, num_supports=1024,
                                   top_k=4, seed=seed, target_parameters=10_000_000)
    c = net.config
    shape = [c.d_model, c.n_heads, c.n_layers, c.d_ff, c.vocab_size, c.max_seq_len,
             sum(param.numel() for param in net.parameters() if param.requires_grad)]
    need(shape == cfg['model_shape'] and not net.memory_layers, 'historical shape or bank-free parameter budget changed')
    install(net, arm)
    identity = param_pin(net)
    net = net.to(device).train()
    params, other = legacy._optimization_groups(net, 'joint_sgd')
    need(not other and len(params) == len(list(net.parameters())) and all(param.requires_grad for param in params),
         'optimizer state and stored parameter groups differ')
    optimizer = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    return net, optimizer, identity


def batch_move(raw):
    return tuple(torch.from_numpy(item).to(device='cuda', dtype=torch.long) for item in (raw[:, :-1].copy(), raw[:, 1:].copy()))


def update(net, opt, cfg, raw):
    x, y = batch_move(raw)
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = net(x).flatten(0, 1).float()
        loss = F.cross_entropy(logits, y.flatten())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['clip'])
    opt.step()
    return loss.detach()


@torch.inference_mode()
def score(net, windows, batch):
    net.eval()
    nll = []
    correct = 0
    labels = 0
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for k in range(0, len(windows), batch):
            x, y = batch_move(windows[k:k + batch])
            logits = net(x).flatten(0, 1).float()
            target = y.flatten()
            nll.append(F.cross_entropy(logits, target, reduction='sum').double())
            correct += (logits.argmax(dim=-1) == target).sum()
            labels += target.numel()
    metric = float(torch.stack(nll).sum() / labels)
    need(isfinite(metric), 'scored probe became nonfinite')
    net.train()
    return {'labels': labels, 'nll': metric, 'byte_perplexity': exp(metric), 'bits_per_byte': metric / log(2),
            'accuracy': float(correct) / labels}


@torch.inference_mode()
def canary(net, arm, cfg, raw):
    x, _ = batch_move(raw)
    max_error = 0.
    layer_checks = []
    hooks = []

    def make_check(index):
        def observe(module, inputs):
            nonlocal max_error
            original = module.projections(inputs[0])
            projected = module.conditioned(*original)
            need(all(a.dtype == b.dtype == torch.bfloat16 for a, b in zip(original, projected)), 'real projection dtype changed')
            need(raw_equal(original[0], projected[0]) and raw_equal(original[2], projected[2]), 'untreated Q or V bits changed')
            wants_key = LAYER_CELLS[arm][index] == 'key'
            if wants_key:
                before, after = (v[1].float().norm(dim=-1) for v in (original, projected))
                error = ((before - after).abs() / before.clamp_min(1e-8)).masked_fill(before <= 1e-8, 0).max()
                max_error = max(max_error, float(error))
                need(not raw_equal(original[1], projected[1]), 'active key transform did not change keys')
            else:
                need(raw_equal(original[1], projected[1]), 'inactive key bits changed')
            layer_checks.append(index)
        return observe

    try:
        for i, block in enumerate(net.blocks):
            hooks.append(block.attn.register_forward_pre_hook(make_check(i)))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            got = net(x)
    finally:
        for hook in hooks:
            hook.remove()
    future = x.clone()
    future[:, 96:] = (future[:, 96:] + 131) % 256
    past = x.clone()
    past[:, 0] = (past[:, 0] + 131) % 256
    with torch.autocast('cuda', dtype=torch.bfloat16):
        other_future = net(future)
        other_past = net(past)
    need(layer_checks == [0, 1, 2] and bool(got.isfinite().all()) and raw_equal(got[:, :96], other_future[:, :96])
         and not raw_equal(got[:, :96], other_past[:, :96]) and max_error <= cfg['generated']['norm_tolerance'],
         'generated BF16 causality or intervention fidelity gate missed')
    return {'active_key_layout': list(LAYER_CELLS[arm]), 'untreated_bits_exact': True, 'causal_mask_canary_exact': True,
            'bf16_max_relative_key_norm_delta': max_error}


def optimizer_age(opt, net, expected):
    states = len(list(net.parameters())) if expected else 0
    return len(opt.state) == states and {int(v['step']) for v in opt.state.values()} == ({expected} if expected else set())


def freeze_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device='cpu', copy=True)
    if isinstance(value, OrderedDict):
        return OrderedDict((k, freeze_cpu(v)) for k, v in value.items())
    if isinstance(value, dict):
        return {k: freeze_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [freeze_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(freeze_cpu(item) for item in value)
    return value


def snapshot(net, opt, phase, seed, arm, at, prefix, pins):
    need(optimizer_age(opt, net, at), 'actual AdamW age does not match checkpoint')
    return {'kind': 'E249-frozen-model-and-optimizer-v1', 'arm': arm, 'seed': seed, 'phase': phase, 'step': at,
            'ordered_training_prefix_sha256': prefix, 'pins': pins, 'model': freeze_cpu(net.state_dict()),
            'optimizer': freeze_cpu(opt.state_dict()), 'rng_cpu': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state()}


def save_snapshot(path, state):
    with open(path, 'xb', opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    return {'sha256': hash_path(path), 'bytes': path.stat().st_size}


def measured_chunk(net, opt, cfg, packed, indices, lo, hi, exposure, use_events=False):
    batch = cfg['batch']
    torch.cuda.synchronize()
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) if use_events else None
    started = monotonic()
    if events:
        events[0].record()
    losses = []
    for step in range(lo, hi):
        rows = np.ascontiguousarray(packed[indices[step * batch:(step + 1) * batch]])
        exposure.update(rows.tobytes())
        losses.append(update(net, opt, cfg, rows))
    if events:
        events[1].record()
    torch.cuda.synchronize()
    elapsed = monotonic() - started
    need(isfinite(elapsed) and elapsed > 0 and bool(torch.stack(losses).isfinite().all()), 'invalid step-loop time or loss')
    record = {'from': lo, 'through': hi, 'steps': hi - lo, 'optimizer_loop_s': elapsed,
              'labels': (hi - lo) * batch * (cfg['physical_row_bytes'] - 1)}
    if events:
        record['cuda_event_s'] = events[0].elapsed_time(events[1]) / 1000.
        need(0 < record['cuda_event_s'], 'invalid CUDA event timing')
    return record


def projected(entries, cfg):
    t = cfg['generated']
    need(set(entries) == set(LAYER_CELLS), 'generated arm records incomplete')
    result = {}
    for arm, row in entries.items():
        chunks = row['timed_chunks']
        need(len(chunks) == t['intervals'] and all(v['steps'] == cfg['chunk_steps'] and
             v['labels'] == cfg['batch'] * cfg['chunk_steps'] * (cfg['physical_row_bytes'] - 1) and
             isfinite(v['optimizer_loop_s']) and v['optimizer_loop_s'] > 0 for v in chunks),
             'generated timing interval topology differs')
        rates = [v['optimizer_loop_s'] / v['steps'] for v in chunks]
        slowest = max(rates)
        fastest = min(rates)
        time_envelope = max(slowest * cfg['fixed_data_steps'], cfg['time_cap_s'] + slowest * cfg['chunk_steps'])
        candidate_copies = ceil((cfg['time_cap_s'] - cfg['time_floor_s']) / (fastest * cfg['chunk_steps'])) + 1
        age_cost = (len(cfg['development_ages']) * row['evaluation_probe_s'] +
                    (len(cfg['development_ages']) + 1 + candidate_copies) * row['checkpoint_probe_s'])
        last_nominal = (cfg['maximum_steps'] // cfg['chunk_steps']) * cfg['chunk_steps']
        result[arm] = {'minimum_labels_per_s': min(v['labels'] / v['optimizer_loop_s'] for v in chunks),
                       'projected_serial_s_before_overhead': row['startup_s'] + time_envelope + age_cost,
                       'projected_candidate_copies': candidate_copies,
                       'fastest_linear_projection_reaches_time_limit': last_nominal * fastest > cfg['time_cap_s']}
    serial = t['closeout_s'] + t['headroom'] * sum(r['projected_serial_s_before_overhead'] for r in result.values())
    peak_bytes = max(max(row['peak'].values()) for row in entries.values())
    pass_gate = (serial <= t['max_serial_projection_s'] and peak_bytes <= cfg['peak_allocator_bytes'] and
                 all(r['minimum_labels_per_s'] >= t['min_streamed_labels_s'] and
                     r['fastest_linear_projection_reaches_time_limit'] for r in result.values()))
    return {'generated_admitted': pass_gate, 'serial_seed_projection_s': serial, 'peak_allocator_bytes': peak_bytes,
            'by_arm': result}


def generated(args, cfg, legacy, env, start):
    fixture = json.loads(checked(HERE / 'generated-geometry-fixture.json', GEOMETRY_FIXTURE_SHA))
    need(fixture['status'] == 'pass' and fixture['key_only_placement_and_untreated_bits_checks'] == 9,
         'generated CPU geometry fixture did not pass')
    setup = cfg['generated']
    rng = np.random.default_rng(setup['seed'])
    synthetic_windows = rng.integers(0, 256, size=(cfg['train_windows'], cfg['physical_row_bytes']), dtype=np.uint8)
    indices = rng.permutation(cfg['train_windows'])
    dev = synthetic_windows[indices[-cfg['development_windows']:]]
    data_pin = sha256(synthetic_windows.tobytes() + indices.astype('<u4').tobytes()).hexdigest()
    result = {}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for arm in LAYER_CELLS:
            need(monotonic() - start <= setup['application_s'], 'generated application wall exceeded')
            torch.cuda.reset_peak_memory_stats()
            before = monotonic()
            net, opt, init = build(legacy, cfg, arm, setup['seed'])
            torch.cuda.synchronize()
            startup = monotonic() - before
            care = canary(net, arm, cfg, synthetic_windows[indices[:cfg['batch']]])
            exposure = sha256()
            end = setup['warm_steps']
            measured_chunk(net, opt, cfg, synthetic_windows, indices, 0, end, exposure)
            chunks = []
            for _ in range(setup['intervals']):
                start_step, end = end, end + cfg['chunk_steps']
                chunks.append(measured_chunk(net, opt, cfg, synthetic_windows, indices, start_step, end, exposure, True))
            measure = monotonic()
            score(net, dev, cfg['batch'])
            torch.cuda.synchronize()
            evaluation_time = monotonic() - measure
            probe = args.out / ('generated-checkpoint-' + arm + '.pt')
            measure = monotonic()
            try:
                closeout = save_snapshot(probe, snapshot(net, opt, 'generated', setup['seed'], arm, end, exposure.hexdigest(), {}))
            finally:
                if probe.exists():
                    probe.unlink()
            checkpoint_time = monotonic() - measure
            result[arm] = {'initial_tensor_sha256': init, 'startup_s': startup, 'fidelity': care, 'timed_chunks': chunks,
                           'evaluation_probe_s': evaluation_time, 'checkpoint_probe_s': checkpoint_time,
                           'generated_checkpoint_bytes': closeout['bytes'], 'peak': peak()}
            del net, opt
            collect()
            torch.cuda.empty_cache()
    need(len({row['initial_tensor_sha256'] for row in result.values()}) == 1, 'arms initialized different model parameters')
    decision = projected(result, cfg)
    application = monotonic() - start
    need(application <= setup['application_s'], 'generated application wall exceeded')
    report = {'study': cfg['study'], 'config_sha256': args.config_sha256, 'runtime': env,
              'native_prose_or_old_scores_opened': False, 'generated_only': True, 'generated_input_sha256': data_pin,
              'active_trials': result, 'gate': decision, 'application_elapsed_s': application}
    print(write(args.out / 'generated-admission.json', report))
    return 0 if decision['generated_admitted'] else 2


def source_gate(args, cfg, env):
    source = json.loads(checked(args.source_receipt, args.source_sha256))
    timing = json.loads(checked(args.generated_receipt, args.generated_sha256))
    need(source['status'] == 'qualified_source_only' and source['study'] == SOURCE_STUDY and
         source['source_lock_sha256'] == SOURCE_LOCK_SHA and
         source['global_fresh_window_gate_passed'] is True and
         source['candidate_selection_started_before_global_occurrence_count'] is False and
         source['global_occurrence_census']['reconstructed_E243_selected_cases'] == 0 and
         source['held_text_written'] is False and source['model_outcomes_opened'] == 0 and
         source['physical_window_bytes'] == cfg['physical_row_bytes'] and source['train_windows'] == cfg['train_windows'] and
         source['development_components'] == source['held_components'] == cfg['development_windows'] and
         source['exact_role_and_aligned_prior_window_overlap'] == 0 and
         source['title_projection_counts'] == {'e209_historical_inventory_union': 45079, 'e209_scored_original_titles': 480},
         'source role and title admission failed')
    arms = timing['active_trials']
    gate = projected(arms, cfg)
    need(timing['study'] == cfg['study'] and timing['config_sha256'] == args.config_sha256 and timing['runtime'] == env
         and timing['generated_only'] is True and timing['native_prose_or_old_scores_opened'] is False
         and timing['gate'] == gate and gate['generated_admitted'] is True
         and timing['application_elapsed_s'] <= cfg['generated']['application_s'] and
         all(row['fidelity']['active_key_layout'] == list(LAYER_CELLS[arm]) and
             row['fidelity']['causal_mask_canary_exact'] is True and row['fidelity']['untreated_bits_exact'] is True and
             row['fidelity']['bf16_max_relative_key_norm_delta'] <= cfg['generated']['norm_tolerance'] for arm, row in arms.items()),
         'generated timing/fidelity gate failed')
    return source


def open_fit_data(payload, seed, cfg, src):
    expected_files = {'train-windows.u8', 'development-windows.u8'} | {f'fit-order-{s}.u32le' for s in cfg['seeds']}
    need({p.name for p in payload.iterdir()} == expected_files, 'fit directory must contain only sealed train/development contents')
    raw = checked(payload / 'train-windows.u8', src['train_window_bytes_sha256'])
    dev = checked(payload / 'development-windows.u8', src['development_window_bytes_sha256'])
    tape = checked(payload / f'fit-order-{seed}.u32le', src['fit_index_tape_sha256'][str(seed)])
    width = cfg['physical_row_bytes']
    train_rows = cfg['train_windows']
    indices = np.frombuffer(tape, dtype='<u4')
    need(len(raw) == train_rows * width and len(dev) == cfg['development_windows'] * width and
         len(indices) == train_rows and np.array_equal(np.sort(indices), np.arange(train_rows)),
         'packed train/development widths or no-replacement tape changed')
    return np.frombuffer(raw, dtype=np.uint8).reshape(train_rows, width), np.frombuffer(dev, dtype=np.uint8).reshape(-1, width), indices


def fit_arm(cfg, legacy, args, arm, work, packed, dev, indices, pins, overall_start):
    torch.cuda.reset_peak_memory_stats()
    net, opt, initial = build(legacy, cfg, arm, args.seed)
    exposure = sha256()
    clock = TimeMatch(cfg['chunk_steps'], cfg['time_floor_s'], cfg['time_cap_s'])
    ages, intervals, last, time_state, stopped_time = [], [], 0, None, None

    for at in boundaries(cfg):
        need(monotonic() - overall_start <= cfg['fit_app_seconds'] and max(peak().values()) <= cfg['peak_allocator_bytes'],
             'physical fit crossed the application or allocator cap')
        if at > 0:
            intervals.append(measured_chunk(net, opt, cfg, packed, indices, last, at, exposure))
            if not stopped_time:
                elapsed = fsum(r['optimizer_loop_s'] for r in intervals)
                try:
                    refresh = clock.observe(at, elapsed)
                except ValueError:
                    stopped_time = 'no-valid-regular-boundary'
                    refresh = False
                if refresh:
                    time_state = snapshot(net, opt, 'equal-time', args.seed, arm, at, exposure.hexdigest(), pins)
        if at in cfg['development_ages']:
            before = monotonic()
            metrics = score(net, dev, cfg['batch'])
            evaluate = monotonic() - before
            before = monotonic()
            prefix = exposure.hexdigest()
            saved = save_snapshot(work / f'checkpoint-data-{at}.pt', snapshot(net, opt, 'equal-data-age', args.seed, arm, at, prefix, pins))
            ages.append({'steps': at, 'training_prefix_sha256': prefix, 'development': metrics, 'checkpoint': saved,
                         'dev_and_checkpoint_s': [evaluate, monotonic() - before]})
        last = at
        if at >= cfg['fixed_data_steps'] and (clock.right_bound is not None or stopped_time):
            break
    need([age['steps'] for age in ages] == cfg['development_ages'], 'fixed-data fit did not complete')
    timed = None
    if clock.right_bound is not None:
        timed = clock.elapsed_registry(intervals, cfg['fixed_data_steps'])
        need(time_state is not None and time_state['step'] == timed['last_complete_time_step'], 'equal-time checkpoint age mismatch')
        timed['checkpoint'] = save_snapshot(work / 'checkpoint-time.pt', time_state)
        timed['training_prefix_sha256'] = time_state['ordered_training_prefix_sha256']
    elif stopped_time is None:
        stopped_time = 'hard-step-cap-before-right-time-bracket'
    need(monotonic() - overall_start <= cfg['fit_app_seconds'] and max(peak().values()) <= cfg['peak_allocator_bytes'],
         'physical fit or final snapshot crossed the application or allocator cap')
    record = {'arm': arm, 'seed': args.seed, 'initial_tensor_sha256': initial, 'sampling_without_replacement': True,
              'physical_optimizer_steps': last, 'fixed_data_labels': cfg['fixed_data_steps'] * cfg['batch'] * (cfg['physical_row_bytes'] - 1),
              'fixed_data_ages': ages, 'training_intervals': intervals, 'timed': timed, 'timed_stop': stopped_time,
              'peak': peak(), 'pins': pins, 'held_text_or_offset_plan_opened': False}
    return record


def fit(args, cfg, legacy, env, start):
    need(args.seed in cfg['seeds'] and args.out.name == 'seed-' + str(args.seed) and
         disk_usage(args.out.parent).free >= cfg['minimum_seed_free_disk_bytes'], 'fit seed/output/storage requirement failed')
    src = source_gate(args, cfg, env)
    packed, dev, indices = open_fit_data(args.fit_payload, args.seed, cfg, src)
    pins = {'source_receipt_sha256': args.source_sha256, 'generated_receipt_sha256': args.generated_sha256,
            'config_sha256': args.config_sha256, 'tape_sha256': src['fit_index_tape_sha256'][str(args.seed)]}
    receipts, report = {}, {}
    order = cfg['execution_order'][str(args.seed)]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for arm in order:
            work = args.out / arm
            work.mkdir(mode=0o700)
            result = fit_arm(cfg, legacy, args, arm, work, packed, dev, indices, pins, start)
            receipts[arm] = write(work / 'terminal.json', result)
            report[arm] = result
            collect()
            torch.cuda.empty_cache()
    initial = {row['initial_tensor_sha256'] for row in report.values()}
    prefixes = {tuple(age['training_prefix_sha256'] for age in row['fixed_data_ages']) for row in report.values()}
    need(len(initial) == len(prefixes) == 1 and monotonic() - start <= cfg['fit_app_seconds'],
         'matched seed arms differ in start, training data, or app wall')
    times = [row['timed']['matched_optimizer_loop_s'] for row in report.values() if row['timed'] is not None]
    match = len(times) == len(order) and max(times) - min(times) <= cfg['max_matched_time_spread_s']
    seed_result = {'status': 'complete', 'seed': args.seed, 'study': SOURCE_STUDY, 'generated_probe_study': cfg['study'], 'runtime': env, 'pins': pins,
                   'effect_choice_used_development': False, 'held_text_or_offset_plan_opened': False,
                   'order': order, 'terminal_arm_sha256': receipts, 'initial_tensor_sha256': next(iter(initial)),
                   'equal_data_prefixes_sha256': list(next(iter(prefixes))), 'equal_time_matching_passed': match,
                   'application_elapsed_s': monotonic() - start}
    print(write(args.out / 'seed-terminal.json', seed_result))
    return 0


def main():
    args = ArgumentParser(description=__doc__)
    sub = args.add_subparsers(dest='mode', required=True)
    for name in ('fit',):
        mode = sub.add_parser(name)
        for path in ('history', 'history-manifest', 'out'):
            mode.add_argument('--' + path, type=Path, required=True)
        mode.add_argument('--config-sha256', required=True)
        mode.set_defaults(action=generated if name == 'generated' else fit)
        if name == 'fit':
            for path in ('source-receipt', 'generated-receipt', 'fit-payload'):
                mode.add_argument('--' + path, type=Path, required=True)
            for pin in ('source-sha256', 'generated-sha256'):
                mode.add_argument('--' + pin, required=True)
            mode.add_argument('--seed', type=int, required=True)
    ns = args.parse_args()
    start = monotonic()
    need(ns.config_sha256 == FIT_CONFIG_SHA, 'wrong locked E243 config digest')
    cfg = json.loads(checked(HERE / 'FIT_CONFIG_E243.json', ns.config_sha256))
    ns.out.mkdir(mode=0o700)
    try:
        env = runtime(cfg)
        legacy = import_model(ns.history, ns.history_manifest, cfg)
        return ns.action(ns, cfg, legacy, env, start)
    except (AssertionError, KeyError, OSError, RuntimeError, ValueError) as error:
        write(ns.out / 'execution-stop.json', {'status': 'detected-gate-or-runtime-stop', 'mode': ns.mode,
              'exception_class': type(error).__name__, 'held_text_or_offset_plan_opened': False})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
