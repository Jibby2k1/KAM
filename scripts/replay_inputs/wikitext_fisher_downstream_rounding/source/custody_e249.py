"""Authenticate nine train/dev fits, then separately reconstruct the sealed held role."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import fsum, isclose, isfinite, log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from fit_schedule_e243 import boundaries
from geometry_e243 import LAYER_CELLS
from qualify_e243 import ArticleParser, file_attest, parquet_rows
from run_e249 import (FIT_CONFIG_SHA, HERE, SOURCE_LOCK_SHA, SOURCE_STUDY, build, checked,
                      hash_path, import_model, need, open_fit_data, source_gate, write)

HELD_LOCK_SHA = 'fc5b6f024cbe8599d1d060f5c2475f8720254ac4474d1232e1844935e8c3645e'
ALLOWED_TIMED_STOPS = {'no-valid-regular-boundary', 'hard-step-cap-before-right-time-bracket'}
CHECKPOINT_KIND = 'E249-frozen-model-and-optimizer-v1'
RELEASE_STATUS = 'nine-exact-fits-eligible-for-held-release'
WINDOW_STATUS = 'sealed-held-role-after-nine-complete-fits'


def same_num(left, right):
    return isclose(left, right, rel_tol=1e-12, abs_tol=1e-10)


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(v in '0123456789abcdef' for v in value)


def read_json(path, expected):
    return json.loads(checked(path, expected))


def readiness(args):
    locked = read_json(HERE / 'HELD_LOCK_E249.json', HELD_LOCK_SHA)
    cfg = read_json(HERE / 'FIT_CONFIG_E243.json', FIT_CONFIG_SHA)
    need(locked['study'] == SOURCE_STUDY and locked['fit_config_sha256'] == args.config_sha256 == FIT_CONFIG_SHA and
         args.source_sha256 == locked['source_receipt_sha256'], 'wrong fixed E249 qualification or fit configuration')
    source = source_gate(args, cfg, cfg['runtime'])
    pins = {'source_receipt_sha256': args.source_sha256, 'generated_receipt_sha256': args.generated_sha256,
            'config_sha256': FIT_CONFIG_SHA}
    return cfg, locked, source, pins


def valid_metric(values, labels):
    return (set(values) == {'labels', 'nll', 'byte_perplexity', 'bits_per_byte', 'accuracy'} and
            values['labels'] == labels and all(isfinite(v) for v in values.values()) and
            values['nll'] >= 0 and 0 <= values['accuracy'] <= 1 and values['byte_perplexity'] >= 1 and
            same_num(log(values['byte_perplexity']), values['nll']) and
            same_num(values['bits_per_byte'] * log(2), values['nll']))


def authentic_schema(net):
    return [(name, tuple(value.shape), value.dtype) for name, value in net.state_dict().items()]


def check_snapshot(path, entry, seed, arm, phase, step, prefix, pins, schema, cfg, expected_initial=None):
    need(set(entry) == {'sha256', 'bytes'} and is_digest(entry['sha256']) and
         0 < entry['bytes'] == path.stat().st_size and path.stat().st_size <= 256 * 1024 ** 2 and hash_path(path) == entry['sha256'],
         'checkpoint file size or digest differs')
    x = torch.load(path, weights_only=True, map_location='cpu')
    need(set(x) == {'kind', 'arm', 'seed', 'phase', 'step', 'ordered_training_prefix_sha256', 'pins', 'model',
                    'optimizer', 'rng_cpu', 'rng_cuda'} and
         (x['kind'], x['arm'], x['seed'], x['phase'], x['step'], x['ordered_training_prefix_sha256'], x['pins']) ==
         (CHECKPOINT_KIND, arm, seed, phase, step, prefix, pins), 'checkpoint serialized identity or exposure differs')
    params = x['model']
    need([(name, tuple(value.shape), value.dtype) for name, value in params.items()] == schema and
         all(v.device.type == 'cpu' and bool(v.isfinite().all()) for v in params.values()) and
         params['lm_head.weight'].data_ptr() != params['token_embedding.weight'].data_ptr() and
         all(t.dtype == torch.uint8 and t.ndim == 1 and t.numel() > 0 and t.device.type == 'cpu'
             for t in (x['rng_cpu'], x['rng_cuda'])), 'stored model, independent byte maps, or random state differs')
    opt = x['optimizer']
    group, = opt['param_groups']
    slots = opt['state']
    generated_ids = list(range(len(schema)))
    need(group['params'] == generated_ids and group['lr'] == cfg['lr'] and group['weight_decay'] == cfg['weight_decay'] and
         tuple(group['betas']) == (.9, .999) and group['eps'] == 1e-8 and group['amsgrad'] is False and
         group['maximize'] is False and set(slots) == (set(generated_ids) if step else set()), 'AdamW serialized groups changed')
    for j, (_, shape, dtype) in enumerate(schema):
        if step:
            slot = slots[j]
            need(set(slot) == {'step', 'exp_avg', 'exp_avg_sq'} and slot['step'].ndim == 0 and float(slot['step']) == step and
                 all(t.dtype == dtype and tuple(t.shape) == shape and bool(t.isfinite().all())
                     for t in (slot['exp_avg'], slot['exp_avg_sq'])), 'serialized AdamW slot age, dtype or shape changed')
    if expected_initial is not None:
        h = sha256()
        for name, value in params.items():
            h.update(name.encode() + b'\0' + value.contiguous().numpy().tobytes())
        need(h.hexdigest() == expected_initial, 'serialized age-zero parameters mismatch frozen seed')
    return x


def timing_replay(arm_receipt, cfg):
    rows = arm_receipt['training_intervals']
    end = arm_receipt['physical_optimizer_steps']
    expected = [x for x in boundaries(cfg) if x <= end]
    need(expected and expected[-1] == end and cfg['fixed_data_steps'] <= end <= cfg['maximum_steps'] and
         len(rows) + 1 == len(expected), 'fit interval cardinality or cap differs')
    cumulative = {}
    partial = []
    for row, lo, hi in zip(rows, expected[:-1], expected[1:], strict=True):
        row_seconds = row['optimizer_loop_s']
        need((row['from'], row['through'], row['steps'], row['labels']) ==
             (lo, hi, hi - lo, (hi - lo) * cfg['batch'] * (cfg['physical_row_bytes'] - 1)) and
             row_seconds > 0 and isfinite(row_seconds), 'a synchronized interval changed shape or clock')
        partial.append(row_seconds)
        cumulative[hi] = fsum(partial)
    nominal = [(step, time) for step, time in cumulative.items() if step % cfg['chunk_steps'] == 0]
    possible = [p for p in nominal if cfg['time_floor_s'] <= p[1] <= cfg['time_cap_s']]
    right = next((p for p in nominal if p[1] > cfg['time_cap_s']), None)
    observed, stop = arm_receipt['timed'], arm_receipt['timed_stop']
    if right and possible:
        left = possible[-1]
        need(observed is not None and stop is None and end == max(cfg['fixed_data_steps'], right[0]) and
             left[0] + cfg['chunk_steps'] == right[0] and
             observed['last_complete_time_step'] == left[0] and observed['next_complete_time_step'] == right[0] and
             same_num(observed['matched_optimizer_loop_s'], left[1]) and same_num(observed['next_optimizer_loop_s'], right[1]) and
             same_num(observed['full_elapsed_optimizer_loop_s'], cumulative[end]), 'expected matched-time snapshot or bracket differs')
    else:
        expected_stop = 'no-valid-regular-boundary' if right else 'hard-step-cap-before-right-time-bracket'
        need(observed is None and stop in ALLOWED_TIMED_STOPS and stop == expected_stop and
             end == (max(cfg['fixed_data_steps'], right[0]) if right else cfg['maximum_steps']),
             'timing failure requires the explicit correct reason and terminal step')
    return cumulative[cfg['fixed_data_steps']], observed


def exposure_prefixes(packed, indices, wanted, cfg):
    h = sha256()
    next_step = 0
    marks = {}
    batch = cfg['batch']
    for step in sorted(wanted):
        for i in range(next_step, step):
            rows = np.ascontiguousarray(packed[indices[batch * i:batch * (i + 1)]])
            h.update(rows.tobytes())
        marks[step] = h.hexdigest()
        next_step = step
    return marks


def fit_audit(args):
    cfg, locked, source, pins = readiness(args)
    torch.set_num_threads(1)
    need(torch.__version__ == cfg['runtime']['torch'], 'CPU fit auditor requires the pinned PyTorch release')
    legacy = import_model(args.history, args.history_manifest, cfg)
    fit_root = args.fit_root
    need({p.name for p in fit_root.glob('seed-*')} == {f'seed-{s}' for s in cfg['seeds']}, 'wrong fixed seed roster')
    records = []
    seed_commitments = {}
    ages_checked = timed_checked = 0
    historical_initial = set()
    equal_time_matches = []
    slot_schema = None
    dev_labels = cfg['development_windows'] * (cfg['physical_row_bytes'] - 1)
    fit_labels = cfg['fixed_data_steps'] * cfg['batch'] * (cfg['physical_row_bytes'] - 1)
    for seed in cfg['seeds']:
        base = fit_root / f'seed-{seed}'
        seed_terminal = base / 'seed-terminal.json'
        require_terminal = hash_path(seed_terminal)
        seed_commitments[str(seed)] = require_terminal
        term = read_json(seed_terminal, require_terminal)
        seed_pins = {**pins, 'tape_sha256': source['fit_index_tape_sha256'][str(seed)]}
        need(term['status'] == 'complete' and term['seed'] == seed and term['study'] == SOURCE_STUDY and
             term['generated_probe_study'] == cfg['study'] and term['pins'] == seed_pins and term['runtime'] == cfg['runtime'] and
             term['held_text_or_offset_plan_opened'] is False and term['effect_choice_used_development'] is False and
             term['order'] == cfg['execution_order'][str(seed)] and 0 < term['application_elapsed_s'] <= cfg['fit_app_seconds'] and
             set(term['terminal_arm_sha256']) == set(LAYER_CELLS) and
             {p.name for p in base.iterdir()} == set(LAYER_CELLS) | {'seed-terminal.json'}, 'incomplete or unauthorized seed result')
        net, optimizer, init = build(legacy, cfg, 'identity', seed, device='cpu')
        need(init == term['initial_tensor_sha256'] and init not in historical_initial and not optimizer.state,
             'paired seed does not start at its unique frozen untrained weights')
        historical_initial.add(init)
        schema = authentic_schema(net)
        if slot_schema is None:
            slot_schema = schema
        need(schema == slot_schema and len(list(net.parameters())) == len(schema) and
             sum(p.numel() for p in net.parameters()) == cfg['model_shape'][-1], 'different per-seed state layout or parameter budget')
        del net, optimizer
        all_arms = {}
        held_steps = set(cfg['development_ages'])
        for arm in LAYER_CELLS:
            path = base / arm / 'terminal.json'
            d = read_json(path, term['terminal_arm_sha256'][arm])
            need((d['seed'], d['arm']) == (seed, arm) and d['pins'] == seed_pins and
                 d['initial_tensor_sha256'] == init and d['held_text_or_offset_plan_opened'] is False and
                 d['sampling_without_replacement'] is True and d['fixed_data_labels'] == fit_labels and
                 set(d['peak']) == {'allocated_bytes', 'reserved_bytes'} and
                 0 < d['peak']['allocated_bytes'] <= d['peak']['reserved_bytes'] <= cfg['peak_allocator_bytes'],
                 'arm fit identity, target budget or device allocation changed')
            elapsed, timed = timing_replay(d, cfg)
            if timed:
                held_steps.add(timed['last_complete_time_step'])
            all_arms[arm] = (d, elapsed, timed)
        packed, dev, indices = open_fit_data(args.fit_payload, seed, cfg, source)
        prefixes = exposure_prefixes(packed, indices, held_steps, cfg)
        del packed, dev, indices
        need(term['equal_data_prefixes_sha256'] == [prefixes[step] for step in cfg['development_ages']],
             'sealed fit data prefixes do not match raw tape independently')
        seed_matched_times = []
        for arm, (d, elapsed, timed) in all_arms.items():
            arm_root = base / arm
            ages = d['fixed_data_ages']
            need([age['steps'] for age in ages] == cfg['development_ages'] and
                 {p.name for p in arm_root.glob('checkpoint-*.pt')} ==
                 {f'checkpoint-data-{step}.pt' for step in cfg['development_ages']} | ({'checkpoint-time.pt'} if timed else set()),
                 'wrong fixed data or time checkpoint file roster')
            for age in ages:
                step = age['steps']
                need(age['training_prefix_sha256'] == prefixes[step] and valid_metric(age['development'], dev_labels) and
                     len(age['dev_and_checkpoint_s']) == 2 and all(isfinite(x) and x >= 0 for x in age['dev_and_checkpoint_s']),
                     'fixed development age data, metric, or cost differs')
                check_snapshot(arm_root / f'checkpoint-data-{step}.pt', age['checkpoint'], seed, arm, 'equal-data-age',
                               step, prefixes[step], seed_pins, schema, cfg, expected_initial=init if step == 0 else None)
                ages_checked += 1
            if timed:
                step = timed['last_complete_time_step']
                need(timed['training_prefix_sha256'] == prefixes[step], 'equal-time prefix differs from locked tape')
                check_snapshot(arm_root / 'checkpoint-time.pt', timed['checkpoint'], seed, arm, 'equal-time', step,
                               prefixes[step], seed_pins, schema, cfg)
                timed_checked += 1
                seed_matched_times.append(timed['matched_optimizer_loop_s'])
            records.append({'seed': seed, 'arm': arm, 'pins': seed_pins, 'initial_tensor_sha256': init,
                            'equal_data_final': ages[-1], 'equal_time_final': timed, 'timed_stop': d['timed_stop'],
                            'fixed_data_loop_s': elapsed, 'fixed_data_labels_per_s': fit_labels / elapsed,
                            'peak': d['peak'], 'terminal_sha256': term['terminal_arm_sha256'][arm],
                            'dev': [{'step': a['steps'], **a['development']} for a in ages]})
        pair_match = len(seed_matched_times) == len(LAYER_CELLS) and max(seed_matched_times) - min(seed_matched_times) <= cfg['max_matched_time_spread_s']
        need(term['equal_time_matching_passed'] is pair_match, 'seed time matching declaration differs')
        equal_time_matches.append(pair_match)
    need(len(records) == 9 and ages_checked == 63, 'missing fixed fit or serialized checkpoint')
    result = {'study': SOURCE_STUDY, 'status': RELEASE_STATUS, 'pins': pins, 'held_lock_sha256': HELD_LOCK_SHA,
              'fit_stage_manifest_sha256': locked['fit_stage_manifest_sha256'], 'ordered_arms': records,
              'same_held_offset_plan_sha256': source['held_plan_sha256'], 'seed_terminal_sha256': seed_commitments,
              'fixed_ages_verified': ages_checked, 'timed_checkpoints_verified': timed_checked,
              'equal_time_confirmatory_eligible': all(equal_time_matches), 'equal_time_by_seed_passed': equal_time_matches,
              'no_held_opened_at_fit_audit': True, 'serialized_states_and_independent_tape_prefixes_verified': True}
    print(write(args.output, result))


def release_gate(path, digest, src, cfg, pins):
    x = read_json(path, digest)
    expected = [(s, v) for s in cfg['seeds'] for v in LAYER_CELLS]
    need(x['status'] == RELEASE_STATUS and x['study'] == SOURCE_STUDY and x['pins'] == pins and
         x['held_lock_sha256'] == HELD_LOCK_SHA and x['same_held_offset_plan_sha256'] == src['held_plan_sha256'] and
         x['fixed_ages_verified'] == len(expected) * len(cfg['development_ages']) and
         x['no_held_opened_at_fit_audit'] is True and x['serialized_states_and_independent_tape_prefixes_verified'] is True and
         [(r['seed'], r['arm']) for r in x['ordered_arms']] == expected and
         x['timed_checkpoints_verified'] == sum(r['equal_time_final'] is not None for r in x['ordered_arms']) and
         (not x['equal_time_confirmatory_eligible'] or x['timed_checkpoints_verified'] == len(expected)),
         'no matching complete independent fit release')
    return x


def materialize(plan, stream, cfg, byte_cap):
    width = cfg['physical_row_bytes']
    count = cfg['development_windows']
    need(set(plan) == {'width', 'entries'} and plan['width'] == width and len(plan['entries']) == count,
         'held coordinate plan shape changed')
    ordinals, components, payloads = set(), set(), set()
    for row in plan['entries']:
        need(set(row) == {'component_sha256', 'article_ordinal', 'start_byte', 'window_sha256'} and
             type(row['article_ordinal']) is int and row['article_ordinal'] >= 0 and type(row['start_byte']) is int and
             row['start_byte'] >= 0 and row['start_byte'] % width == 0 and
             is_digest(row['component_sha256']) and is_digest(row['window_sha256']), 'held coordinate is malformed')
        ordinals.add(row['article_ordinal'])
        components.add(row['component_sha256'])
        payloads.add(row['window_sha256'])
    need(len(ordinals) == len(components) == len(payloads) == count, 'held source role is not article/payload distinct')
    sought = {r['article_ordinal']: (i, r) for i, r in enumerate(plan['entries'])}
    rows = [None] * count
    for article in ArticleParser(stream, byte_cap, keep_last=False):
        if article.ordinal in sought:
            index, r = sought.pop(article.ordinal)
            start = r['start_byte']
            payload = article.body[start:start + width]
            need(len(payload) == width and sha256(payload).hexdigest() == r['window_sha256'], 'released source bytes differ from held plan')
            rows[index] = payload
    need(not sought and all(row is not None for row in rows), 'missing authenticated held article')
    return b''.join(rows)


def release_held(args):
    cfg, locked, source, pins = readiness(args)
    release = release_gate(args.fit_release, args.fit_release_sha256, source, cfg, pins)
    need(args.output.parent.is_dir() and not args.output.exists(), 'fresh held destination required')
    policy = read_json(HERE / 'SOURCE_LOCK_E249.json', SOURCE_LOCK_SHA)
    base = read_json(HERE / 'SOURCE_LOCK_E243.json', policy['immutable_e243_source_lock_sha256'])
    plan = read_json(args.held_plan, source['held_plan_sha256'])
    file_attest(args.candidate, base['files']['candidate'])
    raw = materialize(plan, parquet_rows(args.candidate), cfg, base['max_source_decoded_bytes_per_shard'])
    need(len(raw) == locked['physical_max_held_rows'] * cfg['physical_row_bytes'], 'held packed wire size changed')
    with TemporaryDirectory(dir=args.output.parent, prefix='.e249-held-') as temp:
        out = Path(temp) / 'sealed'
        out.mkdir(mode=0o700)
        (out / 'held.u8').write_bytes(raw)
        (out / 'held.u8').chmod(0o600)
        receipt = {'study': SOURCE_STUDY, 'status': WINDOW_STATUS, 'pins': pins, 'fit_release_sha256': args.fit_release_sha256,
                   'held_plan_sha256': source['held_plan_sha256'], 'held_rows': locked['physical_max_held_rows'],
                   'width': cfg['physical_row_bytes'], 'held_wire_sha256': sha256(raw).hexdigest(),
                   'complete_fit_release_verified_before_held_opened': True, 'model_outcomes_opened': False,
                   'equal_time_confirmatory_eligible': release['equal_time_confirmatory_eligible']}
        digest = write(out / 'held-wire-receipt.json', receipt)
        out.rename(args.output)
    print(digest)


def readiness_args(parser):
    for name in ('source-receipt', 'generated-receipt'):
        parser.add_argument('--' + name, required=True, type=Path)
    for field in ('config-sha256', 'source-sha256', 'generated-sha256'):
        parser.add_argument('--' + field, required=True)


def main():
    p = ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='mode', required=True)
    for mode, action in (('audit', fit_audit), ('release', release_held)):
        cmd = commands.add_parser(mode)
        readiness_args(cmd)
        cmd.add_argument('--output', type=Path, required=True)
        if mode == 'audit':
            for path in ('history', 'history-manifest', 'fit-root', 'fit-payload'):
                cmd.add_argument('--' + path, type=Path, required=True)
        else:
            for path in ('fit-release', 'held-plan', 'candidate'):
                cmd.add_argument('--' + path, type=Path, required=True)
            cmd.add_argument('--fit-release-sha256', required=True)
        cmd.set_defaults(action=action)
    args = p.parse_args()
    args.action(args)


if __name__ == '__main__':
    main()
