"""Generated CPU contract for E249 clock, fit custody and exact historical shape."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from fit_schedule_e243 import TimeMatch, boundaries
from run_e249 import FIT_CONFIG_SHA, HERE, SOURCE_LOCK_SHA, SOURCE_STUDY, build, checked, freeze_cpu, import_model, open_fit_data, projected, source_gate


def fail(fn):
    try:
        fn()
    except (ValueError, OSError):
        return
    raise AssertionError('expected to stop')


def test_schedule(cfg):
    marks = boundaries(cfg)
    assert 4883 in marks and 4864 in marks and 4896 in marks
    assert all(0 < hi - lo <= 32 for lo, hi in zip(marks, marks[1:]))
    clocks = []
    for speed in (.0104, .0108, .0112):
        time = TimeMatch(32, 58., 60.)
        rows = []
        previous = 0
        for at in marks[1:]:
            rows.append({'through': at, 'optimizer_loop_s': (at - previous) * speed})
            previous = at
            time.observe(at, fsum(row['optimizer_loop_s'] for row in rows))
            if time.right_bound and previous >= 4883:
                break
        registry = time.elapsed_registry(rows, 4883)
        assert registry['last_complete_time_step'] % 32 == 0 and registry['next_complete_time_step'] % 32 == 0
        assert registry['matched_optimizer_loop_s'] <= 60 < registry['next_optimizer_loop_s']
        clocks.append(registry['last_complete_time_step'])
    clock = TimeMatch(32, 58., 60.)
    clock.observe(32, 57.)
    assert clock.observe(64, 58.) and clock.observe(96, 60.) and not clock.observe(128, 60.1)
    assert clock.right_bound == (128, 60.1)
    clock = TimeMatch(32, 58., 60.)
    clock.observe(32, 57.9)
    fail(lambda: clock.observe(64, 60.1))
    assert not TimeMatch(32, 58., 60.).observe(4883, 59.0)
    return clocks


def generated_arms(cfg):
    rows = [{'steps': 32, 'labels': 65536, 'optimizer_loop_s': .33} for _ in range(3)]
    return {arm: {'initial_tensor_sha256': 'a' * 64, 'startup_s': 1., 'timed_chunks': rows,
                  'evaluation_probe_s': .2, 'checkpoint_probe_s': .8,
                  'fidelity': {'active_key_layout': layout, 'untreated_bits_exact': True,
                               'causal_mask_canary_exact': True, 'bf16_max_relative_key_norm_delta': .002},
                  'peak': {'allocated_bytes': 80000000, 'reserved_bytes': 80000000}}
            for arm, layout in {'identity': ['identity'] * 3,
                               'key-first': ['key', 'identity', 'identity'], 'key-all': ['key'] * 3}.items()}


def fixture_custody(cfg):
    from types import SimpleNamespace
    with TemporaryDirectory() as t:
        work = Path(t)
        packed = work / 'fit-only'
        packed.mkdir()
        small = {**cfg, 'train_windows': 4, 'development_windows': 2, 'physical_row_bytes': 3}
        source_fields = {}
        for path, value, field in [('train-windows.u8', bytes(range(12)), 'train_window_bytes_sha256'),
                                   ('development-windows.u8', bytes(range(30, 36)), 'development_window_bytes_sha256')]:
            (packed / path).write_bytes(value)
            source_fields[field] = sha256(value).hexdigest()
        tape = np.asarray([2, 3, 0, 1], dtype='<u4').tobytes()
        for i in cfg['seeds']:
            (packed / f'fit-order-{i}.u32le').write_bytes(tape)
        source_fields['fit_index_tape_sha256'] = {str(s): sha256(tape).hexdigest() for s in cfg['seeds']}
        train, dev, indices = open_fit_data(packed, cfg['seeds'][0], small, source_fields)
        assert train[indices[0]].tolist() == [6, 7, 8] and dev[0].tolist() == [30, 31, 32]
        surprise = packed / 'held-private'
        surprise.mkdir()
        fail(lambda: open_fit_data(packed, cfg['seeds'][0], small, source_fields))
        surprise.rmdir()
        bad = {**source_fields, 'train_window_bytes_sha256': '0' * 64}
        fail(lambda: open_fit_data(packed, cfg['seeds'][0], small, bad))
        src = {'status': 'qualified_source_only', 'study': SOURCE_STUDY, 'source_lock_sha256': SOURCE_LOCK_SHA, 'global_fresh_window_gate_passed': True,
               'candidate_selection_started_before_global_occurrence_count': False,
               'global_occurrence_census': {'reconstructed_E243_selected_cases': 0},
               'held_text_written': False, 'model_outcomes_opened': 0, 'physical_window_bytes': cfg['physical_row_bytes'],
               'train_windows': cfg['train_windows'], 'development_components': cfg['development_windows'],
               'held_components': cfg['development_windows'], 'exact_role_and_aligned_prior_window_overlap': 0,
               'title_projection_counts': {'e209_historical_inventory_union': 45079, 'e209_scored_original_titles': 480}}
        entries = generated_arms(cfg)
        timing = {'active_trials': entries, 'study': cfg['study'], 'config_sha256': FIT_CONFIG_SHA,
                  'runtime': cfg['runtime'], 'generated_only': True, 'native_prose_or_old_scores_opened': False,
                  'gate': projected(entries, cfg), 'application_elapsed_s': 10.}
        assert timing['gate']['generated_admitted']
        args = SimpleNamespace(source_receipt=work / 'source.json', generated_receipt=work / 'timing.json', config_sha256=FIT_CONFIG_SHA)
        raw = json.dumps(src).encode()
        args.source_receipt.write_bytes(raw)
        args.source_sha256 = sha256(raw).hexdigest()
        raw = json.dumps(timing).encode()
        args.generated_receipt.write_bytes(raw)
        args.generated_sha256 = sha256(raw).hexdigest()
        assert source_gate(args, cfg, cfg['runtime']) == src
        invalid = {**src, 'study': cfg['study']}
        raw = json.dumps(invalid).encode()
        args.source_receipt.write_bytes(raw)
        args.source_sha256 = sha256(raw).hexdigest()
        fail(lambda: source_gate(args, cfg, cfg['runtime']))
        invalid = {**src, 'global_fresh_window_gate_passed': False}
        raw = json.dumps(invalid).encode()
        args.source_receipt.write_bytes(raw)
        args.source_sha256 = sha256(raw).hexdigest()
        fail(lambda: source_gate(args, cfg, cfg['runtime']))
        raw = json.dumps(src).encode()
        args.source_receipt.write_bytes(raw)
        args.source_sha256 = sha256(raw).hexdigest()
        entries['key-all']['peak']['reserved_bytes'] = cfg['peak_allocator_bytes'] + 1
        raw = json.dumps(timing).encode()
        args.generated_receipt.write_bytes(raw)
        args.generated_sha256 = sha256(raw).hexdigest()
        fail(lambda: source_gate(args, cfg, cfg['runtime']))
        return 5


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--history-manifest', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(checked(HERE / 'FIT_CONFIG_E243.json', FIT_CONFIG_SHA))
    torch.set_num_threads(1)
    legacy = import_model(args.history, args.history_manifest, cfg)
    test_shapes = []
    for arm in cfg['execution_order'][str(cfg['seeds'][0])]:
        model, state, first = build(legacy, cfg, arm, cfg['seeds'][0], device='cpu')
        assert not state.state
        test_shapes.append(first)
        del model, state
    assert len(set(test_shapes)) == 1
    mutable = torch.tensor([1.])
    copied = freeze_cpu({'var': mutable})
    mutable[0] = 2.
    assert copied['var'].item() == 1.
    record = {'status': 'pass', 'exact_historical_parameter_initialization_across_arms': True,
              'fixed_parameter_count': cfg['model_shape'][-1], 'exact_frozen_state_copy': True,
              'generated_time_match_steps_three_mock_rates': test_schedule(cfg),
              'distinct_gate_mutations_rejected': fixture_custody(cfg), 'any_native_rows_or_weights_opened': False,
              'torch': torch.__version__}
    print(json.dumps(record, sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
