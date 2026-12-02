"""Generated serialized optimizer, paired timing, private release and contrast checks."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import custody_e249 as custody
from fit_schedule_e243 import TimeMatch, boundaries
from run_e249 import FIT_CONFIG_SHA, HERE, build, freeze_cpu, import_model, param_pin, save_snapshot
from score_held_e249 import reduce


def stop(fn):
    try:
        fn()
    except (ValueError, OSError):
        return
    raise AssertionError('expected registered rejection')


def intervals(cfg, speed, burst=None):
    rows = []
    clock = TimeMatch(cfg['chunk_steps'], cfg['time_floor_s'], cfg['time_cap_s'])
    stop_reason = None
    last = 0
    for at in boundaries(cfg)[1:]:
        duration = (at - last) * speed if at != burst else 3.
        rows.append({'from': last, 'through': at, 'steps': at - last, 'optimizer_loop_s': duration,
                     'labels': (at - last) * cfg['batch'] * (cfg['physical_row_bytes'] - 1)})
        last = at
        if not stop_reason:
            try:
                clock.observe(at, fsum(r['optimizer_loop_s'] for r in rows))
            except ValueError:
                stop_reason = 'no-valid-regular-boundary'
        if at >= cfg['fixed_data_steps'] and (clock.right_bound or stop_reason):
            break
    timed = clock.elapsed_registry(rows, cfg['fixed_data_steps']) if clock.right_bound else None
    return {'physical_optimizer_steps': last, 'training_intervals': rows, 'timed': timed,
            'timed_stop': stop_reason if stop_reason else ('hard-step-cap-before-right-time-bracket' if not timed else None)}


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(4, 3)
        self.lm_head = nn.Linear(3, 4, bias=False)

    def forward(self, i):
        return self.lm_head(self.token_embedding(i)).sum()


def snapshots(cfg, tmp):
    torch.manual_seed(19)
    model = Small()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    schema = custody.authentic_schema(model)
    base = {'kind': custody.CHECKPOINT_KIND, 'arm': 'identity', 'seed': 7, 'phase': 'equal-data-age',
            'ordered_training_prefix_sha256': sha256(b'generated').hexdigest(), 'pins': {'test': 'only-generated'},
            'rng_cpu': torch.get_rng_state(), 'rng_cuda': torch.get_rng_state()}
    for age in (0,1):
        data = {**base, 'step': age, 'model': freeze_cpu(model.state_dict()), 'optimizer': freeze_cpu(opt.state_dict())}
        path = tmp / f'synthetic-{age}.pt'
        pin = save_snapshot(path, data)
        kwargs = (path, pin, 7, 'identity', 'equal-data-age', age, base['ordered_training_prefix_sha256'], base['pins'], schema, cfg)
        x = custody.check_snapshot(*kwargs, expected_initial=param_pin(model) if not age else None)
        assert x['step'] == age
        stop(lambda: custody.check_snapshot(*kwargs[:5], age + 1, *kwargs[6:]))
        if not age:
            model(torch.tensor([0, 1, 2])).backward()
            opt.step()
        else:
            data['optimizer']['state'][0]['step'] = torch.tensor(2.)
            wrong = tmp / 'bad-slot.pt'
            rebuilt = save_snapshot(wrong, data)
            stop(lambda: custody.check_snapshot(wrong, rebuilt, *kwargs[2:]))


def role_tests(cfg, tmp):
    c = {**cfg, 'physical_row_bytes': 4, 'development_windows': 2}
    rows = ['leading separate fragment\n', ' = Doc one = \n', 'beforeQRab\n', ' = Doc two = \n', 'MASKkeep\n', ' = Terminal = \n', 'realending']
    plan = {'width': 4, 'entries': [{'component_sha256': sha256(b'case-2').hexdigest(), 'article_ordinal': 1, 'start_byte': 4,
                                     'window_sha256': sha256(b'keep').hexdigest()},
                                    {'component_sha256': sha256(b'case-1').hexdigest(), 'article_ordinal': 0, 'start_byte': 0,
                                     'window_sha256': sha256(b'befo').hexdigest()}]}
    assert custody.materialize(plan, rows, c, 2048) == b'keepbefo'
    stop(lambda: custody.materialize({**plan, 'entries': [plan['entries'][0]] * 2}, rows, c, 2048))
    invalid = {**plan, 'entries': [{**plan['entries'][0], 'start_byte': 1}, plan['entries'][1]]}
    stop(lambda: custody.materialize(invalid, rows, c, 2048))
    invalid = {**plan, 'entries': [{**plan['entries'][0], 'article_ordinal': 2}, plan['entries'][1]]}
    stop(lambda: custody.materialize(invalid, rows, c, 2048))
    bad_release = tmp / 'fake-release.json'
    bad_release.write_bytes(b'{"status":"filtered-out"}')
    wrong = SimpleNamespace(fit_release=bad_release, fit_release_sha256=sha256(bad_release.read_bytes()).hexdigest())
    with patch.object(custody, 'readiness', return_value=(c, {}, {}, {})), patch.object(custody, 'file_attest') as opened:
        stop(lambda: custody.release_held(wrong))
        assert not opened.called
    return len(plan['entries'])


def reduction(cfg, locked):
    n = 9
    width = cfg['physical_row_bytes'] - 1
    rules = {**locked, 'physical_max_held_rows': n, 'bootstrap_draws': 257}
    sample = np.full((3, 3, n), 1.5)
    effects = np.linspace(.011, .018, n)
    sample[:, 1, :] -= .001
    sample[:, 2, :] -= effects
    hits = np.repeat(np.array([12,13,15], dtype=np.int64)[None,:,None], repeats=3, axis=0).repeat(n, axis=2)
    time = np.full((3, 3, n), 1.2)
    time[:, 1, :] -= .006 + np.linspace(0,.001,n)
    time[:, 2, :] -= .008 + np.linspace(0,.001,n)
    actual = reduce({'equal_data': (sample * width, hits), 'equal_time': (time * width, hits)}, cfg, rules, True)
    assert all(actual['decisions'].values())
    reg = actual['budget_metrics']['equal_data']['loss_contrasts']['identity_minus_key_all']
    np.testing.assert_allclose(reg['fixed_seed_mean'], np.mean(effects))
    draw = np.random.default_rng(rules['bootstrap_seed']).integers(0,n,(rules['bootstrap_draws'],n))
    population = [float(sum(effects[i] for i in indices) / n) for indices in draw]
    np.testing.assert_allclose(reg['paired_95_interval_conditional_on_seeds'], np.quantile(population,[.025,.975]))
    assert reduce({'equal_data': (sample * width, hits)}, cfg, rules, False)['decisions']['key_first_gain_at_equal_time_passed'] is None
    weaker = sample.copy()
    weaker[1:, 2] = weaker[1:, 0] + .0001
    incomplete = reduce({'equal_data': (weaker * width, hits)}, cfg, rules, False)
    assert not incomplete['decisions']['primary_full_key_gain_at_fixed_data_passed']
    return actual['decisions']


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--history', type=Path, required=True)
    p.add_argument('--history-manifest', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = custody.read_json(HERE / 'FIT_CONFIG_E243.json', FIT_CONFIG_SHA)
    locked = custody.read_json(HERE / 'HELD_LOCK_E249.json', custody.HELD_LOCK_SHA)
    legacy = import_model(args.history, args.history_manifest, cfg)
    model, opt, _ = build(legacy, cfg, 'identity', cfg['seeds'][0], device='cpu')
    schema = custody.authentic_schema(model)
    assert len(schema) == len(list(model.parameters())) and [n for n,p in model.named_parameters()] == [n for n,s,d in schema]
    assert model.state_dict()['lm_head.weight'].data_ptr() != model.state_dict()['token_embedding.weight'].data_ptr()
    del model,opt
    matched = intervals(cfg, .0106)
    assert custody.timing_replay(matched, cfg)[1]['last_complete_time_step'] == 5632
    too_fast = intervals(cfg, .004)
    assert custody.timing_replay(too_fast, cfg)[1] is None
    missed = intervals(cfg, .0100, burst=5792)
    assert missed['timed_stop'] == 'no-valid-regular-boundary' and custody.timing_replay(missed, cfg)[1] is None
    stop(lambda: custody.timing_replay({**matched, 'timed': {**matched['timed'], 'matched_optimizer_loop_s': 58.0}}, cfg))
    with TemporaryDirectory() as temp:
        work = Path(temp)
        snapshots(cfg, work)
        recovered = role_tests(cfg, work)
    synthetic_decisions = reduction(cfg, locked)
    row = {'status': 'pass', 'generated_only': True, 'checked_optimizer_phase_ages': [0,1],
           'preceding_loaded_model_schema_verified': True, 'independent_time_bracket_and_two_failure_paths': 3,
           'held_release_before_corpus_guard_tested': True, 'generated_held_offsets_independently_replayed': recovered,
           'all_three_gates_and_missing_time_fixture_checked': len(synthetic_decisions) == 4, 'native_held_rows_opened': 0}
    print(json.dumps(row, sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
