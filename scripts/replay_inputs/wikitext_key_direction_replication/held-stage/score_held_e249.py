"""Score only exact independently released E249 endpoints, keeping row scores off disk."""
from argparse import ArgumentParser
from gc import collect
from math import exp, log
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from custody_e249 import (HELD_LOCK_SHA, WINDOW_STATUS, authentic_schema, check_snapshot, read_json, readiness,
                          readiness_args, release_gate)
from geometry_e243 import LAYER_CELLS
from run_e249 import SOURCE_STUDY, batch_move, build, checked, hash_path, import_model, need, peak, runtime, write


BUDGETS = ('equal_data', 'equal_time')
ARMS = tuple(LAYER_CELLS)


def metrics(nll_per_byte, correct, width):
    loss = float(nll_per_byte.mean())
    return {'nats_per_byte': loss, 'byte_perplexity': exp(loss), 'bits_per_byte': loss / log(2),
            'next_byte_accuracy': float(correct.mean()) / width}


def contrasts(values, indices, seeds):
    seed_means = values.mean(axis=1)
    cases = values.mean(axis=0)
    distribution = cases[indices].mean(axis=1)
    return {'fixed_seed_mean': float(cases.mean()), 'by_seed': {str(k): float(v) for k, v in zip(seeds, seed_means, strict=True)},
            'paired_95_interval_conditional_on_seeds': np.quantile(distribution, [.025, .975]).tolist(),
            'strictly_positive_seed_count': int((seed_means > 0).sum())}


def reaches_gain_metric(row, locked):
    return (row['fixed_seed_mean'] >= locked['minimum_loss_gain'] and row['paired_95_interval_conditional_on_seeds'][0] > 0 and
            row['strictly_positive_seed_count'] >= locked['minimum_positive_seed_count'])


def reduce(samples, cfg, locked, time_available):
    expected = ('equal_data', 'equal_time') if time_available else ('equal_data',)
    need(set(samples) == set(expected), 'wrong complete scoring budgets')
    seeds = cfg['seeds']
    n = locked['physical_max_held_rows']
    width = cfg['physical_row_bytes'] - 1
    index = np.random.default_rng(locked['bootstrap_seed']).integers(0, n, size=(locked['bootstrap_draws'], n))
    metrics_by_budget = {}
    for budget in expected:
        nll, right = samples[budget]
        need(nll.shape == right.shape == (len(seeds), len(ARMS), n) and np.isfinite(nll).all() and
             (nll >= 0).all() and np.issubdtype(right.dtype, np.integer) and (right >= 0).all() and (right <= width).all(),
             'nonfinite scores or changed pair denominator')
        l = nll / width
        right = right.astype(np.int64, copy=False)
        absolute_seed = {str(seed): {arm: metrics(l[i, j], right[i, j], width) for j, arm in enumerate(ARMS)}
                         for i, seed in enumerate(seeds)}
        absolute = {arm: metrics(l[:, j], right[:, j], width) for j, arm in enumerate(ARMS)}
        losses = {'identity_minus_key_first': l[:, 0] - l[:, 1], 'identity_minus_key_all': l[:, 0] - l[:, 2],
                  'key_first_minus_key_all_loss': l[:, 1] - l[:, 2]}
        accuracy = {'key_first_minus_identity_accuracy': (right[:, 1] - right[:, 0]) / width,
                    'key_all_minus_identity_accuracy': (right[:, 2] - right[:, 0]) / width,
                    'key_first_minus_key_all_accuracy': (right[:, 1] - right[:, 2]) / width}
        metrics_by_budget[budget] = {'fixed_seed_absolute': absolute, 'absolute_by_seed': absolute_seed,
                                     'loss_contrasts': {name: contrasts(v, index, seeds) for name, v in losses.items()},
                                     'accuracy_contrasts': {name: contrasts(v, index, seeds) for name, v in accuracy.items()}}
    primary = metrics_by_budget['equal_data']['loss_contrasts']['identity_minus_key_all']
    calls = {'primary_full_key_gain_at_fixed_data_passed': reaches_gain_metric(primary, locked),
             'historical_point_threshold_at_fixed_data_crossed': primary['fixed_seed_mean'] >= locked['descriptive_historical_point_gain'],
             'key_first_gain_at_equal_time_passed': None, 'key_first_noninferiority_to_key_all_at_equal_time_passed': None}
    if time_available:
        companion = metrics_by_budget['equal_time']['loss_contrasts']
        calls['key_first_gain_at_equal_time_passed'] = reaches_gain_metric(companion['identity_minus_key_first'], locked)
        calls['key_first_noninferiority_to_key_all_at_equal_time_passed'] = (
            companion['key_first_minus_key_all_loss']['paired_95_interval_conditional_on_seeds'][1] <=
            locked['key_first_noninferiority_loss_margin'])
    return {'held_articles': n, 'held_labels_per_checkpoint': n * width, 'budget_metrics': metrics_by_budget,
            'decisions': calls, 'bootstrap_unit': 'paired independently reserved article component',
            'bootstrap_draws': locked['bootstrap_draws'], 'bootstrap_seed': locked['bootstrap_seed'],
            'seed_scope': 'equal fixed weight across the three paired treatment seeds',
            'equal_time_admitted_for_all_seeds': time_available,
            'practical_thresholds': {'min_nll_gain': locked['minimum_loss_gain'], 'min_positive_seed_count': locked['minimum_positive_seed_count'],
                                     'historical_descriptive_point_gain': locked['descriptive_historical_point_gain'],
                                     'key_first_max_ni_upper': locked['key_first_noninferiority_loss_margin']}}


@torch.inference_mode()
def measure_model(net, data, batch_size):
    net.eval()
    totals, hits = [], []
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for start in range(0, len(data), batch_size):
            x, y = batch_move(data[start:start + batch_size])
            out = net(x).float()
            token_nll = F.cross_entropy(out.flatten(0, 1), y.flatten(), reduction='none').reshape(y.shape)
            totals.append(token_nll.double().sum(dim=1))
            hits.append((out.argmax(dim=-1) == y).sum(dim=1))
    torch.cuda.synchronize()
    return torch.cat(totals).cpu().numpy(), torch.cat(hits).cpu().numpy()


def endpoints(fit_root, fit_release, cfg):
    use_time = fit_release['equal_time_confirmatory_eligible']
    plan = []
    for r in fit_release['ordered_arms']:
        path = fit_root / f"seed-{r['seed']}" / r['arm']
        fixed = r['equal_data_final']
        need(fixed['steps'] == cfg['fixed_data_steps'], 'wrong fixed data checkpoint age')
        pair = [('equal_data', path / f"checkpoint-data-{fixed['steps']}.pt", 'equal-data-age', fixed['steps'], fixed)]
        if use_time:
            timed = r['equal_time_final']
            need(timed is not None and cfg['time_floor_s'] <= timed['matched_optimizer_loop_s'] <= cfg['time_cap_s'],
                 'incomplete eligible timing pair')
            pair.append(('equal_time', path / 'checkpoint-time.pt', 'equal-time', timed['last_complete_time_step'], timed))
        for _, checkpoint, _, _, receipt in pair:
            pin = receipt['checkpoint']
            need(pin['bytes'] == checkpoint.stat().st_size and hash_path(checkpoint) == pin['sha256'],
                 'selected checkpoint changed before held open')
        plan.append((r, pair))
    return plan


def main(args):
    start = monotonic()
    cfg, locked, source, pins = readiness(args)
    frozen = release_gate(args.fit_release, args.fit_release_sha256, source, cfg, pins)
    width = cfg['physical_row_bytes']
    n = locked['physical_max_held_rows']
    wr = read_json(args.wire_receipt, args.wire_receipt_sha256)
    need(wr['study'] == SOURCE_STUDY and wr['status'] == WINDOW_STATUS and wr['pins'] == pins and
         wr['fit_release_sha256'] == args.fit_release_sha256 and wr['held_plan_sha256'] == source['held_plan_sha256'] and
         wr['held_rows'] == n and wr['width'] == width and wr['complete_fit_release_verified_before_held_opened'] is True and
         wr['model_outcomes_opened'] is False and wr['equal_time_confirmatory_eligible'] is frozen['equal_time_confirmatory_eligible'] and
         args.output.parent.is_dir() and not args.output.exists(), 'invalid exact held role seal or output')
    env = runtime(cfg)
    legacy = import_model(args.history, args.history_manifest, cfg)
    plan = endpoints(args.fit_root, frozen, cfg)
    wire = args.wire_receipt.parent / 'held.u8'
    need(wire.stat().st_size == n * width, 'sealed held wire length differs')
    data = np.frombuffer(checked(wire, wr['held_wire_sha256']), dtype=np.uint8).reshape(n, width)
    need(len({row.tobytes() for row in data}) == n, 'held payload repeats')
    use_time = frozen['equal_time_confirmatory_eligible']
    shape = (len(cfg['seeds']), len(ARMS), n)
    samples = {budget: (np.full(shape, np.nan), np.full(shape, -1, dtype=np.int64))
               for budget in BUDGETS[:2 if use_time else 1]}
    timings = {}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for record, pair in plan:
            seed, arm = record['seed'], record['arm']
            net, opt, initial = build(legacy, cfg, arm, seed)
            need(initial == record['initial_tensor_sha256'], 'held fit reload cannot recreate paired initialization')
            schema = authentic_schema(net)
            i, j = cfg['seeds'].index(seed), ARMS.index(arm)
            for budget, path, phase, at, cp in pair:
                need(monotonic() - start <= locked['held_scorer_application_s'], 'held scorer crossed app wall')
                torch.cuda.reset_peak_memory_stats()
                state = check_snapshot(path, cp['checkpoint'], seed, arm, phase, at, cp['training_prefix_sha256'], record['pins'], schema, cfg)
                net.load_state_dict(state['model'], strict=True)
                del state
                torch.cuda.synchronize()
                before = monotonic()
                losses, exact = measure_model(net, data, cfg['batch'])
                elapsed = monotonic() - before
                hardware = peak()
                need(max(hardware.values()) <= cfg['peak_allocator_bytes'], 'held scorer crossed device cap')
                samples[budget][0][i, j] = losses
                samples[budget][1][i, j] = exact
                timings[f'{budget}:{seed}:{arm}'] = {'held_forward_and_byte_scoring_wall_s': elapsed, 'peak': hardware,
                                                      'serialized_identity_and_scores_reloaded': True, 'optimizer_step': at}
            del net, opt
            collect()
            torch.cuda.empty_cache()
    elapsed = monotonic() - start
    need(elapsed <= locked['held_scorer_application_s'], 'held scorer crossed application wall before aggregate')
    aggregate = reduce(samples, cfg, locked, use_time)
    result = {'study': SOURCE_STUDY, 'status': 'complete-held-aggregate-only', 'runtime': env, 'pins': pins,
              'held_lock_sha256': HELD_LOCK_SHA, 'fit_release_sha256': args.fit_release_sha256,
              'held_wire_receipt_sha256': args.wire_receipt_sha256, 'held_timed_scoring': timings,
              'fixed_data_training_by_fit': [{key: value for key, value in r.items() if key in
                                             {'seed', 'arm', 'fixed_data_loop_s', 'fixed_data_labels_per_s', 'timed_stop', 'peak'}}
                                             for r in frozen['ordered_arms']],
              'application_elapsed_s': elapsed, 'held_row_metrics_or_payload_exported': False, **aggregate}
    print(write(args.output, result))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    readiness_args(p)
    for path in ('history', 'history-manifest', 'fit-release', 'wire-receipt', 'fit-root', 'output'):
        p.add_argument('--' + path, type=Path, required=True)
    for field in ('fit-release-sha256', 'wire-receipt-sha256'):
        p.add_argument('--' + field, required=True)
    main(p.parse_args())
