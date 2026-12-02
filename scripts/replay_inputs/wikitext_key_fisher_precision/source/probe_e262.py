"""Run the narrowly matched E262 development-only precision diagnosis."""
from argparse import ArgumentParser
from collections import Counter
from gc import collect
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from custody_e249 import read_json, readiness, release_gate
from fisher_core import need
from precision_core import derivative_controls, score_panel
from probe_e257 import load, make_noise
from run_e249 import batch_move, hash_path, import_model, param_pin, peak, runtime, score, write

HERE = Path(__file__).resolve().parent


def selected_snapshots(root, release, cfg, lock):
    rows = []
    for row in release['ordered_arms']:
        arm, seed = row['arm'], row['seed']
        if arm != lock['arm']:
            continue
        directory = root / f'seed-{seed}' / arm
        terminal = read_json(directory / 'terminal.json', row['terminal_sha256'])
        age = terminal['fixed_data_ages'][-1]
        need(terminal['arm'] == arm and terminal['seed'] == seed and terminal['pins'] == row['pins'] and
             terminal['held_text_or_offset_plan_opened'] is False and
             terminal['initial_tensor_sha256'] == row['initial_tensor_sha256'] and
             age == row['equal_data_final'] and age['steps'] == lock['age'] and
             [r['steps'] for r in terminal['fixed_data_ages']] == cfg['development_ages'],
             'Selected frozen terminal or original exact development baseline differs')
        checkpoint = directory / f"checkpoint-data-{age['steps']}.pt"
        need(checkpoint.stat().st_size == age['checkpoint']['bytes'] and
             hash_path(checkpoint) == age['checkpoint']['sha256'], 'Original final checkpoint pin changed')
        rows.append((row, age, checkpoint))
    need([rv[0]['seed'] for rv in rows] == lock['seeds'], 'Three original final key-first states absent or reordered')
    return rows


def fixed_geometry(x, cfg, original, lock):
    heads = cfg['model_shape'][1]
    pos = torch.tensor(original['scored_queries'], device=x.device)
    noise = make_noise(original, lock['first_e257_batch'],
                       (len(x), heads, x.shape[-1], cfg['model_shape'][0] // heads), x.device)
    return pos, noise


def generated_probe(model, cfg, original, lock):
    rows = np.random.default_rng(lock['generated_seed']).integers(0, 256,
                      size=(cfg['batch'], cfg['physical_row_bytes']), dtype=np.uint8)
    x, y = batch_move(rows)
    pos, noise = fixed_geometry(x, cfg, original, lock)
    measured = []
    torch.cuda.synchronize()
    for _ in range(2):
        start = monotonic()
        summary = score_panel(model, x, y, pos, noise, original, lock)
        torch.cuda.synchronize()
        measured.append((summary, monotonic()-start))
    need(measured[0][0] == measured[1][0], 'Generated mixed-precision aggregates did not repeat exactly')
    return {'exact_generated_aggregate_replay': True, 'native_no_op_and_original_endpoint_bits': True,
            'compiled_forward_ad_checks': derivative_controls(model, x, pos, noise, lock),
            'seconds_two_full_b16_panels': [dt for _, dt in measured]}


def summary(records, lock):
    total = {}
    for name in lock['directions']:
        dr = [record['diagnostic']['directions'][name] for record in records]
        total[name] = {'exact_fp32_jvp_fisher_mean': sum(d['exact_fp32_jvp_fisher'] for d in dr) / len(dr),
                       'exact_fp32_jvp_nll_derivative_mean': sum(d['exact_fp32_jvp_nll_derivative'] for d in dr) / len(dr),
                       'accuracy_classifications': {
                         metric: dict(Counter(d['accuracy'][metric]['classification'] for d in dr))
                         for metric in dr[0]['accuracy']}, 'radii': []}
        for i, theta in enumerate(lock['radii']):
            rows = [d['radii'][i] for d in dr]
            total[name]['radii'].append({'theta': theta, 'lanes': {
                lane: {metric: sum(r['lanes'][lane][metric] for r in rows) / len(rows)
                       for metric in rows[0]['lanes'][lane]} for lane in lock['lanes']}})
    return total


def main(a):
    start = monotonic()
    lock = read_json(HERE / 'LOCK_E262.json', a.lock_sha256)
    original = read_json(HERE / 'LOCK_E257.json', lock['e257_lock_sha256'])
    need((a.source_sha256, a.generated_sha256, a.config_sha256, a.fit_release_sha256) == tuple(lock[k] for k in
          ('source_receipt_sha256', 'generated_receipt_sha256', 'fit_config_sha256', 'fit_release_sha256')),
          'Opened an unregistered E249 authority')
    cfg, _, source, pins = readiness(a)
    env = runtime(cfg)
    # No TensorFloat-32 fallback in either math or derivative GEMM paths.
    torch.backends.cudnn.allow_tf32 = False
    need(all(cfg[k] == original[k] for k in ('seeds',)) and lock['radii'] == [original['main_angle'], original['half_angle']]
         and lock['rows'] == cfg['batch'] and lock['first_e257_batch'] == 0 and lock['layer'] == 0,
         'Frozen source lane differs from E257')
    authority = release_gate(a.fit_release, a.fit_release_sha256, source, cfg, pins)
    roster = selected_snapshots(a.fit_root, authority, cfg, lock)
    legacy = import_model(a.history, a.history_manifest, cfg)
    need(a.development_file.name == 'development-windows.u8' and not a.development_file.is_symlink(),
         'Only the bound, specifically named, publisher development panels are accepted')
    a.out.mkdir(mode=0o700)
    limits = lock['resources']
    torch.cuda.reset_peak_memory_stats()
    model, reload_s = load(legacy, cfg, *roster[0])
    try:
        canary = generated_probe(model, cfg, original, lock)
    except (RuntimeError, ValueError, NotImplementedError) as exc:
        write(a.out / 'generated-admission.json', {'study': lock['study'], 'passed': False,
              'phase': 'generated-native-and-forward-ad-controls', 'error_kind': type(exc).__name__,
              'generated_error': str(exc), 'original_development_source_opened': False})
        raise
    generated_peak = peak()
    del model
    collect()
    torch.cuda.empty_cache()
    # E249 full native baseline replay adds 16 B16 forward batches per seed.
    # One full generated precision panel includes >28 B16 primal evaluations.
    projected = (monotonic()-start + limits['projection_headroom'] * len(roster) *
                 (reload_s + 2*max(canary['seconds_two_full_b16_panels'])) + limits['closeout_seconds'])
    admit = projected <= limits['maximum_projection_seconds'] and max(generated_peak.values()) <= limits['max_allocator_bytes']
    admission_pin = write(a.out / 'generated-admission.json', {'study': lock['study'], 'passed': admit,
        'checks': canary, 'projected_wall_s': projected, 'gpu_allocator': generated_peak,
        'original_development_source_opened': False, 'held_or_train_source_opened': False})
    need(admit, 'Generated resource gate stopped before native data')

    raw = a.development_file.read_bytes()
    need(len(raw) == cfg['development_windows'] * cfg['physical_row_bytes'] and
         sha256(raw).hexdigest() == source['development_window_bytes_sha256'], 'Exact development panel differs')
    dev = np.frombuffer(raw, dtype=np.uint8).reshape((cfg['development_windows'], cfg['physical_row_bytes']))
    order = sorted(range(len(dev)), key=lambda i: sha256(f"{original['subset_salt']}:{i}".encode()).hexdigest())
    selected = dev[order[:original['subsample']][:lock['rows']]]
    x, y = batch_move(selected)
    pos, noise = fixed_geometry(x, cfg, original, lock)
    records = []
    for row, age, p in roster:
        need(monotonic()-start < limits['application_seconds'], 'Application wall cap crossed')
        torch.cuda.reset_peak_memory_stats()
        model, _ = load(legacy, cfg, row, age, p)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            archived = score(model, dev, cfg['batch'])
        need(archived == age['development'], 'Native complete-development replay differs from original fit receipt')
        model.eval()
        before = param_pin(model)
        metrics = score_panel(model, x, y, pos, noise, original, lock)
        need(before == param_pin(model), 'Precision probe mutated checkpoint parameters')
        resources = peak()
        need(max(resources.values()) <= limits['max_allocator_bytes'], 'Fixed L4 allocator cap crossed')
        records.append({'seed': row['seed'], 'checkpoint_sha256': age['checkpoint']['sha256'],
                        'exact_original_full_development_metric_replay': True, 'parameters_unchanged': True,
                        'diagnostic': metrics, 'gpu_allocator': resources})
        del model
        collect()
        torch.cuda.empty_cache()
    elapsed = monotonic()-start
    need(elapsed <= limits['application_seconds'], 'Application wall cap crossed')
    print(write(a.out / 'aggregate.json', {'study': lock['study'], 'status': 'completed-development-only',
        'source_receipt_sha256': a.source_sha256, 'fit_release_sha256': a.fit_release_sha256,
        'lock_sha256': a.lock_sha256, 'e257_safe_aggregate_sha256': lock['e257_safe_aggregate_sha256'],
        'generated_admission_sha256': admission_pin, 'seeds': lock['seeds'], 'age': lock['age'], 'arm': lock['arm'],
        'development_articles': lock['rows'], 'query_sites_per_article': len(pos), 'native_held_training_opened': False,
        'per_article_logits_tangents_or_content_output': False, 'tf32_enabled': False, 'reference': 'fp32_math_widened_BF16_QKV',
        'runtime': env, 'elapsed_s': elapsed, 'by_seed': records, 'fixed_seed_means': summary(records, lock)}))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for k in ('fit-release', 'fit-root', 'generated-receipt', 'source-receipt', 'history', 'history-manifest',
              'development-file', 'out'):
        p.add_argument('--' + k, type=Path, required=True)
    for k in ('lock-sha256', 'config-sha256', 'source-sha256', 'generated-sha256', 'fit-release-sha256'):
        p.add_argument('--' + k, required=True)
    main(p.parse_args())
