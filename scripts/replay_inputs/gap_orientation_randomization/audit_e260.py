"""Read sealed orientation outcomes in original custody and emit only fixed aggregate math."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from orientation_law import assess, need, shared_moments

HERE = Path(__file__).resolve().parent
LOCK_SHA = 'f799dd95d741afedee87c2503ecb18a850062e273a962b601e47d65a2ad44f2b'
MANIFESTS = ('E255_STAGE.sha256', 'E248_STAGE.sha256', 'E236_STAGE.sha256', 'E236_PROSPECTIVE.sha256',
             'E209_READER_STAGE.sha256', 'E191_READER_INPUTS.sha256')


def checked_blob(path, pin, cap=16 << 20):
    size = path.stat().st_size
    need(0 < size <= cap, 'attested file has invalid size')
    raw = path.read_bytes()
    need(len(raw) == size and sha256(raw).hexdigest() == pin, 'attested file SHA or bytes changed')
    return raw


def raw_json(record):
    return (json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()


def load_inherited(path, root_manifest_sha):
    cat = {MANIFESTS[0]: root_manifest_sha}
    for name in MANIFESTS:
        manifest = checked_blob(path / name, cat[name], 1 << 20)
        for line in manifest.decode().splitlines():
            pin, token = line.split('  ', 1)
            rel = PurePosixPath(token)
            need(not rel.is_absolute() and not any(p.startswith('.') for p in rel.parts), 'unsafe inherited stage path')
            if token not in cat:
                cat[token] = pin
            else:
                need(cat[token] == pin, 'inconsistent inherited fingerprint')
            checked_blob(path / token, pin)
    sys.path.insert(0, str(path.resolve()))
    module = importlib.import_module('grade_e255')
    need(Path(module.__file__).resolve().parent == path.resolve(), 'incorrect inherited source module')
    return module, cat


def old_assignment(author_ids, domain):
    need(len(author_ids) > 0 and len(author_ids) % 2 == 0 and len(set(author_ids)) == len(author_ids),
         'old native assignment source identity mismatch')
    digests = [sha256(raw_json([domain, row])).hexdigest() for row in author_ids]
    need(len(set(digests)) == len(author_ids), 'ambiguous old prospective role hash tie')
    order = sorted(range(len(author_ids)), key=digests.__getitem__)
    in_mirror = set(order[len(order) // 2:])
    return tuple(int(i in in_mirror) for i in range(len(order)))


def hash_assignment(n, domain):
    return tuple(sha256((domain + '/' + str(i)).encode('ascii')).digest()[0] % 2 for i in range(n))


def save(path, report):
    raw = raw_json(report)
    with open(path, 'xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps({'status': report['status'], 'aggregate_sha256': sha256(raw).hexdigest()}, sort_keys=True), flush=True)


def audited_calculations(args, lock, stage):
    predecessor = json.loads(checked_blob(args.e255_aggregate, lock['e255_aggregate_sha256']))
    stage_api, stage_pins = load_inherited(args.e255_stage, lock['e255_stage_manifest_sha256'])
    e248 = json.loads(checked_blob(args.e248_aggregate, lock['e248_aggregate_sha256']))
    need(predecessor['aggregate_only'] is True and predecessor['original_e209_full_grade_replayed_exactly'] is True and
         predecessor['upstream_e248_cpu_summary_sha256'] == lock['e248_aggregate_sha256'] and
         predecessor['original_e209_held_grade_sha256'] == lock['e209_aggregate_sha256'] and
         predecessor['pre_role_admission_sha256'] == lock['e255_pre_role_sha256'] and
         predecessor['held_normalized_title_groups'] == lock['held_rows'] and predecessor['held_selection_or_fitting'] is False and
         predecessor['per_case_values_written'] is False and predecessor['checkpoint_order'] == e248['checkpoint_order'] == lock['checkpoint_order'] and
         predecessor['score_lock_sha256'] == stage_pins['SCORE_LOCK_E255.json'], 'prior complete E255 sealed aggregate changed')
    design = stage_api.design_e255()
    _, e209, _, _, source, e248_lock, _, _, _, e255_lock, original, roster = design
    need(tuple(lock['checkpoint_order']) == roster and e255_lock['upstream_held_decision_sha256'] == lock['e209_aggregate_sha256'] and
         source['rows'] == lock['held_rows'] and lock['exactly_balanced_mirror_rows'] * 2 == lock['held_rows'],
         'analysis fixed role and checkpoint denominator do not match')
    pins = lock['e248_terminal_sha256']
    need(len(args.terminal) == len(pins) == 3 and all(pin == e248['checkpoints'][tag]['terminal_sha256']
         for tag, pin in zip(roster, pins, strict=True)), 'inherited exact terminal roster changed')
    raw_opaque = hash_assignment(lock['held_rows'], e248_lock['one_view_salt'])
    run_args = SimpleNamespace(e209=Path(lock['hpg_e209_custody']), calibration_run=args.calibration_run,
                               terminal=list(zip(args.terminal, pins, strict=True)),
                               e248_summary=(args.e248_aggregate, lock['e248_aggregate_sha256']), output=stage)
    pin, held, margins, offsets, policy, _ = stage_api.pre_role(run_args, design)
    pre = json.loads(checked_blob(stage / 'pre-role-admission.json', lock['e255_pre_role_sha256']))
    need(pin == lock['e255_pre_role_sha256'] and pre['held_roles_read'] is False and
         pre['policy_selected_opaque_order_digest'] == sha256(bytes(raw_opaque)).hexdigest() and
         pre['all_three_exact_historical_peer_schedule_and_every_timed_focal'] is True, 'prior pre-role receipt or exact opaque hash changed')
    base = run_args.e209 / 'held-grade-after-seal-v1' / 'source-qualified' / 'held'
    held.blind_source = base / 'reader-private' / 'source.json'
    held.gold = base / 'scorer-private' / 'labels.json'
    truth, assigned, nearest = stage_api.source_gold(held, source, e209)
    stage_api.replay_original(margins, offsets, truth, assigned, nearest, e209, original)
    native_role = stage_api.checked(held.gold, source['qualified_scorer_sha256'])
    stable_source_lock = json.loads(checked_blob(args.e255_stage / 'SOURCE_LOCK_E209.json', stage_pins['SOURCE_LOCK_E209.json']))
    exact_old = old_assignment(tuple(r['author_id'] for r in native_role['records']), stable_source_lock['frozen_domains']['one_pass_order'])
    need(exact_old == tuple(int(not x) for x in assigned), 'frozen E209 original publisher IDs did not replay exact stored balance')
    del native_role
    assignment = {'e209_exact_balance': exact_old, 'e248_opaque_hash': raw_opaque}
    np = stage_api.np
    previous_bootstrap = e255_lock['paired_bootstrap']
    boot = np.random.default_rng(previous_bootstrap['seed']).integers(len(truth), size=(previous_bootstrap['draws'], len(truth)))
    margin = Fraction(lock['primary_margin_numerator'], lock['primary_margin_denominator'])
    output, modes = {}, ('corrected', 'raw')
    grouped = {mode: [] for mode in modes}
    for tag in roster:
        recomputed = stage_api.effects(policy[tag], truth, boot, e255_lock)
        need(recomputed == predecessor['by_checkpoint'][tag], 'exact E255 own conditional bootstrap or outputs changed')
        z = margins[tag]
        by = {}
        for mode in modes:
            offset = offsets[tag] if mode == 'corrected' else 0.
            f = truth * (z[:, 0] - offset)
            m = -truth * (z[:, 1] - offset)
            g = truth * policy[tag]['mirrored_pool']
            pots = tuple(tuple(int(s) for s in values > 0) for values in (f, m, g))
            grouped[mode].append(pots)
            item = assess(*pots, assignment, lock['exactly_balanced_mirror_rows'], margin)
            e209_events = original['checkpoint_summary'][tag]['events']
            old_count = e209_events[('corrected' if mode == 'corrected' else 'raw') + '_assigned_one_pass']['count']
            hash_key = 'hashed_one_view_corrected' if mode == 'corrected' else 'hashed_one_view_raw_as_timed'
            new_count = recomputed[hash_key]['one_view_correct']
            need(old_count == item['assignments']['e209_exact_balance']['correct'] and
                 new_count == item['assignments']['e248_opaque_hash']['correct'] and
                 e209_events['raw_pooled']['count'] == recomputed[hash_key]['mirror_correct'] == item['pooled_correct'],
                 'per-potential outcomes do not close to both exact frozen assignments and pooled count')
            item['ties'] = {'forward': int((f == 0).sum()), 'mirror': int((m == 0).sum()),
                            'both_one_view_tied': int(((f == 0) & (m == 0)).sum()), 'pooled': int((g == 0).sum())}
            by[mode] = item
        output[tag] = by
    return {'status': 'complete-aggregate-only', 'study': lock['study'], 'analysis_lock_sha256': LOCK_SHA,
            'e209_exact_original_aggregate_replayed': True, 'e248_hashed_policy_and_timing_fidelity_replayed': True,
            'e255_original_checkpoint_bootstrap_and_grade_replayed': True, 'checkpoint_order': list(roster),
            'primary_mode': 'corrected', 'raw_mode_descriptive': True, 'held_rows': lock['held_rows'],
            'fixed_held_outcomes_conditional_randomization': True, 'no_salt_search_or_inference': True,
            'no_per_case_or_source_outputs_written': True,
            'mirrors_by_frozen_assignment': {k: sum(v) for k, v in assignment.items()},
            'by_checkpoint': output, 'equal_fixed_three_arm_shared_orientation': {
                mode: shared_moments(cells, assignment, lock['exactly_balanced_mirror_rows']) for mode, cells in grouped.items()}}


def main():
    p = ArgumentParser(description=__doc__)
    for field in ('e255-stage','e255-aggregate','e248-aggregate','output'):
        p.add_argument('--' + field, required=True, type=Path)
    p.add_argument('--terminal', required=True, type=Path, action='append')
    p.add_argument('--calibration-run', type=Path)
    args = p.parse_args()
    lock = json.loads(checked_blob(HERE / 'SOURCE_LOCK_E260.json', LOCK_SHA))
    need(os.getenv('SLURM_JOB_ID') and args.output.is_absolute() and args.output.is_relative_to('/blue/uf-dsi') and
         args.output.parent.stat().st_mode & 0o077 == 0 and not args.output.exists() and
         (args.calibration_run is None or args.calibration_run.is_relative_to(lock['hpg_e209_custody'])),
         'registered HPG owner-only custody and exact output required')
    os.umask(0o077)
    with TemporaryDirectory(prefix='.e260-verify-', dir=args.output.parent) as temp:
        summary = audited_calculations(args, lock, Path(temp))
    save(args.output, summary)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps({'study': 'E260', 'status': 'custody-or-math-stop', 'exception_class': type(error).__name__}), flush=True)
        raise SystemExit(2) from None
