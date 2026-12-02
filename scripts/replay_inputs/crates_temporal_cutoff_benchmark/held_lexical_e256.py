"""Authorize local held aggregate only, with no source transfer or per-case output."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import importlib
import json
from pathlib import Path, PurePosixPath
import sys


HERE = Path(__file__).resolve().parent
LOCK_PIN = 'e7dcebaf3c72e2176b02c93594f444ffc5ad800be3cbd2fb909822ee6a1e68fd'


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def bound_file(path, digest, cap=2 << 20):
    size = path.stat().st_size
    need(0 < size <= cap, 'bounded input size failed')
    data = path.read_bytes()
    need(len(data) == size and sha256(data).hexdigest() == digest, 'input digest or size mismatch')
    return data


def authorize(path, digest, held_lock):
    attestation = json.loads(bound_file(path, digest, 4096))
    exact = {'status': 'authorized-reviewed-held-lexical-only', 'study': held_lock['study'],
             'held_protocol_sha256': held_lock['protocol_sha256'],
             'source_public_stage_manifest_sha256': held_lock['source_public_stage_manifest_sha256'],
             'local_cpu_custody_no_case_export': True}
    need(attestation == exact, 'held custody scope not authorized')


def quantile(sorted_values, numerator, denominator):
    quotient, rem = divmod((len(sorted_values) - 1) * numerator, denominator)
    next_value = sorted_values[min(quotient + 1, len(sorted_values) - 1)]
    return sorted_values[quotient] + (next_value - sorted_values[quotient]) * (rem / denominator)


def bootstrap(dyad_bins, lock):
    values = [dyad_bins[key] for key in sorted(dyad_bins)]
    n = len(values)
    need(n == lock['dyads'] and n and (n & (n - 1)) == 0 and all(a >= 1 and abs(b) <= a for a, b in values),
         'donor dyad summary changed')
    denom = sum(a for a, _ in values)
    numer = sum(b for _, b in values)
    need(denom == lock['cases'], 'paired source denominator changed')
    prefix = lock['bootstrap_domain'].encode() + b'\0'
    outcomes = []
    for replicate in range(lock['draws']):
        true_cases = paired = 0
        for draw in range(n):
            key = prefix + replicate.to_bytes(8, 'big') + draw.to_bytes(8, 'big')
            i = int.from_bytes(sha256(key).digest(), 'big') % n
            a, b = values[i]
            true_cases += a
            paired += b
        outcomes.append(paired / true_cases)
    outcomes.sort()
    lo = quantile(outcomes, 1, 40)
    hi = quantile(outcomes, 39, 40)
    loo = [(numer - b) / (denom - a) for a, b in values]
    effect = numer / denom
    return {'gain_fraction': effect, 'net_additional_correct_pairs': numer, 'paired_dyad_bootstrap_95_interval':[lo,hi],
            'leave_one_dyad_gain_range':[min(loo),max(loo)], 'bootstrap_draws': lock['draws'],
            'dyad_count': n, 'case_count': denom, 'pass_gain_gate': effect >= lock['minimum_gain'] and lo > 0}


def check_package(source, held_lock):
    raw = bound_file(source / 'E256_PUBLIC_STAGE.sha256', held_lock['source_public_stage_manifest_sha256'])
    for line in raw.decode().splitlines():
        digest, leaf = line.split('  ', 1)
        need(len(PurePosixPath(leaf).parts) == 1 and not leaf.startswith(('.', '/')), 'untrusted source protocol path')
        bound_file(source / leaf, digest)
    committed_receipt = source / 'native-source-and-calibration-aggregates.json'
    bound_file(committed_receipt, held_lock['source_locked_aggregate_sha256'])
    sys.path.insert(0, str(source.resolve()))
    module = importlib.import_module('e256_benchmark')
    need(Path(module.__file__).resolve().parent == source.resolve(), 'source replay module mismatch')
    sl = json.loads(bound_file(source / 'SOURCE_LOCK_E256.json', module.LOCK_SHA))
    need(sl['bm25']['top_rows'] == [held_lock['k_low'], held_lock['k_high']], 'original BM25 retrieval budgets changed')
    return module, sl


def query_for(module, target, cutoff):
    return f'latest plain stable publication {target} at or before {module.render_time(cutoff)}'


def eval_held(cases, source_api, source_lock, held_lock):
    need(len(cases) == held_lock['cases'] and dict(Counter(c['label'] for c in cases)) == held_lock['case_types'],
         'native held fixed roster count changed')
    knobs = source_lock['bm25']
    budgets = held_lock['k_low'], held_lock['k_high']
    pair_counts = {k: 0 for k in budgets}
    paired = defaultdict(lambda: [0,0])
    both = Counter()
    semver_disagreement = 0
    withheld_endpoints = withheld_intervals = 0
    for case in cases:
        target, gold, table = case['target'], case['gold'], case['table']
        cuts = (case['left'], case['right'])
        semver = tuple(source_api.exact_reader(table, target, t, 'semver_order') for t in cuts)
        semver_disagreement += int(semver != gold)
        deleted = tuple(row for row in table if source_api.lex_key(row.crate) != source_api.lex_key(target))
        need(0 < len(deleted) < len(table), 'withholding did not preserve an authentic donor history')
        for order in (table, table[::-1]):
            typed = tuple(source_api.exact_reader(order, target, time) for time in cuts)
            need(typed == gold and source_api.interval_reader(order, target, *cuts, complete=True) is (not case['absence']),
                 'full evidence semantic control failed')
        for order in (deleted, deleted[::-1]):
            flags = [source_api.exact_reader(order, target, t) is None for t in cuts]
            interval_none = source_api.interval_reader(order, target, *cuts, complete=False) is None
            need(all(flags) and interval_none, 'causal withholding incorrectly asserted cutoff or absence')
            withheld_endpoints += sum(flags)
            withheld_intervals += int(interval_none)
        by_orientation = [source_api.BM25(order, knobs['k1'], knobs['b']) for order in (table, table[::-1])]
        per_budget = {}
        for k in budgets:
            success = all(tuple(source_api.exact_reader(bm.retrieve(query_for(source_api, target, t), k), target, t)
                                for t in cuts) == gold for bm in by_orientation)
            per_budget[k] = int(success)
            pair_counts[k] += int(success)
            for tag in ('all', case['label'], f"bin_{case['bin']}"):
                both[(k, tag, 'correct')] += int(success)
                both[(k, tag, 'total')] += 1
        pair = paired[case['dyad']]
        pair[0] += 1
        pair[1] += per_budget[budgets[1]] - per_budget[budgets[0]]
    text_metrics = source_api.calibrate(cases, source_lock)
    for orientation in ('hash_order', 'mirror'):
        need(text_metrics[orientation]['latest_cutoff_blind']['changed']['pair_correct'] == 0,
             'cutoff-blind control cannot satisfy a changing paired gold')
    scoped = {}
    for (budget, role, metric), count in both.items():
        scoped.setdefault(str(budget), {}).setdefault(role,{})[metric] = count
    return {'primary': bootstrap(paired, held_lock), 'strict_both_cutoffs_both_orders_by_k': scoped,
            'lexical_and_typed_baselines_by_order': text_metrics,
            'semver_vs_publication_order_disagreement_pairs': semver_disagreement,
            'withhold_all_target_rows_keeps_donor_controls':{'endpoints_abstained': withheld_endpoints, 'intervals_insufficient': withheld_intervals},
            'raw_case_or_owner_outputs_exported': False}


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ('source-package','publisher-stage','capture','roster','authorization','output'):
        parser.add_argument('--' + field, required=True, type=Path)
    parser.add_argument('--authorization-sha256', required=True)
    args = parser.parse_args()
    held = json.loads(bound_file(HERE / 'HELD_LOCK_E256.json', LOCK_PIN, 1 << 20))
    bound_file(HERE / 'HELD_LEXICAL_PROTOCOL_E256.md', held['protocol_sha256'], 1 << 20)
    authorize(args.authorization, args.authorization_sha256, held)
    need(args.output.parent.exists() and args.output.parent.stat().st_mode & 0o077 == 0 and not args.output.exists(),
         'fresh owner-only local output required')
    baseline, lock = check_package(args.source_package, held)
    panels, cuts, source_reach = baseline.load_source(args.publisher_stage, args.capture, args.roster, lock)
    cases = list(baseline.cases_for(panels['held'], cuts, source_reach, lock))
    data = eval_held(cases, baseline, lock, held)
    result = {'study':held['study'],'status':'held-lexical-aggregate-only','held_lock_sha256':LOCK_PIN,
              'authorization_sha256':args.authorization_sha256,'native_source_and_calibration_sha256':held['source_locked_aggregate_sha256'],
              'source_requests_or_model_calls':0,**data}
    with args.output.open('xb') as output:
        output.write(baseline.ordered_json(result))
    args.output.chmod(0o600)
    print(baseline.ordered_json({'status':result['status'],'aggregate_sha256':sha256(args.output.read_bytes()).hexdigest()}).decode(),end='')


if __name__ == '__main__':
    try:
        main()
    except (TypeError, KeyError, OSError, ValueError):
        raise SystemExit('E256 held custody or scoring gate stopped. No private row printed.') from None
