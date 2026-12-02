"""Verify public E256 totals, controlled contrasts and archived decision arithmetic."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
HELD_SHA = 'd3db242048757b902a3359508ad4bb4f68d679d4471898d63c27ebc024befcdf'
CALIBRATION_SHA = 'abc938f592eb9cde58687fa3c6acd6a773cc35aa1c8194d0b9d35db8153596ac'
LOCK_SHA = 'e7dcebaf3c72e2176b02c93594f444ffc5ad800be3cbd2fb909822ee6a1e68fd'
DENOM = {'all': 45, 'changed': 18, 'stable': 27, 'bin_0': 16, 'bin_1': 15, 'bin_2': 14}
ORIENTATIONS = ('hash_order', 'mirror')
METHODS = ('bm25_top_16','bm25_top_64','latest_cutoff_blind','semver_max_at_cutoff','typed_exact')


def need(test, detail):
    if not test:
        raise ValueError(detail)


def close(left, right):
    return isclose(left, right, rel_tol=1e-13, abs_tol=1e-13)


def read(name, expected):
    raw = (HERE / name).read_bytes()
    need(sha256(raw).hexdigest() == expected, 'sealed safe aggregate or config digest changed')
    return json.loads(raw)


def sum_slices(data, field):
    return (sum(data[k][field] for k in ('changed', 'stable')),
            sum(data[k][field] for k in ('bin_0','bin_1','bin_2')))


def check_totals(data):
    need(set(data) == set(DENOM), 'missing held class or time-bin slice')
    for label, row in data.items():
        n = DENOM[label]
        need(row['cases'] == n and 0 <= row['pair_correct'] <= n and
             2 * row['pair_correct'] <= row['endpoint_correct'] <= n + row['pair_correct'] and
             0 <= row['endpoint_correct'] <= row['gold_rows_present'] <= 2*n and
             0 <= row['endpoint_abstentions'] <= 2*n - row['endpoint_correct'] and
             0 <= row['interval_known_correct'] + row['interval_unresolved'] <= n,
             'orientation/slice arithmetic does not close')
    all_summary = data['all']
    for field, total in all_summary.items():
        need(sum_slices(data,field) == (total,total), 'denominators or sliced controls do not recombine')


def main():
    x = read('held-aggregate.safe.json', HELD_SHA)
    c = read('native-source-and-calibration-aggregates.json', CALIBRATION_SHA)
    lock = read('HELD_LOCK_E256.json', LOCK_SHA)
    need(x['status'] == 'held-lexical-aggregate-only' and x['held_lock_sha256'] == LOCK_SHA and
         x['native_source_and_calibration_sha256'] == CALIBRATION_SHA and x['raw_case_or_owner_outputs_exported'] is False and
         x['source_requests_or_model_calls'] == 0 and
         c['held_model_or_lexical_baseline_predictions_run'] == 0, 'scope or authorization chain differs')
    source = c['role_source_census']['held']
    need(source['independent_donor_dyads'] == lock['dyads'] == 8 and source['cases'] == lock['cases'] == 45 and
         source['classes'] == lock['case_types'] == {'changed':18,'stable':27}, 'native held evidence census changed')
    metrics = x['lexical_and_typed_baselines_by_order']
    need(set(metrics) == set(ORIENTATIONS), 'missing order mirror')
    for order in ORIENTATIONS:
        summary = metrics[order]
        need(set(summary) == set(METHODS), 'wrong policy roster')
        for value in summary.values():
            check_totals(value)
        need(summary['typed_exact']['all']['pair_correct'] == 45 and
             summary['typed_exact']['all']['endpoint_correct'] == 90 and
             summary['latest_cutoff_blind']['changed']['pair_correct'] == 0 and
             summary['latest_cutoff_blind']['all']['pair_correct'] == 14 and
             summary['semver_max_at_cutoff']['all']['pair_correct'] == 42 and
             45 - summary['semver_max_at_cutoff']['all']['pair_correct'] == x['semver_vs_publication_order_disagreement_pairs'],
             'a semantic control did not reproduce')
        for k in ('16','64'):
            m = summary[f'bm25_top_{k}']['all']
            need(m['gold_rows_present'] == m['endpoint_correct'], 'retrieval coverage no longer explains all cutoff error')
    both = x['strict_both_cutoffs_both_orders_by_k']
    for k, counts in both.items():
        need(set(counts) == set(DENOM), 'joint-order roster changed')
        for label, row in counts.items():
            n = DENOM[label]
            matches = [metrics[orientation][f'bm25_top_{k}'][label]['pair_correct'] for orientation in ORIENTATIONS]
            need(row['total'] == n and max(0,sum(matches)-n) <= row['correct'] <= min(matches), 'invalid intersection across orders')
        need(sum_slices(counts,'correct') == (counts['all']['correct'],)*2, 'joint-order subgroup results do not recombine')
    low, high = str(lock['k_low']), str(lock['k_high'])
    n = lock['cases']
    net = both[high]['all']['correct'] - both[low]['all']['correct']
    primary = x['primary']
    lo, hi = primary['paired_dyad_bootstrap_95_interval']
    need(net == 17 and primary['net_additional_correct_pairs'] == net and close(primary['gain_fraction'], net/n) and
         primary['case_count'] == n and primary['bootstrap_draws'] == lock['draws'] == 8192 and primary['dyad_count'] == lock['dyads'] and
         lo <= net/n <= hi and primary['pass_gain_gate'] is (net/n >= lock['minimum_gain'] and lo > 0),
         'prespecified held primary does not recompute from archived aggregate')
    need(x['withhold_all_target_rows_keeps_donor_controls'] == {'endpoints_abstained': 180,'intervals_insufficient': 90},
         'typed withholding control changed')
    out = {'status':'verified_aggregate_only','held_sha256':HELD_SHA,'original_calibration_sha256':CALIBRATION_SHA,
           'complete_held_pairs':n,'donor_dyads':lock['dyads'],'verified_primary':primary,
           'conditional_interval_taken_from_sealed_outcome': True,'raw_cases_used':0}
    print(json.dumps(out, sort_keys=True, separators=(',',':')))


if __name__ == '__main__':
    main()
