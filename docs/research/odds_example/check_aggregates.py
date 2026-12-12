"""Check arithmetic and decision gates on aggregate tables, without raw examples."""
from math import exp
from statistics import mean

from products import DIRECT, INCREMENT, SEEDS
from membership import CONTROL


def close(a, b):
    assert abs(a - b) < 1e-9, (a, b)


def audit(membership, credit):
    assert membership['seeds'] == credit['seeds'] == list(SEEDS)
    assert membership['parent'] == credit['parent']
    assert membership['controls'] == list(CONTROL)
    assert credit['direct'] == list(DIRECT) and credit['increment'] == list(INCREMENT)
    evidence = {'geometry': [], 'product': [], 'both': []}
    summary = {}
    for key, n, groups in [('diagnostic', 53999, 64), ('apnic', 68510, 44), ('datacite', 36896, 31)]:
        a, b = [t['scores'][key] for t in (membership, credit)]
        assert a['targets'] == b['targets'] == n
        assert a['hits'] == b['hits'] and a['groups'] == b['groups'] == groups
        assert b['max_refit'] < 1e-8
        for block in (a, b):
            assert block['max_identity'] < 1e-10 and block['max_normalization'] < 1e-10
            baseline = block['levels']['combined']
            for row in block['levels'].values():
                close(exp(row['token']), row['ppl'])
                close(row['hit'] + row['miss'], row['token'])
                close(row['token'] - baseline['token'], row['event'] - baseline['event'])
                bins = row['pooled_deciles']
                assert len(bins) == 10
                assert sum(v[0] for v in bins) == n * len(SEEDS)
                assert sum(v[2] for v in bins) == block['hits'] * len(SEEDS)
                close(sum(abs(p-y) for _, p, y in bins)/(n*len(SEEDS)), row['ece10'])
        # Match the earlier clipped fits before interpreting the unclipped comparison.
        for old, new in [('geometry', 'additive_clip'), ('spline14', 'spline14_clip'),
                         ('combined', 'combined')]:
            for metric in ('token', 'event', 'brier', 'hit', 'miss'):
                close(a['levels'][old][metric], b['levels'][new][metric])
        for candidate, refs, block in [('geometry', CONTROL, a), ('product', DIRECT, b),
                                       ('both', INCREMENT, b)]:
            for ref in refs:
                gain = block[candidate+'_over'][ref]
                close(gain['mean'], gain['event'])
                close(gain['mean'], gain['hit'] + gain['miss'])
                close(gain['mean'], block['levels'][ref]['token']-block['levels'][candidate]['token'])
                assert set(gain['by_seed']) == {str(s) for s in SEEDS}
                close(gain['mean'], mean(gain['by_seed'].values()))
                if key != 'diagnostic':
                    margin = .005 if ref == 'combined' else .001
                    valid = min(gain['by_seed'].values()) >= margin and gain['interval'][0] > 0
                    assert valid == gain['passes'] and gain['margin'] == margin
                    evidence[candidate].append(valid)
        summary[key] = {'targets': n, 'groups': groups,
            'geometry_vs_combined': a['geometry_over']['combined']['mean'],
            'product_vs_additive': b['product_over']['additive']['mean'],
            'both_vs_additive': b['both_over']['additive']['mean']}
    advances = {k: all(v) for k, v in evidence.items()}
    assert advances['geometry'] == membership['advances']
    assert all(advances[k] == credit['advances'][k] for k in ('product', 'both'))
    print('Rechecked decisions on the opened-panel aggregates', advances)
    return {'scores': summary, 'advances': advances}
