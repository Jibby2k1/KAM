"""Find the sorting crossover without changing the stable rank contract."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy
from statistics import geometric_mean, median
from time import perf_counter_ns

import numpy as np

WIDTHS = (127, 256, 512, 1024, 4096, 37375)
ALL_DISTRIBUTIONS = ('fine', 'quantized', 'all_equal')
MIN_COUNTS = (128, 256, 512, 1024, 2048, 4096)
MAX_FRACTIONS = (.125, .25, .5, .75, 1.)
SEED = {'fit': 204569831, 'test': 204569849}


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def write(path, output):
    with path.open('x', encoding='utf-8') as f:
        json.dump(output, f, sort_keys=True, indent=2)
        f.write('\n')


def timing(methods, rng):
    out = {name: [] for name in methods}
    for method in methods.values():
        method()
    for _ in range(9):
        for name in rng.permutation(tuple(methods)):
            started = perf_counter_ns()
            methods[name]()
            out[name].append((perf_counter_ns() - started)/1000)
    return {name: median(samples) for name, samples in out.items()}


def screen(source, rng, policy):
    for width, dist in product(WIDTHS, ALL_DISTRIBUTIONS):
        n_rows = 24 if width < 4096 else 10
        raw = rng.normal(size=(n_rows,width)).astype(np.float32)
        if dist == 'quantized':
            raw.round(decimals=1, out=raw)
        if dist == 'all_equal':
            raw[:] = raw[:, :1]
        for depth in sorted({1,4,16,64,min(128,width),max(1,width//2),width}):
            target = [source['reference'](row, depth) for row in raw]
            candidate = [source['partial_stable_descending'](row, depth) for row in raw]
            assert all(np.array_equal(a,b) for a,b in zip(target, candidate, strict=True))
            methods = {'full': lambda: [source['reference'](row, depth) for row in raw],
                       'partial': lambda: [source['partial_stable_descending'](row, depth) for row in raw]}
            chose = False
            if policy:
                def dispatch():
                    use_partial = width >= policy['min_count'] and depth / width <= policy['max_selected_fraction']
                    key = 'partial' if use_partial else 'full'
                    return methods[key]()
                assert all(np.array_equal(a,b) for a,b in zip(target, dispatch(), strict=True))
                methods['dispatch'] = dispatch
                chose = width >= policy['min_count'] and depth / width <= policy['max_selected_fraction']
            result = timing(methods, rng)
            yield {'width':width, 'depth':depth, 'distribution':dist, 'checked':n_rows,
                   'median_time_us':result, 'partial_over_full':result['partial']/result['full'],
                   'dispatch_chose_partial':chose,
                   'dispatch_over_full':result['dispatch']/result['full'] if 'dispatch' in result else None}


def policy_savings(rows):
    accepted = [r for r in rows if r['distribution'] != 'all_equal']
    options = []
    for min_count, max_selected in product(MIN_COUNTS, MAX_FRACTIONS):
        speeds = [r['partial_over_full'] if r['width'] >= min_count and r['depth']/r['width'] <= max_selected else 1
                  for r in accepted]
        options.append((geometric_mean(speeds), min_count, max_selected))
    time_ratio, min_count, max_selected = min(options)
    return {'min_count':min_count,'max_selected_fraction':max_selected,'prediction_calibration_geo_ratio':time_ratio}


def main(phase, module, output, selection):
    root = Path(__file__).resolve().parent
    lock_path = root / 'lock.json'
    lock = json.loads(lock_path.read_text())
    assert digest(Path(__file__)) == lock['runner_sha256']
    assert digest(root / 'protocol.json') == lock['protocol_sha256']
    assert digest(module) == lock['module_sha256']
    src = runpy.run_path(str(module))
    policy = None
    if phase == 'test':
        calibrated = json.loads(selection.read_bytes())
        assert calibrated['phase'] == 'fit' and calibrated['input_lock_sha256'] == digest(lock_path)
        policy = calibrated['selected_policy']
    rows = list(screen(src, np.random.default_rng(SEED[phase]), policy))
    result = {'phase':phase,'input_lock_sha256':digest(lock_path),'rows':rows,
              'fit_selection_sha256':digest(selection) if selection else None, 'no_model_or_source_data':True}
    if phase == 'fit':
        result['selected_policy'] = policy_savings(rows)
    else:
        main_rows = [r for r in rows if r['distribution'] != 'all_equal']
        stress = [r for r in rows if r['distribution'] == 'all_equal']
        geo = geometric_mean(r['dispatch_over_full'] for r in main_rows)
        worst_small = max(r['dispatch_over_full'] for r in main_rows if r['width']==127)
        result['heldout'] = {'matched_scores':sum(r['checked'] for r in rows),
                             'geo_dispatch_vs_full':geo,'worst_small_dispatch_vs_full':worst_small,
                             'worst_stress_dispatch_vs_full':max(r['dispatch_over_full'] for r in stress),
                             'acceptance':geo <= .9 and worst_small <= 1.1, 'selected_policy':policy}
    write(output, result)
    print(json.dumps(result.get('heldout', result.get('selected_policy'))))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['fit','test'])
    parser.add_argument('module', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--selection', type=Path)
    args = parser.parse_args()
    main(args.phase,args.module,args.output,args.selection)
