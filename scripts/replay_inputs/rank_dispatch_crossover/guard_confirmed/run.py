"""Check exact all-equal rank short circuit under the frozen crossover policy."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy
from statistics import geometric_mean, median
from time import perf_counter_ns

import numpy as np


def guarded(scores, count, partial, full):
    n = len(scores)
    if not 0 <= count <= n:
        raise ValueError('count must be within the score vector')
    if count == 0 or n < 512 or count * 2 > n:
        return full(scores, count)
    first = scores[0]
    if first == scores[n // 2] == scores[-1] and np.count_nonzero(scores != first) == 0:
        return np.arange(count, dtype=np.intp)
    return partial(scores, count)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def measure(functions, rng):
    traces = {name: [] for name in functions}
    for method in functions.values():
        method()
    for _ in range(13):
        for name in rng.permutation(tuple(functions)):
            start = perf_counter_ns()
            functions[name]()
            traces[name].append((perf_counter_ns() - start)/1000)
    return {method:median(values) for method, values in traces.items()}


def main(module, output):
    root = Path(__file__).resolve().parent
    lock = json.loads((root/'lock.json').read_text())
    assert digest(root/'protocol.json') == lock['protocol_sha256']
    assert digest(Path(__file__)) == lock['runner_sha256'] and digest(module) == lock['helper_sha256']
    variants = runpy.run_path(str(module))
    full, partial = variants['reference'], variants['partial_stable_descending']
    guard = lambda s,k: guarded(s,k,partial,full)
    rng = np.random.default_rng(624830911)
    assert guard(np.empty(0),0).size == 0
    signed_zero = np.zeros(512)
    signed_zero[::2] = -0.
    assert np.array_equal(guard(signed_zero,128), np.arange(128))
    observations = []
    for n, distribution in product((512,1024,4096,37375),('fine','discrete','equal','probe_collision')):
        raw = rng.normal(size=(16,n)).astype(np.float32)
        if distribution == 'equal':
            raw[:]=raw[:,:1]
        if distribution == 'discrete':
            raw.round(decimals=1, out=raw)
        if distribution == 'probe_collision':
            raw[:,n//2] = raw[:,0]
            raw[:,-1] = raw[:,0]
            assert not any(np.all(row == row[0]) for row in raw)
        for k in (1,4,128,n//2):
            ref = [full(row,k) for row in raw]
            assert all(np.array_equal(a,guard(b,k)) for a,b in zip(ref,raw,strict=True))
            metrics = measure({'full':lambda:[full(row,k) for row in raw],
                               'partial':lambda:[partial(row,k) for row in raw],
                               'guarded':lambda:[guard(row,k) for row in raw]},rng)
            observations.append({'size':n,'depth':k,'distribution':distribution,'rows':len(raw),'median_batch_us':metrics})
    stress = [r['median_batch_us'] for r in observations if r['distribution']=='equal']
    typical = [r['median_batch_us'] for r in observations if r['distribution'] in ('fine','discrete')]
    old_ratios = [row['partial']/row['full'] for row in stress]
    new_ratios = [row['guarded']/row['full'] for row in stress]
    overhead = geometric_mean(row['guarded']/row['partial'] for row in typical)
    result = {'protocol':lock['protocol'],'lock_sha256':digest(root/'lock.json'),
              'scope_generated_only':True,'exact_rank_checks':sum(row['rows'] for row in observations) + 2,
              'old_equal_geomean_vs_full':geometric_mean(old_ratios),'old_equal_worst_vs_full':max(old_ratios),
              'new_equal_geomean_vs_full':geometric_mean(new_ratios),'new_equal_worst_vs_full':max(new_ratios),
              'typical_guarded_vs_previous_partial':overhead,'observations':observations,
              'passes':geometric_mean(new_ratios)<=1 and max(new_ratios)<=1.1 and overhead<=1.05}
    with output.open('x', encoding='utf-8') as file:
        json.dump(result,file,indent=2,sort_keys=True)
        file.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='observations'}))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('module','output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.module,args.output)
