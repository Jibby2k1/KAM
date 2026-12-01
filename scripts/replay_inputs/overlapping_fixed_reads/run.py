"""Compare exact protecting directions for overlapping fixed expert reads."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

SIZE, TOP, STEPS, SCALED_STEP = 32, 8, 128, .8
SEEDS = (96213, 96229, 96233, 96259, 96263, 96269)


def routes(seed, overlap, signed):
    order = np.random.default_rng(seed).permutation(SIZE)
    support_a = order[:TOP]
    support_b = np.concatenate((order[:overlap], order[TOP:2*TOP-overlap]))
    a, b = np.zeros(SIZE), np.zeros(SIZE)
    a[support_a] = 1 / TOP
    b[support_b] = 1 / TOP
    if signed:
        b[support_b[:overlap//2]] *= -1
    return a, b


def direction_vectors(a,b):
    aa, bb = a@a, b@b
    masked = b * (a==0)
    protected = b - (a@b)/aa*a
    pnorm = np.linalg.norm(protected)
    change = b@protected
    matched = (math.sqrt(bb)/pnorm)*protected if pnorm else protected.copy()
    rate = (bb/change)*protected if change else protected.copy()
    return {'native':b, 'frozen_rows':masked, 'read_projection':protected,
            'projection_equal_gradient_norm':matched, 'projection_equal_residual_rate':rate}


def trajectory(a,b,u,method):
    aa, bb = a@a, b@b
    eta = SCALED_STEP/bb
    initial = a/aa
    r0 = b@initial + 1
    assert a@initial==1 and r0>=1
    influence = b@u
    q = 1-eta*influence
    current = initial.copy()
    crossings = None
    max_error = 0.
    max_old_error = 0.
    total_motion = 0.
    for t in range(STEPS+1):
        observed = b@current+1
        target = r0*(q**t)
        expected = initial + (target-r0)/influence*u if influence else initial
        error = max(abs(observed-target),np.max(np.abs(expected-current)))
        max_error = max(max_error,error)
        max_old_error = max(max_old_error,abs(a@current-1))
        if crossings is None and abs(observed/r0)<=.01:
            crossings=t
        if t<STEPS:
            delta = -(eta*observed)*u
            total_motion += np.linalg.norm(delta)
            current += delta
    assert max_error<2e-12
    if method!='native':
        assert max_old_error<2e-12
    return {'q':float(q),'largest_observed_old_read_delta':float(max_old_error),
            'final_old_read':float(a@current),'final_new_read':float(b@current),'updates_to_one_percent':crossings,
            'theoretical_displacement_norm_to_new_solution':float(abs(r0)*np.linalg.norm(u)/influence) if influence else None,
            'realized_path_length':float(total_motion),'norm_change_inside_old_addresses':float(np.linalg.norm((current-initial)[a!=0])),
            'worst_absolute_analytic_check':float(max_error)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(output):
    work = Path(__file__).resolve().parent
    lock=json.loads((work/'lock.json').read_bytes())
    assert lock['protocol_sha256'] == digest(work/'protocol.json') and lock['runner_sha256']==digest(Path(__file__))
    rows=[]
    for seed in SEEDS:
        for signed, overlaps in ((False,range(9)),(True,(2,4,6,8))):
            for m in overlaps:
                a,b=routes(seed,m,signed)
                assert int(np.count_nonzero((a!=0)&(b!=0)))==m
                assert a@a==b@b==1/TOP
                if signed:
                    assert a@b==0
                else:
                    assert a.sum()==b.sum()==1 and a@b==m/(TOP*TOP)
                directions=direction_vectors(a,b)
                rows.append({'seed':seed,'overlap':m,'signed_control':signed,'inner_product':float(a@b),
                             'methods':{name:trajectory(a,b,u,name) for name,u in directions.items()}})
    ordinary=[r for r in rows if not r['signed_control']]
    cap=[r for r in ordinary if r['overlap']==8]
    assert all(row['methods']['read_projection']['updates_to_one_percent'] is None for row in cap)
    summary={}
    for m in range(9):
        matches=[row for row in ordinary if row['overlap']==m]
        summary[m]={}
        for method in matches[0]['methods']:
            times=[row['methods'][method]['updates_to_one_percent'] for row in matches]
            assert len(set(times))==1
            summary[m][method]={'agreed_updates_to_one_percent':times[0],
                               'max_old_read_abs_delta':max(row['methods'][method]['largest_observed_old_read_delta'] for row in matches),
                               'max_old_slots_change_norm':max(row['methods'][method]['norm_change_inside_old_addresses'] for row in matches)}
    result={'protocol':lock['protocol'],'lock_sha256':digest(work/'lock.json'),'generated_only':True,
            'values_budget':SIZE,'top_k_each':TOP,'rows':rows,'summary':summary,
            'max_trajectory_difference':max(cell['worst_absolute_analytic_check'] for row in rows for cell in row['methods'].values())}
    with output.open('x') as out:
        json.dump(result,out,indent=2,sort_keys=True)
        out.write('\n')
    print(json.dumps({'max_error':result['max_trajectory_difference'],'seven_overlapping':summary[7],
                      'all_overlap':summary[8]},sort_keys=True))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
