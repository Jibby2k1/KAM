"""Replay old-output projection and measure preservation for unseen fixed reads."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

COUNT = 64
OLD_WIDTH = 32
TOP = 8
OBSERVED = (4,8,16,24,32,48)
SEEDS = (702013,702019,702037,702041,702053,702061)


def fixture(seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(COUNT)
    old = order[:OLD_WIDTH]
    a = np.zeros((48,COUNT))
    for i in range(4):
        a[i,old[i*TOP:(i+1)*TOP]] = 1/TOP
    for row in a[4:]:
        row[rng.choice(old,TOP,replace=False)] = 1/TOP
    b = np.zeros(COUNT)
    b[np.concatenate((rng.choice(old,TOP-1,replace=False),order[OLD_WIDTH:OLD_WIDTH+1]))] = 1/TOP
    unseen = np.zeros((256,COUNT))
    for row in unseen:
        row[rng.choice(old,TOP,replace=False)] = 1/TOP
    assert np.all(a.sum(1)==1) and b.sum()==1 and np.all(unseen.sum(1)==1)
    return a,b,unseen,rng.normal(size=COUNT)


def audit(a,b,unseen,start,seed,n):
    mix = np.random.default_rng(seed + n*65).dirichlet(np.ones(n),size=256)
    in_span=mix@a
    a_union=(a!=0).any(0)
    assert a_union.sum()==OLD_WIDTH
    assert np.count_nonzero(b[a_union])==7
    _,singular,vectors=np.linalg.svd(a,full_matrices=False)
    rank=np.count_nonzero(singular>singular[0]*1e-10)
    q_basis=vectors[:rank].T
    p=b-q_basis@(q_basis.T@b)
    old_null=unseen-(unseen@q_basis)@q_basis.T
    tolerance=2e-12
    assert np.max(np.abs(a@p)) < tolerance
    directions={'native':b,'frozen_rows':b*(~a_union),'projected_old_outputs':p}
    eta=.8/(b@b)
    output={}
    target=b@start+1
    for name, direction in directions.items():
        influence=b@direction
        decay=1-eta*influence
        w=start.copy()
        first=None
        worst=0.
        for age in range(129):
            residual=float(b@w-target)
            expected=-(decay**age)
            worst=max(worst,abs(residual-expected))
            if first is None and abs(residual)<=.01:
                first=age
            if age<128:
                w-=eta*residual*direction
        assert worst<tolerance
        diff=w-start
        measured={'rank':int(rank),'decay':float(decay),'updates_to_new_one_percent':first,
                  'old_observed_max_abs_delta':float(np.max(np.abs(a@diff))),
                  'old_span_mixtures_max_abs_delta':float(np.max(np.abs(in_span@diff))),
                  'fresh_old_same_union_rms_delta':float(np.sqrt(np.mean((unseen@diff)**2))),
                  'fresh_old_same_union_p95_abs_delta':float(np.quantile(np.abs(unseen@diff),.95)),
                  'new_scalar_predicted_path_error':worst}
        if name!='native':
            assert measured['old_observed_max_abs_delta']<tolerance
            assert measured['old_span_mixtures_max_abs_delta']<tolerance
        if name=='projected_old_outputs':
            assert np.max(np.abs(old_null@diff-unseen@diff))<tolerance
            assert np.all(np.abs(unseen@diff)<=np.linalg.norm(old_null,axis=1)*np.linalg.norm(diff)+tolerance)
        output[name]=measured
    return output


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(out):
    work=Path(__file__).resolve().parent
    lock=json.loads((work/'lock.json').read_bytes())
    assert lock['protocol_sha256']==digest(work/'protocol.json') and lock['runner_sha256']==digest(Path(__file__))
    records=[]
    for seed in SEEDS:
        a,b,unseen,start=fixture(seed)
        for n in OBSERVED:
            records.append({'seed':seed,'observed_constraints':n,'methods':audit(a[:n],b,unseen,start,seed,n)})
    aggregate={}
    for n in OBSERVED:
        rows=[r for r in records if r['observed_constraints']==n]
        aggregate[n]={}
        for arm in rows[0]['methods']:
            candidates=[r['methods'][arm] for r in rows]
            aggregate[n][arm]={field:median(row[field] for row in candidates) for field in
                               ('rank','updates_to_new_one_percent','old_observed_max_abs_delta','fresh_old_same_union_rms_delta')}
    result={'protocol':lock['protocol'],'lock_sha256':digest(work/'lock.json'),'generated_only':True,
            'nested_old_constraint_sizes':list(OBSERVED),'results':records,'median_by_scope':aggregate}
    with out.open('x') as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write('\n')
    print(json.dumps(aggregate,sort_keys=True))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
