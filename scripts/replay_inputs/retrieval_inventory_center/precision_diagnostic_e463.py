"""Exploratory generated replay of the shared-availability score plateau."""
import numpy as np

from center_e463 import D, Estimate, wire
from run_e463 import ARMS, SEEDS, WORLDS, arrange, generate


RESOLUTION=1e-10


def summaries(values,gold):
    ranking=np.argsort(-values,axis=0,kind='stable')
    selected=set(ranking[:5])
    return set(np.flatnonzero(gold)).issubset(selected),selected


def run():
    _,locked=arrange()
    all_={}
    for world in WORLDS:
        results={a:{'raw_complete5_endpoints':0,'resolution_tied_complete5_endpoints':0,
                    'raw_both_shared_support_kept':0,'resolution_tied_both_shared_support_kept':0,
                    'exact_neutral_plateau_endpoints':0,'near_neutral_plateau_endpoints':0,
                    'near_plateau_max_raw_span':0.,'endpoints':0} for a in ARMS}
        for seed,estimators in zip(SEEDS,locked[world][0],strict=True):
            data,gold=generate(seed,world,'held')
            for q,k,g in zip(data.queries,data.keys,gold,strict=True):
                true=q.mean(axis=0)
                shared=set(np.flatnonzero(g[0]&g[1]))
                neutral=~(g[0]^g[1])
                for a in ARMS:
                    fixed=estimators[a] if a!='paired_oracle_evaluation_only' else Estimate(a,np.zeros(D),true,np.zeros((D,D)))
                    raw_shared,coarse_shared=[],[]
                    for row,own in zip(q,g,strict=True):
                        scores=fixed.score(row,k)
                        raw,select=summaries(scores,own)
                        tie,coarse=summaries(np.rint(scores/RESOLUTION),own)
                        plateau=float(np.ptp(scores[neutral]))
                        r=results[a]
                        r['raw_complete5_endpoints']+=raw
                        r['resolution_tied_complete5_endpoints']+=tie
                        r['near_neutral_plateau_endpoints']+=plateau<=RESOLUTION
                        r['exact_neutral_plateau_endpoints']+=plateau==0
                        r['near_plateau_max_raw_span']=max(r['near_plateau_max_raw_span'],plateau)
                        r['endpoints']+=1
                        raw_shared.append(shared.issubset(select))
                        coarse_shared.append(shared.issubset(coarse))
                    r['raw_both_shared_support_kept']+=all(raw_shared)
                    r['resolution_tied_both_shared_support_kept']+=all(coarse_shared)
        all_[world]=results
    return {'registered_primary_changed':False,'separate_posthoc_numerical_sensitivity':True,'resolution':RESOLUTION,
            'no_refit_or_selection_change':True,'generated_only':True,'worlds':all_}


if __name__=='__main__':
    print(wire(run()).decode().strip())
