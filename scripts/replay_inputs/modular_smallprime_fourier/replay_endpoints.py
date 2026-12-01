"""Reload all six local checkpoints and replay their final train/dev endpoints only."""
from itertools import product
import os
from pathlib import Path

import numpy as np

from fit_study import (ROOT, PLAN_PIN, array_hash, configured_runtime, file_hash, materialize,
                        read, read_plan, score, split_groups, verify_manifest, write_json)
from intervene import fitted_models


def main():
    plan=read_plan()
    ref=configured_runtime(plan)
    manifest,pin=verify_manifest(plan)
    decision=read(ROOT/'acquisition-decision.json')
    assert not decision['passed_acquisition_gate']
    assert decision['fit_manifest_sha256']==pin
    phases=manifest['phases_by_fit_seed']
    replayed=[]
    for seed in plan['fit_seeds']:
        groups=split_groups(plan,seed)
        canonical=[{tuple(sorted((int(a),int(b)))) for a,b in x} for x in groups]
        assert [len(x) for x in canonical]==[347,74,75]
        assert sum(len(x) for x in canonical)==len(set.union(*canonical))==31*32//2
        row=phases[str(seed)]
        assert list(map(array_hash,groups))==[row['groups_'+phase] for phase in ('fit','development','final')]
        fit,dev=(materialize(plan['prime'],group) for group in groups[:2])
        for arm,model in fitted_models(plan,ref,seed,pin).items():
            expected=read(ROOT/f'fit-{seed}-{arm}.json')['ages']['6144']
            result={name:score(model,inputs) for name,inputs in (('training',fit),('development',dev))}
            assert result==expected
            replayed.append((seed,arm))
    assert replayed==list(product(plan['fit_seeds'],plan['ordered_arms']))
    assert not (ROOT/'final-open-marker.json').exists() and not (ROOT/'direction-seal.json').exists()
    receipt={
        'protocol':plan['protocol'],'plan_sha256':PLAN_PIN,'fit_manifest_sha256':pin,
        'acquisition_decision_sha256':file_hash(ROOT/'acquisition-decision.json'),
        'replay_code_sha256':file_hash(Path(__file__)),'exact_checkpoint_reload_and_endpoint_metric_matches':len(replayed),
        'separate_split_order_and_unordered_nonoverlap_rechecked_for_seed_pairs':len(plan['fit_seeds']),
        'all_fit_and_development_6144_metrics_equal':True,'final_features_or_labels_materialized':False,
    }
    write_json(ROOT/'fit-dev-reload-receipt.json',receipt)
    print('Six checkpoint reloads exactly reproduced final training and development endpoints.')


if __name__=='__main__':
    os.umask(0o077)
    main()
