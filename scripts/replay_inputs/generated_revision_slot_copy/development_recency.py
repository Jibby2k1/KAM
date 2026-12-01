#!/usr/bin/env python3
"""Inspect the learned same-key ordering on the registered development split only."""

import argparse
from pathlib import Path

import torch

import run_study as frozen


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('--code-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    repo=a.code_root.resolve(); spec,splits=frozen.check_registration(repo)
    assert frozen.execution_lock(repo,spec)==frozen.read(a.work/'execution-lock.json')
    frozen.seal_check(a.work)
    proto=frozen.load(repo/frozen.PROTO,'recency_development_prototype')
    fixture=frozen.load(repo/frozen.PACKAGE/'development_fixture.py','recency_development_features')
    events={}; data,digest=frozen.materialize(proto,fixture,splits['development'],'development',events)
    states,_,target,_,features=data
    mask=(torch.arange(len(target))%5)==1
    assert int(mask.sum())==32 and bool((target[mask]==3).all())
    assert torch.equal(features[mask,0,:40],features[mask,3,:40])
    assert torch.equal(features[mask,0,41],features[mask,3,41])
    assert bool((features[mask,0,40]<features[mask,3,40]).all())
    evidence={}
    for seed in frozen.SEEDS:
        model=frozen.Router(); source=a.work/f'{seed}-router.pt'
        matrix=torch.load(source,map_location='cpu',weights_only=True)['state'];model.load_state_dict(matrix)
        slope=float(matrix['scorer.weight'][0,40]); assert slope<0
        with torch.inference_mode():
            score=model(features,states)[mask]; prediction=score.argmax(-1)
            assert bool((score[:,0]>score[:,3]).all())
        evidence[str(seed)]={'recency_coefficient_sign':'negative','after_rows':len(score),
                              'old_score_strictly_above_latest':int((score[:,0]>score[:,3]).sum()),
                              'old_slot_selected':int((prediction==0).sum()),'latest_slot_selected':int((prediction==3).sum())}
    assert events=={'development':16}
    frozen.write(a.output,{'protocol':'kam-generated-revision-slot-copy-development-recency-v1','posthoc':True,
        'split_used':'development','test_episode_builds':0,'development_data_sha256':digest,'rows_by_seed':evidence,
        'mechanism':'Equal keys and occupancy force the two score differences to depend only on the fitted position coefficient. The negative sign ranks the old slot above the latest. This diagnosis concerns the fitted linear router.'})


if __name__=='__main__':
    main()
