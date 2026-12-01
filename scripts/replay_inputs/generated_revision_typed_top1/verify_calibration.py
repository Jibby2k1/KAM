#!/usr/bin/env python3
"""Independently replay the frozen calibration choice without opening either final split."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('--code-root',type=Path,required=True);a=p.parse_args()
spec=importlib.util.spec_from_file_location('fit_run',Path(__file__).with_name('study.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
torch.set_num_threads(1);torch.set_num_interop_threads(1)
old,prior=r.load_prior(a.code_root); locked=r.register(old,prior);assert locked==r.read(a.work/'manifest.json')
r.authenticate_fit(old,a.work); signed=r.read(a.work/'calibration-seal.json')
visits={}; clean,clean_pin,_=r.materialize(old,locked,'calibration_id',visits,'calibrate');near,near_pin,_=r.materialize(old,locked,'calibration_near',visits,'calibrate')
assert (clean_pin,near_pin)==(signed['id_sha256'],signed['near_sha256'])
state,q,gold,_,_=(torch.cat((x,y)) for x,y in zip(clean,near,strict=True))
truth=gold.tolist(); known=[i for i,t in enumerate(truth) if t!=36]; near_null=[i for i,t in enumerate(truth) if i>=len(clean[2]) and t==36]
verified={}
with torch.inference_mode():
    for seed in r.FIT:
        data,mask=old.features(state,q); pred=r.model(old,a.work,seed)(data,mask).numpy()
        maxima=pred[:,:36].argmax(axis=1); margins=pred[np.arange(len(pred)),maxima]-pred[:,36]
        baseline=sum(float(margins[i])>=0 and maxima[i]==truth[i] for i in known)
        candidates=[0.]+sorted({float(np.nextafter(x,np.float32(np.inf))) for x in margins if x>=0})
        choices=[]
        for threshold in candidates:
            remaining=sum(float(margins[i])>=threshold and maxima[i]==truth[i] for i in known)
            if baseline-remaining<=3:
                correct=sum(float(margins[i])<threshold for i in near_null)
                choices.append((threshold,remaining,correct))
        selected=min(choices,key=lambda x:(-x[2],-x[1],x[0]))
        receipt=signed['by_seed'][str(seed)]
        assert selected==(receipt['threshold'],receipt['calibrated_known_exact_latest'],receipt['calibrated_near_exact_null'])
        assert len(candidates)==receipt['candidate_count'] and len(choices)==receipt['allowed_candidate_count']
        verified[str(seed)]={'threshold_reproduced':True,'candidates_verified':len(candidates),'allowed_candidates':len(choices)}
assert visits=={'calibration_id':16,'calibration_near':24}
r.write(a.work/'independent-calibration-verification.json',{'protocol':'kam-generated-typed-top1-validation-calibration-choice-verification-v1','calibration_only_access':visits,
      'direct_float32_candidates_and_selection_reproduced':verified})
