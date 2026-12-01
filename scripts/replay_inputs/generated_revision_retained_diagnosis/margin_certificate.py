#!/usr/bin/env python3
"""Fit a candidate linear sign rule and verify its margins by exact integers."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
import torch

import diagnose as d


def main():
    p=ArgumentParser(description=__doc__); p.add_argument('--report',type=Path,required=True); a=p.parse_args()
    torch.set_num_threads(1)
    assert d.digest(d.PROTOTYPE)==d.PIN
    api, canary = d.load(d.PROTOTYPE), d.load(d.CANARY)
    original=json.loads(d.ORIGINAL.read_bytes())
    stream,query,present,payload=canary.generated_rows(api)
    label=api.bits(payload)
    _,state,_=d.train_writer(api,canary,stream,query,present,payload,label,original)
    rows=torch.cat((state.to(torch.int64),query,torch.ones(len(state),1,dtype=torch.int64)),dim=1)
    assert torch.equal(state,state.to(torch.uint8).float())
    varying=(rows!= rows[0]).any(dim=0); varying[-1]=True
    x=rows[:,varying].numpy().astype(np.int64)
    y=np.concatenate((present[:,None].numpy(),label.numpy()),axis=1).astype(np.int64)*2-1
    verified = []
    infeasible = []
    exact_predictions=torch.zeros((len(rows),y.shape[1]),dtype=torch.float64)
    scale=10**7
    for column in range(y.shape[1]):
        keep=np.ones(len(rows),dtype=bool) if column==0 else present.numpy()
        xx, yy=x[keep], y[keep,column]
        oriented=xx*yy[:,None]
        fit=linprog(np.zeros(x.shape[1]), A_ub=-oriented, b_ub=-np.ones(len(oriented)),
                    bounds=[(None,None)]*x.shape[1],method='highs')
        if not fit.success:
            infeasible.append({'column':column,'solver_status':int(fit.status)})
            continue
        numerator=[round(float(a)*scale) for a in fit.x]
        # Python integers make the reported feasibility independent of floating arithmetic.
        signs=[sum(int(cell)*w for cell,w in zip(row,numerator,strict=True)) for row in x]
        margins=[sign*int(tag) for sign,tag,active in zip(signs,y[:,column],keep,strict=True) if active]
        assert min(margins)>0, column
        exact_predictions[:,column]=torch.tensor([1 if sign>=0 else -1 for sign in signs],dtype=torch.float64)
        verified.append({'column':column,'positive_integer_minimum_signed_margin':min(margins),
                         'support_coefficients':sum(w!=0 for w in numerator),'rows_certified':int(keep.sum())})
    readout=None if infeasible else canary.score_output(exact_predictions,present,label)
    report={'protocol':'kam-generated-retained-linear-sign-certificate-v1',
            'scope':'Exact rational sign verification on fit-only generated rows; LP finds candidate coefficients.',
            'original_canary_sha256':d.digest(d.ORIGINAL),'affine_parameter_denominator':scale,
            'all_feature_columns_with_bias':rows.shape[1],'active_columns_with_bias':x.shape[1],
            'solved_classifiers':verified,'unverified_classifiers':infeasible,'exact_fit_views':readout}
    a.report.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
