"""County-paired inference for the frozen four-rotation native crossover."""

import numpy as np

SEED=915201
DRAWS=20_000
POSITIONS=4


def contrast(values):
    return values[...,0]-values[...,1:].mean(-1)


def paired_grade(adjusted,raw,stock):
    adjusted=np.asarray(adjusted,dtype=np.float64)
    raw=np.asarray(raw,dtype=np.float64)
    stock=np.asarray(stock)
    if adjusted.shape!=raw.shape or raw.shape!=(24,POSITIONS) or stock.shape!=raw.shape:
        raise ValueError("The 24 counties must contribute all four positions")
    if not (np.isfinite(adjusted).all() and np.isfinite(raw).all()
            and np.issubdtype(stock.dtype,np.integer) and ((stock>=0)&(stock<=36)).all()):
        raise ValueError("A county contrast or source competence count is invalid")
    draws=np.random.default_rng(SEED).integers(len(adjusted),size=(DRAWS,len(adjusted)))
    adjusted_contrast=contrast(adjusted)
    raw_contrast=contrast(raw)
    primary_interval=np.quantile(adjusted_contrast[draws].mean(1),[.025,.975]).tolist()
    competence=bool((stock==36).all())
    if not competence:
        classification="descriptive_stock_gate_missed"
    elif primary_interval[0]>0:
        classification="first_row_attenuation"
    elif primary_interval[1]<0:
        classification="first_row_amplification"
    else:
        classification="unresolved"
    return {
        "primary_first_minus_later_adjusted":{
            "mean_native_logits":float(adjusted_contrast.mean()),"paired_percentile_ci95":primary_interval},
        "secondary_first_minus_later_unadjusted":{
            "mean_native_logits":float(raw_contrast.mean()),
            "paired_percentile_ci95":np.quantile(raw_contrast[draws].mean(1),[.025,.975]).tolist()},
        "adjusted_by_printed_position":adjusted.mean(0).tolist(),
        "unadjusted_by_printed_position":raw.mean(0).tolist(),
        "stock_joint_correct_by_printed_position":stock.sum(0).tolist(),
        "full_county_views_by_position":24*36,
        "bootstrap":{"draws":DRAWS,"seed":SEED,"unit":"county_with_all_rotations"},
        "stock_pass":competence,"decision":classification,
    }
