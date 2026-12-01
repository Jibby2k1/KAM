#!/usr/bin/env python3
"""Score sealed archive transfer predictions and apply the registered decisions."""

import argparse
from decimal import Decimal
from pathlib import Path

import numpy as np

from analyze_kam_revision_reader_development import REPLICATES, block_draw
from audit_kam_natural_data import digest
from eval_kam_revision_memory_fed_transfer import PROTOCOL, VARIANTS
from fit_kam_revision_memory_heads import ARMS, SEEDS, VIEWS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from prepare_kam_vintage_revisions import read_series

SCORE_PROTOCOL = "kam-ld12-revision-fed-transfer-score-v1"


def load_values(source, eligibility):
    values = {}
    for series, item in read(eligibility)["series"].items():
        wb = source/item["source"]["file"]
        assert digest(wb)==item["source"]["sha256"]
        values[series] = read_series(wb,series)
    return values


def target(case, view):
    if view=="unknown":
        return (None,None)
    patched = dict(case["arrival_edits"][view])
    key = (case["series"], case["observation"])
    cutoff = case["cutoff"]
    choices = [(published,j+1,Decimal(value)) for j,(series,observation,published,arrival,value)
               in enumerate(case["events"]) if (series,observation)==key and
               max(published,patched.get(j,arrival))<=cutoff]
    _, chosen, value = max(choices)
    return (chosen,value)


def summarize(work, candidates, candidate_manifest, oracle, eligibility, sources, output):
    p = work/"revision-fed-transfer-manifest.json"
    i = work/"revision-fed-transfer-inputs.json"
    m = work/"revision-fed-transfer-addresses.json"
    o = work/"revision-fed-transfer-predictions.json"
    lock, pred, origin = read(p),read(o),read(candidate_manifest)
    assert lock["protocol"]==pred["protocol"]==PROTOCOL and pred["manifest_sha256"]==digest(p)
    assert lock["test_inputs_sha256"]==digest(i) and lock["score_mapping_sha256"]==digest(m)
    assert lock["candidate_manifest_sha256"]==digest(candidate_manifest)
    assert digest(candidates)==origin["candidate_inputs_sha256"] and digest(eligibility)==origin["eligibility_sha256"]
    assert lock["locked_oracle_sha256"]==origin["sealed_oracle_sha256"]==digest(oracle)
    assert not pred["oracle_loaded"] and not pred["calibration_selection_reopened"]
    base, numeric_oracle, identities = read(candidates),read(oracle),read(m)
    ids = [c["id"] for c in base]
    assert ids == [r["id"] for r in numeric_oracle] == [r["id"] for r in identities]
    assert len(ids)==lock["cases"] and len(set(ids))==lock["cases"]
    values = load_values(sources,eligibility)
    actual_values, labels_actual, expected = [], [], []
    for row,known,addresses in zip(base,numeric_oracle,identities,strict=True):
        row_values = [None]
        row_values.extend(Decimal(values[s][q][pub]) for s,q,pub in addresses["row_identities"])
        actual_values.append(row_values)
        outcomes = [target(row,view) for view in VIEWS]
        labels = [Decimal(known["answers"][view]) if view!="unknown" else None for view in VIEWS]
        assert labels==[v for _,v in outcomes]
        labels_actual.append(labels)
        expected.append([index or 0 for index,_ in outcomes])
    expected = np.asarray(expected)
    known = read(i)["variants"]
    rng = np.random.default_rng(861227)
    by_series, n_series = block_draw([c["series"] for c in base],rng)
    by_quarter, n_quarter = block_draw([c["observation"] for c in base],rng)
    assert n_series==lock["series"] and n_quarter==lock["observation_blocks"]
    weights = {"series":by_series,"observation_quarter":by_quarter,"series_and_observation_quarter":by_series*by_quarter}

    def paired_delta(cells):
        center = cells.mean(axis=0)
        bands = {}
        for name, weight in weights.items():
            ok = weight.sum(axis=1)>0
            draws = (weight[ok]@center)/weight[ok].sum(axis=1)
            bands[name] = np.quantile(draws,(.025,.975)).tolist()
        return {"point":float(center.mean()),"bands":bands,"per_seed":cells.mean(axis=1).tolist()}

    findings = {}
    for variant in VARIANTS:
        outcome = pred["raw_outputs"][variant]
        keys = [(cid,view) for cid in ids for view in VIEWS]
        assert [tuple(row) for row in outcome["order"]]==keys
        assert [x["id"] for x in known[variant]]==ids
        raw = {}
        for arm in ARMS:
            exact, payloads = [], []
            for seed in SEEDS:
                v = outcome[f"{arm}-{seed}"]
                selections = np.asarray(v["chosen_record"]).reshape(len(ids),len(VIEWS))
                assert np.isfinite(v["margin"]).all()
                copied = []
                for case, row in enumerate(selections):
                    encoded = known[variant][case]
                    valid = [pointer for pointer,_ in encoded["records"]]
                    copy_ok = []
                    for view, index, label in zip(VIEWS,row,labels_actual[case],strict=True):
                        assert index==0 or encoded["visible"][view][valid.index(index)]
                        copy_ok.append(actual_values[case][index]==label)
                    copied.append(copy_ok)
                exact.append(selections==expected)
                payloads.append(copied)
            raw[arm] = (np.stack(exact),np.asarray(payloads))
        delta = {}
        for mode,index in (("dated_record",0),("copied_value",1)):
            a,b = (raw[name][index] for name in ARMS)
            delta[f"{mode}_joint"] = paired_delta(b[:,:,:2].all(-1).astype(float)-a[:,:,:2].all(-1))
            delta[f"{mode}_sham"] = paired_delta(b[:,:,2].astype(float)-a[:,:,2])
        a,b = (raw[name][0] for name in ARMS)
        delta["unknown_abstention"] = paired_delta(b[:,:,3].astype(float)-a[:,:,3])
        groups = {}
        for arm,(row,val) in raw.items():
            good_before = int(row[:,:,0].sum())
            groups[arm] = {
                "joint_dated_record":float(row[:,:,:2].all(-1).mean()),
                "joint_copied_value":float(val[:,:,:2].all(-1).mean()),
                "before_after_sham_exact_record":float(row[:,:,:3].all(-1).mean()),
                "record_success_by_view":dict(zip(VIEWS,row.mean(axis=(0,1)).tolist(),strict=True)),
                "numeric_success_by_view":dict(zip(VIEWS,val.mean(axis=(0,1)).tolist(),strict=True)),
                "sham_retention_given_correct_before": float((row[:,:,0]&row[:,:,2]).sum()/good_before) if good_before else None,
                "joint_dated_record_by_seed":row[:,:,:2].all(-1).mean(axis=1).tolist(),
                "joint_dated_record_by_series":{
                    s:float(row[:,[i for i,c in enumerate(base) if c["series"]==s],:2].all(-1).mean())
                    for s in sorted(values)},
            }
        findings[variant] = {"paired_radial_minus_dot":delta,"metrics":groups}
    primary = findings[lock["primary"]]["paired_radial_minus_dot"]
    joint,sham = primary["dated_record_joint"], primary["dated_record_sham"]
    gate = joint["point"]>=lock["practical_advancement_points"]/100 and (
        joint["bands"]["series_and_observation_quarter"][0]>0) and (
        sham["bands"]["series_and_observation_quarter"][0]>=-lock["sham_noninferiority_points"]/100)
    write_json(output,{
        "protocol":SCORE_PROTOCOL,"transfer_manifest_sha256":digest(p),"prediction_sha256":digest(o),
        "numeric_oracle_sha256":digest(oracle),"script_sha256":digest(Path(__file__)),
        "cases":len(ids),"seeds":SEEDS,"series_blocks":n_series,"quarter_blocks":n_quarter,
        "bootstrap_replicates":REPLICATES,"gpu":pred["gpu"],"encoding_seconds":pred["encoding_seconds"],
        "results":findings,"primary":lock["primary"],"radial_advancement_gate":bool(gate),
    })


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("work","candidates","candidate_manifest","oracle","eligibility","sources","output"):
        ap.add_argument(f"--{field.replace('_','-')}",type=Path,required=True)
    a = ap.parse_args()
    summarize(a.work,a.candidates,a.candidate_manifest,a.oracle,a.eligibility,a.sources,a.output)
