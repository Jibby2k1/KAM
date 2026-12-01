"""Diagnose score scale with no changes to the selected FewRel readers."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from model import ARMS, PROTOCOL, Head, digest, json_file, json_lines, role_margin, write_json
from run import check_feature_lock, check_file, load_features, panel_dir


def scale_on_development(margins):
    def derivative(scale):
        return float(np.mean(-margins * np.exp(-np.logaddexp(0., scale*margins))))
    low, high = 1/32, 4.
    if derivative(low) >= 0:
        return low
    if derivative(high) <= 0:
        return high
    for _ in range(64):
        middle = (low+high)/2
        if derivative(middle) <= 0:
            low = middle
        else:
            high = middle
    return (low+high)/2


def probability_metrics(margins):
    nll = np.logaddexp(0., -margins).mean()
    wrong_probability = np.exp(-np.logaddexp(0., margins))
    return {"nll":float(nll), "brier":float((wrong_probability**2).mean()),
            "mean_absolute_margin":float(np.abs(margins).mean())}


def area_under_roc(orientation, gold_earlier):
    score, y = orientation.ravel(), gold_earlier.ravel()
    assert np.isfinite(score).all() and y.any() and not y.all()
    expected = y.sum() * ((~y).sum())
    ordered = np.argsort(score, kind="stable")
    positives, total = 0, 0.
    previous_bottom_negatives = 0
    sorted_scores, labels = score[ordered], y[ordered]
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1, len(ordered)]
    for start,end in zip(boundaries,boundaries[1:]):
        block = labels[start:end]
        positives, negatives = int(block.sum()), int((~block).sum())
        total += positives*(previous_bottom_negatives + .5*negatives)
        previous_bottom_negatives += negatives
    return float(total / expected)


@torch.inference_mode()
def collect(model, data):
    query, keys, role, gold, earlier = data
    assert torch.count_nonzero(role) == 0
    margins = role_margin(model(query,keys),role,gold).to(torch.float64).cpu().numpy()
    y = gold.cpu().numpy() == np.asarray(earlier)
    return margins, y


def replay(args):
    spec, setup = json_file(PROTOCOL), Path(__file__).with_name("calibration-protocol.json")
    protocol = json_file(setup)
    manifest, features = check_feature_lock(args.source, args.work, spec)
    seal_path = args.work / "all-selections-sealed.json"
    expected = args.expected_seal_sha256 or protocol["primary_seal_sha256"]
    assert digest(seal_path) == expected
    seal = json_file(seal_path)
    seeds = [str(v) for v in spec["training"]["paired_seeds"]]
    measured = {}
    scale_chance = np.asarray([[-1.,1.], [1.,-1.]])
    assert scale_on_development(scale_chance) == 1/32
    assert area_under_roc(np.array([0,1,1,2]),np.array([False,False,True,True])) == .875
    for fold in spec["split"]:
        dev, held = fold["development"], fold["test"]
        parts = load_features(args.work,features,"anonymized",(dev,held),"cpu")
        split = {}
        for family in (dev,held):
            labels = panel_dir(args.source,family) / f"labels-{family}.jsonl"
            check_file(labels,args.source,manifest)
            split[family] = parts[family].take(json_lines(labels),full=False)
        directory=args.work/f"held-out-{held}"
        choices=directory/"selection.json"
        assert digest(choices) == seal["folds"][held]["selection_sha256"]
        selected=json_file(choices)["choices"]
        measured[held]={}
        for arm in ARMS:
            measured[held][arm]={}
            for seed in seeds:
                row=selected[arm]["development"][seed]
                checkpoint = directory/row["file"]
                assert digest(checkpoint) == row["checkpoint_sha256"]
                reader=Head(arm)
                reader.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cpu"),strict=True)
                reader.eval()
                m_dev,_ = collect(reader,split[dev])
                old,y = collect(reader,split[held])
                scale=scale_on_development(m_dev)
                new=scale*old
                assert np.array_equal(old > 0,new > 0)
                measured[held][arm][seed]={"calibration_scale":scale, "raw":probability_metrics(old),
                                          "calibrated":probability_metrics(new),
                                          "auroc":area_under_roc(np.where(y,old,-old),y),
                                          "pair_em":float((old > 0).all(1).mean()),
                                          "dev_raw_nll":probability_metrics(m_dev)["nll"],
                                          "dev_calibrated_nll":probability_metrics(scale*m_dev)["nll"]}
    aggregate={}
    for arm in ARMS:
        rows=[r for source in measured.values() for r in source[arm].values()]
        aggregate[arm]={"cell_means":{typ:{key:mean(item[typ][key] for item in rows)
                                           for key in ("nll","brier","mean_absolute_margin")}
                                     for typ in ("raw","calibrated")},
                        "mean_auroc":mean(item["auroc"] for item in rows),
                        "mean_multiplier":mean(item["calibration_scale"] for item in rows),
                        "pair_em":mean(item["pair_em"] for item in rows)}
    payload={"protocol_sha256":digest(setup),"primary_seal_sha256":digest(seal_path),
             "strict_rank_signs_preserved":True,"folds":measured,"aggregate":aggregate,
             "new_models_fit":False,"reused_test_is_descriptive":True}
    write_json(args.output,payload)
    print(aggregate)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","work","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--expected-seal-sha256", help="Pass the seal hash of an independent replay.")
    torch.set_num_threads(1)
    replay(parser.parse_args())
