#!/usr/bin/env python3
"""Replay held-out routing and accuracy after position-diverse training."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import LAYERS, OBJECTIVES, ROUTE_WEIGHT
from prepare_kam_direct_route_position import PLACEMENTS, WIDTHS
from prepare_kam_evidence_loss import read
from prepare_kam_route_position_training import PROTOCOL, SHIFTS
from summarize_kam_block_shortlist import score_matrix
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_pretrained_endpoint_selection import family_difference

MATCHED = ("source_checkpoint_sha256", "initial_adapter_sha256", "training_manifest_sha256", "exposure_sha256",
           "evidence_manifest_sha256", "teacher_sha256", "gpu", "seed", "parameters", "steps", "peak_lr",
           "lm_kl", "endpoint_weight", "route_weight", "bridge_sha256")


def paired_receipts(work, placement, frozen):
    raw, hashes = {}, {}
    for seed in SEEDS:
        position_pair, fit_hashes = [], []
        for arm in OBJECTIVES:
            name = f"{seed}-{arm}"
            paths = [work / f"{prefix}-{name}.json" for prefix in (
                "position-train", "position-eval", "direct-train", "direct-eval", "direct-position-eval")]
            new, evaluation, initial, fixed_intact, fixed_position = map(read, paths)
            assert new["protocol"] == evaluation["protocol"] == PROTOCOL
            assert new["position_plan_sha256"] == evaluation["position_plan_sha256"] == digest(placement)
            assert all(new[k] == evaluation[k] == initial[k] == fixed_intact[k] == fixed_position[k] for k in MATCHED)
            assert evaluation["adapter_sha256"] == new["adapter_sha256"]
            assert initial["adapter_sha256"] == fixed_intact["adapter_sha256"] == fixed_position["adapter_sha256"]
            assert new["route_weight"] == (ROUTE_WEIGHT if arm == OBJECTIVES[1] else 0.)
            assert new["evidence_exposure_sha256"] != initial["evidence_exposure_sha256"]
            assert [r["step"] for r in new["history"]] == [1,3,8,16,32,64,96,128]
            assert digest(frozen) == evaluation["positions"]["fixture_sha256"] == fixed_position["fixture_sha256"]
            position_pair.append(new["evidence_exposure_sha256"])
            fit_hashes.append(new["parameter_sha256"])
            raw[seed,arm] = {"varied": evaluation["positions"]["outcomes"],
                            "fixed": fixed_position["outcomes"],
                            "intact": {"varied": evaluation["intact"], "fixed": fixed_intact}}
            hashes.update({p.stem:digest(p) for p in paths})
        assert len(set(position_pair)) == 1 and len(set(fit_hashes)) == 2
    return raw, hashes


def summarize(work):
    placement = work / "route-position-training.json"
    frozen = work / "direct-route-position" / "manifest.json"
    spec, train_spec = map(read, (frozen, placement))
    assert tuple(train_spec["allowed_shifts"]) == SHIFTS and train_spec["protocol"] == PROTOCOL
    assert spec["shift_tokens"] == 512 and 512 not in SHIFTS
    assert train_spec["source_bridge_labels_sha256"] == spec["training_annotation_sha256"] == digest(work / "bridge-block-audit.json")
    assert train_spec["source_manifest_sha256"] == digest(work / "evidence-manifest.json")
    original = work / "direct-route-holdout" / "twowiki-manifest.json"
    original_meta = read(original)
    labels = work / "direct-route-holdout" / "bridge-targets.json"
    pg = work / "transfer-manifest.json"
    books = [r["id"] for r in read(pg)["pg19"]]
    assert spec["source_sha256"] == digest(original)
    raw, hashes = paired_receipts(work, placement, frozen)
    results = {}
    for width in map(str,WIDTHS):
        cases = spec["fixture"][width]["questions"]
        family = np.array([r["family"] for r in cases])
        linked = np.array([r["anchored_foil"] for r in cases])
        expected = [(r["id"], r["family"], o) for r in cases for o in (0,1)]
        previous = original_meta["fixture"][width]["questions"]
        assert expected == [(r["id"], r["family"], o) for r in previous for o in (0,1)]
        assert len(cases)==128 and linked.sum()==64
        tables = {}
        for runtime in ("flash", "protected"):
            modes = ("fixed", "varied") if runtime == "protected" else ("varied",)
            accuracy, hits = {}, {}
            for training in modes:
                for arm in OBJECTIVES:
                    for location in PLACEMENTS:
                        values = [raw[s,arm][training][width][runtime][location] for s in SEEDS]
                        key = (training,arm,location)
                        accuracy[key] = np.stack([margin_panel(r["retrieval"], expected, exact=True)>0 for r in values])
                        if runtime == "protected":
                            assert all([h["id"] for h in r["hits"]] == [q["id"] for q in cases] for r in values)
                            hits[key] = np.array([[[h["fractions"][str(i)] for i in LAYERS] for h in r["hits"]] for r in values])
                            assert np.isfinite(hits[key]).all() and ((0<=hits[key]) & (hits[key]<=1)).all()
                        else:
                            assert all(not r["hits"] for r in values)
            metrics = {"pg19": {}}
            for training in ("fixed","varied"):
                for arm in OBJECTIVES:
                    panels = [raw[s,arm]["intact"][training] for s in SEEDS]
                    assert all((r["holdout_sha256"],r["labels_sha256"],r["transfer_sha256"]) ==
                               tuple(map(digest,(original,labels,pg))) for r in panels)
                    nll = np.stack([score_matrix(r["outcomes"][width][runtime],books,expected,windows=1)[0] for r in panels])
                    metrics["pg19"][f"{training}_{arm}"] = {"perplexity":float(np.exp(nll.mean())),
                                                              "by_seed":np.exp(nll.mean(axis=1)).tolist()}
            groups = {"all":np.ones(len(cases),dtype=bool),"linked":linked,"unlinked":~linked}
            for cohort, keep in groups.items():
                delta_accuracy = {loc: family_difference(accuracy["varied",OBJECTIVES[1],loc][:,keep],
                    accuracy["varied",OBJECTIVES[0],loc][:,keep], family[keep]) for loc in PLACEMENTS}
                cell = {"retrieval_accuracy": {"_".join(k):float(v[:,keep].mean()) for k,v in accuracy.items()},
                        "varied_route_minus_varied_endpoint_accuracy":delta_accuracy}
                if runtime=="protected":
                    cell["retrieval_hit"] = {"_".join(k):float(v[:,keep].mean()) for k,v in hits.items()}
                    cell["varied_minus_fixed_route_hit"] = {loc: continuous_interval(
                        (hits["varied",OBJECTIVES[1],loc]-hits["fixed",OBJECTIVES[1],loc]).mean(axis=-1)[:,keep],
                        family[keep]) for loc in PLACEMENTS}
                    cell["route_hit_at_shifted_by_layer"] = {m:{str(l):float(hits[m,OBJECTIVES[1],"shifted"][:,keep,j].mean())
                          for j,l in enumerate(LAYERS)} for m in modes}
                metrics[cohort] = cell
            tables[runtime] = metrics
        results[width] = tables
    primary = results["8192"]["protected"]["all"]
    hit = primary["varied_minus_fixed_route_hit"]["shifted"]
    accu = primary["varied_route_minus_varied_endpoint_accuracy"]["shifted"]
    decision = {"shifted_routing_recovery":hit["mean_delta"]>=.15 and hit["paired_family_bootstrap95_given_seeds"][0]>0
                and sum(x>0 for x in hit["by_seed"])>=2,
                "shifted_accuracy_noninferiority":accu["paired_family_bootstrap95_given_seeds"][0]>-.05}
    return {"protocol":PROTOCOL,"position_training_sha256":digest(placement),"position_holdout_sha256":digest(frozen),
            "raw_sha256":hashes,"outcomes":results,"decision":decision}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))
