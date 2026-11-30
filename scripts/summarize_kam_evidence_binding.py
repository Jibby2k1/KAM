#!/usr/bin/env python3
"""Report paired binding gains with fixed-template and family-cluster intervals."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from run_kam_evidence_binding import ARMS, CONTROLLED, DEVELOPMENT, PROTOCOL, SEEDS, read

DRAWS = 10_000


def counts(correct):
    row = {"complete": correct.all(axis=-1).mean(),
           "per_seed": correct.all(axis=-1).mean(axis=1).tolist(),
           "view": correct.mean()}
    if correct.shape[-1] == 4:
        row["reciprocal_assignment"] = (correct[..., ::2] & correct[..., 1::2]).mean()
        row["reciprocal_request"] = (correct[..., :2] & correct[..., 2:]).mean()
    return row


def intervals(delta, families):
    names = sorted(set(families))
    members = [np.flatnonzero(families == name) for name in names]
    assert all(len(a) for a in members)
    rng = np.random.default_rng(731439)
    each = delta.mean(axis=0)
    by_fixed = np.zeros(DRAWS)
    for group in members:
        draw = rng.choice(group, size=(DRAWS, len(group)))
        by_fixed += each[draw].sum(axis=1)
    by_fixed /= len(families)
    by_family = None
    loo = None
    if len(members) > 1:
        totals = np.array([each[a].sum() for a in members])
        sizes = np.array([len(a) for a in members])
        sample = rng.integers(0, len(members), size=(DRAWS, len(members)))
        by_family = np.quantile(totals[sample].sum(axis=1) / sizes[sample].sum(axis=1), (.025, .975)).tolist()
        drop = (each.sum() - totals) / (len(families) - sizes)
        loo = [float(drop.min()), float(drop.max())]
    return {"estimate": float(each.mean()), "conditional_stratified_95": np.quantile(by_fixed, (.025, .975)).tolist(),
            "family_cluster_95": by_family, "leave_one_family_out": loo, "per_seed": delta.mean(axis=1).tolist()}


def passed(result, required, confidence, seed_count=None):
    interval = result[confidence]
    return (interval is not None and result["estimate"] >= required and interval[0] > 0
            and (seed_count is None or sum(d > 0 for d in result["per_seed"]) >= seed_count))


def consume(work):
    frozen = work / "binding-manifest.json"
    manifest, chosen, encoded = map(read, (frozen, work / "chosen.json", work / "encoded.json"))
    assert manifest["protocol"] == chosen["protocol"] == encoded["protocol"] == PROTOCOL
    assert encoded["binding_manifest_sha256"] == digest(frozen) and chosen["encoded_sha256"] == digest(work/"encoded.json")
    expected = sorted(set(encoded["inputs"]) - set(DEVELOPMENT))
    receipts, reports = {}, []
    for seed in SEEDS:
        fit = work / f"fit-{seed}.json"
        receipt = work / f"sealed-score-{seed}.json"
        fit_raw, packet = read(fit), read(receipt)
        assert digest(fit) == chosen["fit_sha256"][fit.stem] and fit_raw["seed"] == packet["seed"] == seed
        assert packet["protocol"] == PROTOCOL and packet["chosen_sha256"] == digest(work/"chosen.json")
        assert sorted(packet["panels"]) == expected
        assert packet["gpu"] == fit_raw["gpu"] == encoded["device"]
        receipts.update({path.stem: digest(path) for path in (fit, receipt)})
        reports.append(packet["panels"])
    receipts.update({path.stem: digest(path) for path in (work/"encoded.json", work/"chosen.json")})
    analysis = {}
    for panel in expected:
        versions = [r[panel] for r in reports]
        titles = manifest["panels"][panel]["group_ids"]
        families = np.array(versions[0]["families"])
        for r in versions:
            assert r["ids"] == titles and np.array_equal(r["families"], families)
        models = ("frozen", *ARMS)
        assert all(set(r["arms"]) == set(models) for r in versions)
        raw = {arm: [r["arms"][arm] for r in versions] for arm in models}
        scores = {arm: np.array([r["signed_margins"] for r in outputs]) for arm, outputs in raw.items()}
        assert all(np.isfinite(v).all() and v.shape[:2] == (len(SEEDS), len(titles)) for v in scores.values())
        assert all(r["candidate_order_parity"] for output in raw.values() for r in output)
        metrics = {arm: counts(value > 0) | {"p50_panel_rank_ms": median(r["rank_panel_ms"] for r in raw[arm]),
                "mean_nll": float(np.mean([r["label_metrics"]["nll"] for r in raw[arm]]))} for arm, value in scores.items()}
        assert all(abs(m["complete"] - np.mean([r["label_metrics"]["whole"] for r in raw[arm]])) < 1e-6
                   for arm, m in metrics.items())
        finished = {arm: (value > 0).all(axis=-1).astype(float) for arm, value in scores.items()}
        main = finished["nonlinear-qk"] - finished["affine"]
        contrast = intervals(main, families)
        reference = intervals(finished["nonlinear-qk"] - finished["frozen"], families)
        row = {"groups": len(titles), "family_count": len(set(families)), "metrics": metrics, "nonlinear_minus_affine": contrast,
               "nonlinear_minus_frozen": reference,
               "by_family_delta": {str(family): float(main[:, families == family].mean()) for family in sorted(set(families))}}
        chosen_arm = raw["nonlinear-qk"]
        mechanisms = {}
        for name in chosen_arm[0]["trained_head_interventions"]:
            patched = np.array([r["trained_head_interventions"][name] for r in chosen_arm])
            mechanisms[name] = counts(patched > 0)
        row["trained_head_interventions"] = mechanisms
        if panel in CONTROLLED:
            row["minimum_size_reached"] = (manifest["controlled_passes_size"] if panel == "test"
                                         else manifest["supplement"]["passes_size"][panel])
            row["passes_registered_effect_at_this_size"] = (row["minimum_size_reached"]
                 and passed(contrast, .05, "conditional_stratified_95", 4) and reference["estimate"] > 0)
            row["family_generalization_interval_excludes_zero"] = (contrast["family_cluster_95"] is not None
                                                                  and contrast["family_cluster_95"][0] > 0)
            row["complete_view_ablation"] = {tag: {arm: counts(np.array([r[tag] for r in raw[arm]]) > 0)
                for arm in models} for tag in ("only-request", "only-note", "additive")}
            norms = np.asarray(versions[0]["encoder_interaction_norm"])
            best = np.asarray(versions[0]["best_local_unit_affine_margin"])
            row["geometry"] = {"interaction_norm_median": float(np.median(norms)), "local_margin_median": float(np.median(best)),
                               "local_margin_gt_1e_minus_6": int((best > 1e-6).sum()),
                               "unscaled_affine_contrast_abs_median": float(np.median(np.abs(np.array(
                                   [r["unscaled_affine_contrast"] for r in raw["affine"]]))))}
            band = []
            for at, scores_ in enumerate(scores["affine"]):
                boundaries = versions[at]["affine_margin_bands_from_validation"]
                band.append(np.digitize(scores_.min(axis=-1), boundaries))
            band = np.asarray(band)
            row["by_validation_affine_margin_band"] = [
                {"presentations": int((band == k).sum()),
                 "nonlinear_minus_affine": float(main[band == k].mean()) if (band == k).any() else None}
                for k in range(4)]
        else:
            row["minimum_size_reached"] = (manifest["native_passes_size"] if panel == "native" else manifest["supplement"]["native_passes_size"])
            row["passes_registered_effect_at_this_size"] = row["minimum_size_reached"] and passed(contrast, .03, "family_cluster_95")
        analysis[panel] = row
    return {"protocol": PROTOCOL, "source_manifest_sha256": digest(frozen), "raw_sha256": receipts, "panels": analysis}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write_json(args.output, consume(args.work))
