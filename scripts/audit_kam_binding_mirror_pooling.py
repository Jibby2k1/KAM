#!/usr/bin/env python3
"""Replay continuous and hard mirrored rankings and transfer one slot offset."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_binding_contextual_control import PROTOCOL as PARENT, READERS
from eval_kam_binding_language_shift import CONDITIONS, CORPORA
from kam_math_kl_protocol import write_json
from run_kam_evidence_binding import read

PROTOCOL = "kam-binding-continuous-mirror-audit-v1"
MODEL_ARMS = ("full-llama", "names-only")


def replay(inputs, original, language):
    manifest_file = language / "language-manifest.json"
    manifest = read(manifest_file)
    previously = read(original)
    assert previously["protocol"] == PARENT and previously["language_manifest_sha256"] == digest(manifest_file)
    scores, slot_signs, hashes = {}, {}, {}
    for corpus in CORPORA:
        raw = inputs / f"contextual-{corpus}.json"
        hashes[raw.stem] = digest(raw)
        assert hashes[raw.stem] == previously["raw_sha256"][raw.stem]
        data = read(raw)
        assert data["language_manifest_sha256"] == digest(manifest_file)
        path = language / f"language-{corpus}.json"
        assert digest(path) == manifest["panels"][corpus]["fixture_sha256"]
        cases = read(path)
        groups = len(cases)
        assert [r["id"] for r in cases] == manifest["panels"][corpus]["group_ids"]
        truth = np.array([[[v["gold"] for v in g["surface"][cond]] for cond in CONDITIONS] for g in cases])
        original_gold_is_b = truth[..., None] ^ np.arange(2)
        slot_signs[corpus] = original_gold_is_b * 2 - 1
        scores[corpus] = {arm: np.asarray([v[arm] for v in data["results"]]).reshape(groups,len(CONDITIONS),4,2)
                          for arm in READERS}
    return scores, slot_signs, hashes


def single_offset_windows(signed, sign):
    raw = signed * sign
    if_gold_a = np.where(sign < 0, raw, -np.inf)
    if_gold_b = np.where(sign > 0, raw, np.inf)
    return if_gold_a.max(axis=(2,3)), if_gold_b.min(axis=(2,3))


def best_offset(lower, upper):
    values = np.unique(np.concatenate((lower.ravel(),upper.ravel(), [0.])))
    candidates = np.unique(np.concatenate((values, (values[1:]+values[:-1])/2)))
    counts = np.array([((lower<c)&(c<upper)).sum() for c in candidates])
    return float(min(candidates[counts==counts.max()], key=lambda value:(abs(value),value)))


def audit(inputs, original, language):
    bank, signs, raw = replay(inputs,original,language)
    rng = np.random.default_rng(14973)
    results = {}
    for corpus in CORPORA:
        outcome = bank[corpus]
        groups = len(outcome["full-llama"])
        bootstrap = rng.integers(0,groups,size=(10_000,groups))
        stats = {}
        for arm,scores in outcome.items():
            pooled = scores.mean(axis=-1) > 0
            both = (scores>0).all(axis=-1)
            gain = (pooled.all(axis=-1).astype(float)-both.all(axis=-1)).mean(axis=1)
            stats[arm] = {"pooled_quartet": dict(zip(CONDITIONS,pooled.all(axis=-1).mean(axis=0).tolist(),strict=True)),
                          "pooled_view": dict(zip(CONDITIONS,pooled.mean(axis=(0,2)).tolist(),strict=True)),
                          "both_quartet": dict(zip(CONDITIONS,both.all(axis=-1).mean(axis=0).tolist(),strict=True)),
                          "pooled_minus_strict_average": {"points":float(gain.mean()),
                              "ci95_article":np.quantile(gain[bootstrap].mean(axis=1),(.025,.975)).tolist()},
                          "median_abs_slot_center":float(np.median(np.abs(scores[...,0]-scores[...,1])/2))}
        assert all(x==0 for x in stats["no-note"]["pooled_quartet"].values())
        assert (outcome["oracle-name-then-e5"]>0).all()
        assert np.array_equal(outcome["names-only"]>0,outcome["names-then-e5"]>0)
        for arm in MODEL_ARMS:
            other = next(c for c in CORPORA if c != corpus)
            offset = best_offset(*single_offset_windows(bank[other][arm],signs[other]))
            lower, upper = single_offset_windows(outcome[arm],signs[corpus])
            held_out = (lower < offset) & (offset < upper)
            attainable = lower < upper
            scores = outcome[arm] - offset*signs[corpus]
            assert np.array_equal(held_out,(scores>0).all(axis=(2,3)))
            assert not (attainable & ~(outcome[arm].mean(axis=-1)>0).all(axis=-1)).any()
            stats[arm]["offset_selected_on_other_corpus"] = {
                "corpus":other,"offset":offset,
                "heldout_quartet":dict(zip(CONDITIONS,held_out.mean(axis=0).tolist(),strict=True)),
                "heldout_single":dict(zip(CONDITIONS,(scores>0).mean(axis=(0,2,3)).tolist(),strict=True)),
                "oracle_per_quartet":dict(zip(CONDITIONS,attainable.mean(axis=0).tolist(),strict=True))}
        results[corpus] = {"groups":groups,"arms":stats}
    return {"protocol":PROTOCOL,"source_summary_sha256":digest(original),"raw_sha256":raw,
            "language_manifest_sha256":digest(language/"language-manifest.json"),"corpora":results}


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("input","original","language","output"):
        cli.add_argument(name,type=Path)
    a=cli.parse_args()
    write_json(a.output,audit(a.input,a.original,a.language))
