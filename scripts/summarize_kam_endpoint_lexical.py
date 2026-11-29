#!/usr/bin/env python3
"""Replay lexical endpoint baselines against matched neural evidence checkpoints."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from summarize_kam_pretrained_endpoint_selection import family_difference

PROTOCOL = "kam-endpoint-lexical-v1"


def summarize(outcome, manifest, core, archive):
    held, fit, baseline = map(read, (outcome, manifest, core))
    assert held["protocol"] == PROTOCOL and held["fit_sha256"] == digest(manifest)
    names = ("musique", "hotpot", "fresh_hotpot")
    assert [held["fixtures"][domain] for domain in names] == fit["eval_manifest_sha256"]
    with gzip.open(archive, "rt") as f:
        raw = json.load(f)
    cuts = ("shape", "question", "earlier")
    results = {}
    for domain in names:
        spans = held["outcomes"][domain]
        for width, examples in spans.items():
            if width == "4096":
                assert examples == spans["8192"]
            values = {a: np.array([r["margins"][a] > 0 for r in examples], dtype=bool) for a in cuts}
            y = {}
            for arm in ("flash", "protected"):
                rows = []
                for seed in SEEDS:
                    stem = f"eval-{seed}-{arm}-evidence"
                    payload = raw[stem].encode()
                    assert hashlib.sha256(payload).hexdigest() == baseline["raw_sha256"][stem]
                    n = json.loads(payload)["outcomes"][width][arm][domain]
                    assert [(r["id"], r["family"], r["expected"]) for r in n] == [
                        (r["id"], r["family"], order) for r in examples for order in (0,1)]
                    rows.append([b["margin"] > a["margin"] for a, b in zip(n[::2], n[1::2], strict=True)])
                y[arm] = np.array(rows, dtype=bool)
            linked = np.array([r["linked"] for r in examples], dtype=bool)
            families = np.array([r["family"] for r in examples])
            strata = {}
            for label, keep in (("all", np.ones_like(linked)), ("linked", linked), ("unlinked", ~linked)):
                cell = {name: value[None, keep] for name, value in values.items()}
                cell.update({name: value[:, keep] for name, value in y.items()})
                comp = (("earlier", "question"), ("question", "shape"),
                        ("earlier", "protected"), ("question", "protected"), ("earlier", "flash"))
                stats = {f"{a}_minus_{b}": family_difference(cell[a], cell[b], families[keep])
                         for a, b in comp}
                strata[label] = {"questions": int(keep.sum()), "accuracy": {k: float(v.mean()) for k, v in cell.items()},
                                 "paired": stats}
            results.setdefault(domain, {})[width] = strata
    return {"protocol": PROTOCOL, "raw_sha256": digest(outcome), "source_core_sha256": digest(core), "outcomes": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("outcome", "manifest", "core", "archive", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    write_json(a.output, summarize(a.outcome, a.manifest, a.core, a.archive))
