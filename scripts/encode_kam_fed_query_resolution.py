#!/usr/bin/env python3
"""Encode archive measure spans without exposing answer labels or archive values."""

import argparse
from pathlib import Path

from audit_kam_natural_data import digest
from eval_kam_revision_memory_fed_transfer import frozen_features
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-fed-query-resolution-encoding-v1"


def encode(work, anchor, projection, model, batch):
    import torch

    manifest, text_file = work/"manifest.json", work/"blind-encoding.json"
    original = read(manifest)
    assert not original["test_outcomes_in_gpu_inputs"] and digest(text_file) == original["blind_sha256"]
    metadata = read(text_file)
    texts = sorted(set(metadata["mentions"]).union(
        name for series in metadata["profiles"].values() for name in series.values()))
    checkpoint = read(anchor)
    state, seconds, gpu = frozen_features(texts, model, projection, checkpoint, batch)
    out = work/"frozen-measure-features.pt"
    temp = out.with_suffix(".pending")
    torch.save({"text":texts,"features":state},temp)
    temp.replace(out)
    write_json(work/"frozen-measure-encoding.json",{
        "protocol":PROTOCOL,"gpu":gpu,"run_seconds":seconds,"texts":len(texts),"sha_features":digest(out),
        "source_sha256":digest(Path(__file__)),"freeze_sha256":digest(manifest),"parent_sha256":digest(anchor),
        "outcomes_and_numeric_payloads_loaded":False,"model_manifest_sha256":checkpoint["model_manifest_sha256"],
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work","anchor","projection","model"):
        p.add_argument(name,type=Path)
    p.add_argument("--batch",type=int,default=96)
    a = p.parse_args()
    encode(a.work,a.anchor,a.projection,a.model,a.batch)
