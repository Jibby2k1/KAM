#!/usr/bin/env python3
"""Measure affine separability in a small, untrained evidence-binding pilot."""

import argparse
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from kam_adapter_preservation import digest
from kam_musique_cached_retrieval import ENCODER, ENCODER_FILES, REVISION
from prepare_kam_musique_endpoint_pairs import candidate, literal
from prepare_kam_native_musique import MEMBERS
from prepare_kam_natural_router import title_key
from run_kam_natural_feasibility import Encoder


def stable(value):
    return sha256(f"kam-binding-geometry-pilot-v1:{value}".encode()).hexdigest()


def segment_distance(a, b, c, d):
    """Minimize the squared distance between two closed line segments."""
    u, v = b - a, c - d
    design = np.column_stack((u, v))
    offset = a - c
    candidates = []
    interior, *_ = np.linalg.lstsq(design, -offset, rcond=None)
    if np.all((interior >= 0) & (interior <= 1)):
        candidates.append(np.linalg.norm(offset + design @ interior))
    for fixed in range(2):
        direction = design[:, 1 - fixed]
        squared_length = direction @ direction
        for boundary in (0, 1):
            start = offset + boundary * design[:, fixed]
            position = np.clip(-(start @ direction) / squared_length, 0, 1) if squared_length else 0
            candidates.append(np.linalg.norm(start + position * direction))
    return float(min(candidates))


def build_pairs(source, count):
    with ZipFile(source) as archive:
        source_rows = [json.loads(row) for row in archive.open(MEMBERS["train"])]
    titles, anchors, retained = set(), set(), []
    for row in sorted(source_rows, key=lambda row: stable(row["id"])):
        if not row["id"].startswith("2hop__") or (record := candidate(row)) is None:
            continue
        anchor = record["anchor"]
        endpoint = record["evidence"][-1]
        title = title_key(endpoint["title"])
        passage = endpoint["title"] + ". " + endpoint["body"]
        if title in titles or anchor.casefold() in anchors:
            continue
        if len(retained) % 2:
            previous = retained[-1]
            if literal(anchor, previous["passage"]) or literal(previous["anchor"], passage):
                continue
        titles.add(title)
        anchors.add(anchor.casefold())
        retained.append({"id": record["id"], "title": title, "anchor": anchor, "passage": passage})
        if len(retained) == 2 * count:
            break
    assert len(retained) == 2 * count
    return list(zip(retained[::2], retained[1::2], strict=True))


def mapping(a, b):
    return f"The amber case concerns {a}. The cobalt case concerns {b}."


def summarize(queries, keys):
    pp, pm, mp, mm = queries.transpose(1, 0, 2)
    contrast = pp + mm - pm - mp
    oracle = np.array([segment_distance(a, b, c, d) / 2 for a, b, c, d in zip(pp, mm, pm, mp, strict=True)])
    norm = np.linalg.norm(contrast, axis=1)
    assert np.all(oracle <= norm / 4 + 1e-10)
    key_difference = keys[:, 0] - keys[:, 1]
    unscaled = np.einsum("bvd,bd->bv", queries, key_difference)
    joint_correct = (unscaled * np.array([1, -1, -1, 1]) > 0).all(axis=1)
    return {"median_interaction_norm": float(np.median(norm)),
            "max_interaction_norm": float(norm.max()),
            "median_best_unit_affine_margin": float(np.median(oracle)),
            "strictly_separable_at_1e_minus_6": int((oracle > 1e-6).sum()),
            "frozen_e5_complete_quartets": int(joint_correct.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--count", type=int, default=96)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    torch.set_num_threads(4)
    revision = json.loads((args.assets / "revisions.json").read_text())[ENCODER]
    assert revision == REVISION
    encoder_root = args.assets / "encoder"
    encoder = Encoder(encoder_root, batch=24, device="cpu")
    pairs = build_pairs(args.source, args.count)
    requests = [f"Which passage gives the evidence for the {role} case?" for role in ("amber", "cobalt")]
    notes = [[mapping(left["anchor"], right["anchor"]), mapping(right["anchor"], left["anchor"])]
             for left, right in pairs]
    prompts = [f"{request} {note}" for group in notes for request in requests for note in group]
    joint = encoder(prompts, "query", max_length=256).numpy().astype(np.float64).reshape(args.count, 4, -1)
    request_vectors = encoder(requests, "query", max_length=256).numpy().astype(np.float64)
    note_vectors = encoder(list(chain.from_iterable(notes)), "query", max_length=256).numpy().astype(np.float64)
    additive = (request_vectors[None, :, None, :] + note_vectors.reshape(args.count, 1, 2, -1)) / 2
    keys = encoder([row["passage"] for row in chain.from_iterable(pairs)], "passage", max_length=256)
    keys = keys.numpy().astype(np.float64).reshape(args.count, 2, -1)
    additive_result = summarize(additive.reshape(joint.shape), keys)
    assert additive_result["strictly_separable_at_1e_minus_6"] == 0
    assert additive_result["frozen_e5_complete_quartets"] == 0
    result = {"pairs": args.count, "source_sha256": digest(args.source), "encoder_revision": revision,
              "numpy_version": np.__version__, "torch_version": str(torch.__version__),
              "encoder_files": {name: digest(encoder_root / name) for name in ENCODER_FILES},
              "additive_encoding": additive_result, "joint_encoding": summarize(joint, keys),
              "pilot_reservations": [{"id": row["id"], "endpoint_title": row["title"]}
                                     for row in chain.from_iterable(pairs)]}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
