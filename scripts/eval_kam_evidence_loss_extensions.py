#!/usr/bin/env python3
"""Audit earlier-evidence dependence after matched protected adapter continuation."""
import argparse
from pathlib import Path

import torch

from eval_kam_backbone_shortlist import load
from eval_kam_long_sparse import retrieval_score
from kam_adapter_preservation import SEEDS, digest
from kam_evidence_loss import ARMS, OBJECTIVES, STEPS
from kam_live_token_factorial import GPU, fingerprint
from kam_math_kl_protocol import write_json
from kam_query_window_flash import WindowAttention
from prepare_kam_evidence_loss import read
from prepare_kam_evidence_loss_intervention import LENGTHS, MODES, PROTOCOL
from prepare_kam_evidence_loss_transfer import PROTOCOL as TRANSFER_PROTOCOL

RUNS = tuple((seed, objective) for seed in SEEDS for objective in OBJECTIVES)
CORPORA = ("musique", "hotpot")


def load_checkpoint(root, source, work, index, *, arm="protected"):
    seed, objective = RUNS[index]
    name = f"{seed}-{arm}-{objective}"
    model, stack, projection, _, checkpoint, attention = load(root, source, work, seed, WindowAttention)
    trained = work / f"adapter-{name}.pt"
    table = read(work / f"eval-{name}.json")
    receipt = read(work / f"train-{name}.json")
    assert digest(trained) == table["updated_adapter_sha256"] == receipt["adapter_sha256"]
    payload = torch.load(trained, map_location="cpu", weights_only=True)
    keys = payload["identity"]
    assert (keys["seed"], keys["training_arm"], keys["objective"], keys["source_checkpoint_sha256"],
            payload["step"]) == (seed, arm, objective, checkpoint, STEPS)
    stack.modules.load_state_dict(payload["adapter"])
    assert fingerprint(stack.modules.state_dict()) == receipt["parameter_sha256"]
    provenance = {"gpu": GPU, "seed": seed, "objective": objective, "adapter_sha256": receipt["adapter_sha256"],
                  "core_eval_sha256": digest(work / f"eval-{name}.json")}
    return name, provenance, model, stack, projection, attention


@torch.inference_mode()
def run_intervention(root, source, work, index):
    name, provenance, model, stack, projection, attention = load_checkpoint(root, source, work, index)
    outcomes, fixture_hashes = {}, {}
    with attention.installed():
        for corpus in CORPORA:
            manifest = work / f"intervention-{corpus}-manifest.json"
            inputs = work / f"intervention-{corpus}-inputs.json"
            spec = read(manifest)
            assert (spec["protocol"], spec["corpus"], spec["input_sha256"]) == (PROTOCOL, corpus, digest(inputs))
            fixture_hashes[corpus] = digest(manifest)
            edited = read(inputs)
            domain = {}
            for width in LENGTHS:
                by_attention = {}
                for inference in ARMS:
                    attention.mode = inference
                    by_attention[inference] = {
                        mode: retrieval_score(model, stack, projection, {"retrieval": edited[str(width)][mode]}, context=width)
                        for mode in MODES
                    }
                domain[str(width)] = by_attention
            outcomes[corpus] = domain
    write_json(work / f"intervention-eval-{name}.json", provenance | {"protocol": PROTOCOL,
        "fixtures": fixture_hashes, "outcomes": outcomes})


@torch.inference_mode()
def run_transfer(root, source, work, index):
    name, provenance, model, stack, projection, attention = load_checkpoint(root, source, work, index)
    audit = work / "evidence-train-documents.json"
    manifest = work / "twowiki-manifest.json"
    spec = read(manifest)
    assert (spec["protocol"], spec["disjoint_doc_audit_sha256"], spec["training_manifest_sha256"]) == (
        TRANSFER_PROTOCOL, digest(audit), digest(work / "evidence-manifest.json"))
    forbidden = set(read(audit)["ids"])
    outcomes = {}
    attention.mode = "protected"
    with attention.installed():
        for width in LENGTHS:
            inputs = work / f"twowiki-{width}.json"
            fixture = spec["fixture"][str(width)]
            assert fixture["sha256"] == digest(inputs)
            assert all(forbidden.isdisjoint((*r["support_ids"], r["foil_id"], *r["filler_ids"])) for r in fixture["questions"])
            outcomes[str(width)] = retrieval_score(model, stack, projection, {"retrieval": read(inputs)}, context=width)
    write_json(work / f"twowiki-eval-{name}.json", provenance | {"protocol": TRANSFER_PROTOCOL,
        "inference": "protected", "fixture_sha256": digest(manifest), "outcomes": outcomes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("mode", choices=("intervention", "transfer"))
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    a = parser.parse_args()
    launch = run_intervention if a.mode == "intervention" else run_transfer
    launch(a.root, a.source, a.work, a.index)
