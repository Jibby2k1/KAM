#!/usr/bin/env python3
"""Compare the same route fits on held-out native MuSiQue placements."""
import argparse
from pathlib import Path

import torch

from eval_kam_long_sparse import retrieval_score
from kam_adapter_preservation import digest
from kam_direct_route_supervision import LAYERS, OBJECTIVES, RUNS, load_updated, run_family, score_2wiki
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_musique_route_transfer import OFFSET, PER_LINK, PROTOCOL, WIDTH


@torch.inference_mode()
def evaluate(root, source, work, index, *, fixed=False, top4=False):
    assert torch.cuda.get_device_name() == GPU
    assert not (fixed and top4)
    assert not fixed or RUNS[index][1] == OBJECTIVES[1]
    name, identity, adapter, model, stack, projection, attention = load_updated(
        root, source, work, index, position_train=not fixed, head_budget=top4)
    mode = "varied-top4" if top4 else ("fixed" if fixed else "varied")
    _, _, prefix = run_family(top4, not fixed)
    archive = work / f"{prefix}-train-{name}.json"
    assert read(archive)["adapter_sha256"] == adapter
    data = work / "musique-route-transfer"
    manifest, input_path = data / "manifest.json", data / "inputs.json"
    frozen, inputs = map(read, (manifest, input_path))
    assert frozen["protocol"] == PROTOCOL and frozen["offsets"] == OFFSET
    assert frozen["inputs_sha256"] == digest(input_path)
    assert frozen["position_plan_sha256"] == digest(work / "route-position-training.json")
    cases = frozen["questions"]
    assert len(cases) == 2*PER_LINK and sum(r["linked"] for r in cases) == PER_LINK
    expected = [(r["id"], r["family"], o) for r in cases for o in (0,1)]
    output = {}
    with attention.installed():
        for runtime in (("protected",) if fixed else ("protected", "flash")):
            attention.mode = runtime
            output[runtime] = {}
            for key in OFFSET:
                rows = inputs[key]
                assert [(r["id"], r["family"], r["expected"]) for r in rows] == expected
                results, hits = [], []
                for i, case in enumerate(cases):
                    attention.hits = {}
                    attention.positives = torch.tensor(case["bridge_blocks"][key], device="cuda") if runtime == "protected" else None
                    results.extend(retrieval_score(model, stack, projection, {"retrieval": rows[2*i:2*i+2]}, context=WIDTH))
                    if runtime == "protected":
                        assert set(attention.hits) == set(LAYERS)
                        hits.append({"id": case["id"], "fraction": attention.hits})
                output[runtime][key] = {"retrieval": results, "route_hits": hits}
    secondary = {"intact": score_2wiki(work, identity, model, stack, projection, attention)} if top4 else {}
    write_json(work / f"musique-route-transfer-{mode}-{name}.json", identity | secondary | {
        "protocol": PROTOCOL, "training_placement": mode, "fixture_sha256": digest(manifest),
        "adapter_sha256": adapter, "fit_receipt_sha256": digest(archive), "width": WIDTH, "outcomes": output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--fixed", action="store_true")
    options.add_argument("--top4", action="store_true")
    args = parser.parse_args()
    evaluate(args.root, args.source, args.work, args.index, fixed=args.fixed, top4=args.top4)
