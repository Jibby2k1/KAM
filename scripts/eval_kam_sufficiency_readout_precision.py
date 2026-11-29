#!/usr/bin/env python3
"""Score BF16 and factored FP64 margins on identical final hidden states."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from kam_adapter_preservation import digest
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_native_sufficiency_fit import RUNS, fixtures, load_fitted
from kam_pretrained_adapters import mixed_precision
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from prepare_kam_musique_oracle_answerability import LAYOUTS

PROTOCOL = "kam-native-sufficiency-readout-precision-v1"
READOUTS = ("bf16", "float32", "factored64")


def margins(model, stack, weight, tokens):
    mask = torch.ones_like(tokens, dtype=torch.bool)
    positions = (mask.long().cumsum(-1)-1).clamp_min(0)
    stack.context(mask, False)
    with mixed_precision():
        hidden = model.model(input_ids=tokens, attention_mask=mask, position_ids=positions,
                             use_cache=False).last_hidden_state[:, -1:, :]
        low = F.linear(hidden, weight)[:, 0].float()
    high = F.linear(hidden.float(), weight.float())[:, 0]
    diff = weight[1].double() - weight[0].double()
    exact = F.linear(hidden.double(), diff[None, :])[:, 0, 0]
    scores = torch.stack((low[:, 1]-low[:, 0], high[:, 1]-high[:, 0], exact))
    assert bool(torch.isfinite(scores).all())
    return scores.tolist()


def evaluate_panel(model, stack, projection, prompts, width, baseline=None):
    records = []
    for start in range(0, len(prompts), 2):
        rows = prompts[start:start+2]
        tokens = torch.tensor([r["ids"] for r in rows], device="cuda")
        assert tokens.shape == (2,width)
        outputs = margins(model, stack, projection, tokens)
        for i, row in enumerate(rows):
            seen = {k: row[k] for k in ("id", "family", "expected")}
            found = {mode: score[i] for mode,score in zip(READOUTS,outputs,strict=True)}
            if baseline is not None:
                ref = baseline[start+i]
                assert all(ref[k] == v for k,v in seen.items()) and ref["margin"] == found["bf16"]
            records.append(seen | {"margins": found})
    return records


@torch.inference_mode()
def evaluate(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU
    torch.set_float32_matmul_precision("highest")
    native_cases, native_inputs, fixture, gate = fixtures(work, "test")
    name, keys, fit, path, model, stack, projection, attention = load_fitted(root, source, work, index, gate)
    archived = work / f"native-sufficiency-eval-{name}.json"
    previous = read(archived)
    assert previous["adapter_sha256"] == fit["adapter_sha256"] and previous["test_fixture_sha256"] == fixture
    assert previous["fit_receipt_sha256"] == digest(path)
    folder = work / "musique-oracle-answerability"
    manifest_path = folder / "manifest.json"
    exact_cases = read(manifest_path)
    assert exact_cases["parent_sha256"] == digest(work / "musique-native-answerability" / "manifest.json")
    fit_manifest = work / "native-sufficiency-broad" / "fit" / "manifest.json"
    assert digest(fit_manifest) == fit["fit_fixture_sha256"]
    for key in ("id","family"):
        used = {r[key] for r in read(fit_manifest)["cases"]}
        assert used.isdisjoint({r[key] for r in exact_cases["cases"]})
        assert used.isdisjoint({r[key] for r in native_cases})
    expected = [(r["id"]+"@"+label, r["family"], order)
                for r in exact_cases["cases"] for label in CLASSES for order in (0,1)]
    exact_inputs = {}
    for layout in LAYOUTS:
        p = folder / f"answerability-{layout}.json"
        assert digest(p) == exact_cases["input_sha256"][layout]
        exact_inputs[layout] = read(p)
        assert [(r["id"],r["family"],r["expected"]) for r in exact_inputs[layout]] == expected
    output = {}
    with attention.installed():
        for policy in ("protected","flash"):
            attention.mode = policy
            native = {str(width): evaluate_panel(model,stack,projection,prompts,width,
                      previous["outcomes"][str(width)][policy]["answerability"])
                      for width,prompts in native_inputs.items()}
            exact = {layout: evaluate_panel(model,stack,projection,prompts,LAYOUTS[layout])
                     for layout,prompts in exact_inputs.items()}
            output[policy] = {"native": native, "exact": exact}
    write_json(work / f"sufficiency-readout-{name}.json", {"protocol": PROTOCOL, "seed": keys["seed"],
        "objective": keys["objective"], "adapter_sha256": fit["adapter_sha256"], "baseline_sha256": digest(archived),
        "native_sha256": fixture, "exact_sha256": digest(manifest_path), "outcomes": output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "work"):
        parser.add_argument(key, type=Path)
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    args = parser.parse_args()
    evaluate(args.root, args.source, args.work, args.index)
