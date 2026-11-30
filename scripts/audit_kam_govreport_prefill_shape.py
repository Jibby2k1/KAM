#!/usr/bin/env python3
"""Trace the first observed causal-prefix differences under matched future-token controls."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest, stable
from benchmark_kam_shared_perplexity_prefix import ARMS, CONTEXTS, VOCAB_BATCH
from eval_kam_govreport_perplexity import MEMBER_SHA
from eval_kam_wikitext_full import DEVICE, read_adapter
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-govreport-causal-shape-numerics-v1"
CAP = 8
SAMPLE = 64


def freeze(work, data, previous):
    corpus = data / "govreport-ppl-manifest.json"
    parent = previous / "ppl-prefix-manifest.json"
    prior = read(parent)
    report = read(corpus)
    assert prior["parent_sha256"] == digest(corpus) and report["publisher_member_sha256"] == MEMBER_SHA
    reserve = {r["document_sha256"] for r in prior["cases"]}
    candidates = (r for r in report["reports"] if r["tokens"] >= CONTEXTS[-1] and r["document_sha256"] not in reserve)
    selected = sorted(candidates, key=lambda r: stable(PROTOCOL + r["id"]))[:CAP]
    assert len(selected) == CAP and len({r["document_sha256"] for r in selected}) == CAP
    positions = np.linspace(0, CONTEXTS[0] - 1, num=SAMPLE, dtype=int).tolist()
    assert len(set(positions)) == SAMPLE and positions[-1] == CONTEXTS[0] - 1
    write_json(work / "prefill-shape-manifest.json",
               {"protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "corpus_sha256": digest(corpus),
                "prior_sha256": digest(parent), "positions": positions, "reports": selected})


def measure(a, b):
    change = (a.float()-b.float()).abs()
    return {"max": float(change.max()), "mean": float(change.mean()),
            "fraction_changed": float((change != 0).float().mean())}


def trace(work, data, model_root, live, index):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import cross_entropy
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    manifest = work / "prefill-shape-manifest.json"
    plan = read(manifest)
    expected = data / "govreport-ppl-manifest.json"
    corpus = read(expected)
    tokens = data / "govreport-tokens.u32"
    assert plan["protocol"] == PROTOCOL and plan["corpus_sha256"] == digest(expected)
    assert plan["source_sha256"] == digest(Path(__file__)) and digest(tokens) == corpus["inputs_sha256"]
    assert torch.cuda.get_device_name() == DEVICE and corpus["model"] == list(model_identity(model_root)[:2])
    assert corpus["tokenizer_sha256"] == digest(model_root / "model" / "tokenizer.json")
    model, _ = load_registered_model(model_root)
    seed, arm = ARMS[index]
    pinned = corpus["checkpoint_lock"][f"{seed}-{arm}"]
    stack = read_adapter(model, model_root, live, seed, arm, pinned)
    assert (stack is None) == (arm == "base-flash")
    sample = torch.tensor(plan["positions"], device="cuda")
    narrow, wide = CONTEXTS
    capture = {}
    handles = []

    def collect(label):
        def hook(module, args, result):
            if isinstance(result, tuple):
                result = result[0]
            capture[label] = result[0].index_select(0, sample)
        return hook

    def collect_input(label):
        def hook(module, args):
            capture[label] = args[0][0].index_select(0, sample)
        return hook

    for i, layer in enumerate(model.model.layers):
        suffixes = (
            (layer.input_layernorm, "layer-input", True), (layer.input_layernorm, "input-norm", False),
            (layer.self_attn.q_proj, "query", False), (layer.self_attn.k_proj, "key", False),
            (layer.self_attn.v_proj, "value", False), (layer.self_attn.o_proj, "attention-reduction", True),
            (layer.self_attn.o_proj, "attention-projection", False), (layer, "layer-output", False),
        )
        for module, name, before in suffixes:
            key = f"{i:02d}/{name}"
            handle = (module.register_forward_pre_hook(collect_input(key)) if before
                      else module.register_forward_hook(collect(key)))
            handles.append(handle)
    n_sites = len(handles)
    source = np.fromfile(tokens, dtype="<u4")
    cases = []
    try:
        with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION), mixed_precision():
            for report in plan["reports"]:
                start = report["start"]
                raw = torch.from_numpy(source[start:start+wide].astype(np.int64)).cuda()
                flipped = torch.cat((raw[:narrow], raw[narrow:].flip(0)))
                assert torch.equal(raw[:narrow], flipped[:narrow]) and not torch.equal(raw[narrow:], flipped[narrow:])
                controls = {}
                for name, ids in (("short", raw[:narrow]), ("long", raw), ("long-altered-tail", flipped)):
                    capture.clear()
                    output = model.model(input_ids=ids[None,:], use_cache=False).last_hidden_state[0]
                    assert len(capture) == n_sites
                    losses = torch.cat([cross_entropy(model.lm_head(row).float(), gold, reduction="none")
                                        for row,gold in zip(output[:narrow-1].split(VOCAB_BATCH),
                                                            raw[1:narrow].split(VOCAB_BATCH), strict=True)])
                    controls[name] = {**capture, "last-layer": output.index_select(0,sample), "token-nll": losses}
                comparisons = {}
                for label, left, right in (("length-change", "short", "long"),
                                           ("held-shape-tail-change", "long", "long-altered-tail")):
                    a, b = controls[left], controls[right]
                    result = {key: measure(a[key], b[key]) for key in a}
                    first_change = next((key for key, values in result.items() if values["max"] > 0.), None)
                    comparisons[label] = {"first_nonzero": first_change, "sites": result}
                cases.append({"id": report["id"], "comparisons": comparisons})
                print(arm, report["id"], *(x["first_nonzero"] for x in comparisons.values()), flush=True)
    finally:
        for handle in handles:
            handle.remove()
    write_json(work / f"prefill-shape-reader-{index}.json",
               {"protocol": PROTOCOL, "manifest_sha256": digest(manifest), "source_sha256": plan["source_sha256"],
                "seed": seed, "arm": arm, "gpu": DEVICE, "checkpoint": pinned, "torch": str(torch.__version__),
                "cases": cases})


def summarize(work, output):
    manifest = work / "prefill-shape-manifest.json"
    plan = read(manifest)
    assert plan["source_sha256"] == digest(Path(__file__))
    hashes = {manifest.stem: digest(manifest)}
    report = {}
    for index, (seed, arm) in enumerate(ARMS):
        path = work / f"prefill-shape-reader-{index}.json"
        receipt = read(path)
        assert (receipt["protocol"], receipt["gpu"], receipt["seed"], receipt["arm"]) == (PROTOCOL,DEVICE,seed,arm)
        assert receipt["manifest_sha256"] == digest(manifest) and receipt["source_sha256"] == plan["source_sha256"]
        assert [r["id"] for r in receipt["cases"]] == [r["id"] for r in plan["reports"]]
        by_mode = {}
        for mode in ("length-change", "held-shape-tail-change"):
            records = [r["comparisons"][mode] for r in receipt["cases"]]
            by_mode[mode] = {"first_nonzero": [r["first_nonzero"] for r in records],
                             "maximum_token_nll_change": max(r["sites"]["token-nll"]["max"] for r in records),
                             "average_fraction_changed": float(np.mean([r["sites"]["token-nll"]["fraction_changed"]
                                                                        for r in records]))}
        report[arm] = by_mode
        hashes[path.stem] = digest(path)
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": hashes, "reports": CAP, "positions": SAMPLE, "outcomes": report})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for mode, fields in (("freeze", ("work", "data", "previous")), ("run", ("work", "data", "model", "live")),
                         ("summary", ("work", "output"))):
        command = sub.add_parser(mode)
        for field in fields:
            command.add_argument(field,type=Path)
        if mode == "run":
            command.add_argument("index", type=int, choices=range(len(ARMS)))
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.work, args.data, args.previous)
    elif args.stage == "run":
        trace(args.work, args.data, args.model, args.live, args.index)
    else:
        summarize(args.work, args.output)
