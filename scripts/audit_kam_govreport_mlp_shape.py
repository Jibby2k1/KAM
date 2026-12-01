#!/usr/bin/env python3
"""Attribute the native 2K-to-wide prefill difference around the gated MLP."""

import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from audit_kam_govreport_prefill_shape import measure
from benchmark_kam_shared_perplexity_prefix import VOCAB_BATCH
from eval_kam_wikitext_full import DEVICE
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-govreport-mlp-shape-attribution-v1"
TILE = 2048
MODES = ("native", "first-mlp-2k", "all-mlps-2k")
FRESH = 8


def freeze(work, data, ragged, previous, aligned, trace):
    corpus = data / "govreport-ppl-manifest.json"
    sample = read(corpus)
    source = ragged / "ragged-prefill-reader-0.json"
    prior = read(source)
    assert prior["arm"] == "base-flash" and len(prior["results"]) == 6
    excluded = {r["id"] for r in read(previous / "ppl-prefix-manifest.json")["cases"]}
    excluded |= {r["id"] for r in read(aligned / "aligned-prefill-manifest.json")["documents"]}
    excluded |= {r["id"] for r in read(trace / "prefill-shape-manifest.json")["reports"]}
    all_reports = {r["id"]:r for r in sample["reports"]}
    failures = []
    for r in prior["results"]:
        row = max(r["rows"],key=lambda p:p["short_vs_long"]["max"])
        assert r["max_target_stage"] == "00/layer-output" and row["short_width"] == TILE and row["left"] == 0
        failures.append({**all_reports[r["id"]], "group": "known-failure", "wide": row["long_width"],
                         "target": row["token"], "original_target_loss_delta": r["reproduced_max"]})
    fresh = sorted((r for r in sample["reports"] if r["id"] not in excluded and r["tokens"] >= 8193),
                   key=lambda r: stable(PROTOCOL + r["id"]))[:FRESH]
    assert len(fresh) == FRESH
    docs = failures + [{**r, "group": "reserved", "wide": 8192, "target": 1} for r in fresh]
    assert len({r["document_sha256"] for r in docs}) == len(docs)
    write_json(work / "mlp-shape-manifest.json", {"protocol": PROTOCOL, "source_sha256": digest(Path(__file__)),
               "corpus_sha256": digest(corpus), "known_outcomes_sha256": digest(source), "reports": docs})


@contextmanager
def chunks(model, mode):
    import torch

    layers = model.model.layers
    chosen = () if mode == "native" else (layers[:1] if mode == "first-mlp-2k" else layers)
    callbacks = [(layer.mlp, layer.mlp.forward) for layer in chosen]
    try:
        for mlp, ordinary in callbacks:
            def windowed(x, function=ordinary):
                if x.size(1) <= TILE:
                    return function(x)
                return torch.cat([function(part) for part in x.split(TILE,dim=1)],dim=1)
            mlp.forward = windowed
        yield
    finally:
        for mlp, original in callbacks:
            mlp.forward = original


def trace(model, ids, sample):
    layer = model.model.layers[0]
    values, hooks = {}, []

    def capture(label, before):
        def hook(_module, args, output=None):
            x = args[0] if before else output
            if isinstance(x, tuple):
                x = x[0]
            values[label] = x[0].index_select(0, sample)
        return hook

    nodes = (
        (layer.self_attn.o_proj, "attention-projection", False),
        (layer.post_attention_layernorm, "post-attention-residual", True),
        (layer.post_attention_layernorm, "post-attention-norm", False),
        (layer.mlp.gate_proj, "mlp-gate", False),
        (layer.mlp.up_proj, "mlp-up", False),
        (layer.mlp.down_proj, "mlp-activation-product", True),
        (layer.mlp.down_proj, "mlp-down", False),
        (layer, "layer-output", False),
    )
    for module, label, before in nodes:
        hook = capture(label,before)
        hooks.append(module.register_forward_pre_hook(hook) if before else module.register_forward_hook(hook))
    try:
        model.model(input_ids=ids[None,:], use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    assert set(values) == {label for _,label,_ in nodes}
    return values


def run(work, data, root):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import cross_entropy
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    path = work / "mlp-shape-manifest.json"
    plan = read(path)
    corpus_file = data / "govreport-ppl-manifest.json"
    material = data / "govreport-tokens.u32"
    corpus = read(corpus_file)
    assert plan["source_sha256"] == digest(Path(__file__)) and plan["corpus_sha256"] == digest(corpus_file)
    assert corpus["inputs_sha256"] == digest(material)
    assert torch.cuda.get_device_name() == DEVICE and corpus["model"] == list(model_identity(root)[:2])
    model, _ = load_registered_model(root)
    source = np.fromfile(material, dtype="<u4")

    def read_losses(tape, count):
        torch.cuda.synchronize()
        start = perf_counter()
        h = model.model(input_ids=tape[:count][None,:], use_cache=False).last_hidden_state[0, :TILE]
        criterion = [cross_entropy(model.lm_head(z).float(), y, reduction="none")
                     for z,y in zip(h.split(VOCAB_BATCH),tape[1:TILE+1].split(VOCAB_BATCH),strict=True)]
        loss = torch.cat(criterion)
        torch.cuda.synchronize()
        return loss, (perf_counter() - start) * 1000

    cases = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION), mixed_precision():
        for n, doc in enumerate(plan["reports"]):
            start = doc["start"]
            tape = torch.from_numpy(source[start:start+doc["wide"]+1].astype(np.int64)).cuda()
            assert len(tape) == doc["wide"]+1
            points = sorted({doc["target"]-1, *np.linspace(0,TILE-1,64,dtype=int)})
            sample = torch.tensor(points,dtype=torch.long,device="cuda")
            early_a, early_b = (trace(model,tape[:width],sample) for width in (TILE,doc["wide"]))
            stages = {k: measure(early_a[k],early_b[k]) for k in early_a}
            first = next((k for k,v in stages.items() if v["max"]), None)
            native_short, _ = read_losses(tape,TILE)
            native_wide, _ = read_losses(tape,doc["wide"])
            if "original_target_loss_delta" in doc:
                at = doc["target"]-1
                assert abs(float((native_short[at]-native_wide[at]).abs())-doc["original_target_loss_delta"]) < 1e-6
            modes = MODES[n%len(MODES):]+MODES[:n%len(MODES)]
            result = {}
            for mode in modes:
                with chunks(model,mode):
                    short, short_ms = read_losses(tape,TILE)
                    wide, wide_ms = read_losses(tape,doc["wide"])
                assert torch.equal(short,native_short)
                result[mode] = {"internal_prefix": measure(short,wide), "change_from_original_wide": measure(native_wide,wide),
                                "short_ms":short_ms, "wide_ms":wide_ms}
            cases.append({"id": doc["id"], "first_change": first, "stages": stages, "modes": result})
            print(n,doc["group"],first,flush=True)
    write_json(work / "mlp-shape-reader.json", {"protocol": PROTOCOL, "manifest_sha256": digest(path),
               "source_sha256": plan["source_sha256"], "gpu": DEVICE, "torch": str(torch.__version__), "cases": cases})


def summary(work, output):
    manifest = work / "mlp-shape-manifest.json"
    data = work / "mlp-shape-reader.json"
    spec, receipt = map(read,(manifest,data))
    assert spec["source_sha256"] == receipt["source_sha256"] == digest(Path(__file__))
    assert receipt["manifest_sha256"] == digest(manifest) and receipt["gpu"] == DEVICE
    assert [r["id"] for r in receipt["cases"]] == [r["id"] for r in spec["reports"]]
    bygroup = {}
    for group in sorted({r["group"] for r in spec["reports"]}):
        rows = [r for item,r in zip(spec["reports"],receipt["cases"],strict=True) if item["group"] == group]
        profiles = {}
        for name in MODES:
            x = [r["modes"][name] for r in rows]
            profiles[name] = {
                "all_zero_prefix_cases":sum(r["internal_prefix"]["max"] == 0 for r in x),
                "max_prefix_nll_delta":max(r["internal_prefix"]["max"] for r in x),
                "max_native_wide_nll_delta":max(r["change_from_original_wide"]["max"] for r in x),
                "wide_p50_ms":float(np.median([r["wide_ms"] for r in x]))}
        bygroup[group] = {"cases":len(rows), "first_change":dict(Counter(str(r["first_change"]) for r in rows)),
                          "policies":profiles}
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": {p.stem:digest(p) for p in (manifest,data)},
                        "groups": bygroup})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase",required=True)
    for name, fields in (("freeze",("work","data","ragged","previous","aligned","trace")),
                         ("run",("work","data","root")), ("summary",("work","output"))):
        c = sub.add_parser(name)
        for f in fields:
            c.add_argument(f,type=Path)
    a = p.parse_args()
    functions = {"freeze":freeze, "run":run, "summary":summary}
    functions[a.phase](**{k:v for k,v in vars(a).items() if k != "phase"})
