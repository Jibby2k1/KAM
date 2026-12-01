#!/usr/bin/env python3
"""Score locked fixed-width MuSiQue placements with untouched Llama and strict Flash."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_native_flash_placement import BLOCK, PLACEMENTS, PROTOCOL, ROOT, WIDTH

REPLAY_SEED = 947839


def validate(work):
    fixture = work/"manifest.json"
    manifest, inputs = read(fixture), read(work/"inputs.json")
    assert manifest["protocol"] == PROTOCOL and manifest["width"] == WIDTH
    assert manifest["feasibility_passed"]
    assert all(digest(ROOT/name) == value for name,value in manifest["sources"].items())
    assert manifest["inputs_sha256"] == digest(work/"inputs.json")
    questions = manifest["questions"]
    assert set(inputs) == set(PLACEMENTS)
    assert len({q["id"] for q in questions}) == len({q["family"] for q in questions}) == len(questions)
    expected = [(q["id"],q["family"],i) for q in questions for i in (0,1)]
    for placement, rows in inputs.items():
        assert len(rows) == 2*len(questions)
        assert [(row["id"],row["family"],row["expected"]) for row in rows] == expected
        lo,hi = PLACEMENTS[placement]
        assert all(lo*BLOCK <= q["evidence_sites"][placement][0] <= hi*BLOCK for q in questions)
    for index, case in enumerate(questions):
        for expected in (0,1):
            identities, evidence, context = [],[],[]
            for name, rows in inputs.items():
                row = rows[2*index+expected]["ids"]
                assert len(row) == WIDTH
                begin,end = case["evidence_sites"][name]
                identities.append(Counter(row))
                evidence.append(row[begin:end])
                context.append(row[:begin]+row[end:])
            assert all(a == identities[0] for a in identities[1:])
            assert all(a == evidence[0] for a in evidence[1:])
            assert all(a == context[0] for a in context[1:])
    return manifest,inputs


def signed_margins(view):
    expected = np.asarray([r["expected"] for r in view],dtype=int).reshape(-1,2)
    values = np.asarray([r["margin"] for r in view],dtype=float).reshape(-1,2)
    assert np.isfinite(values).all() and np.all(expected == [0,1])
    return values*(2*expected-1)


def scores(view):
    margin = signed_margins(view)
    return {"strict_mirrored": (margin > 0).all(axis=1), "pooled_order": margin.mean(axis=1)>0,
            "signed_margin": margin.mean(axis=1), "forced_binary_nll": np.logaddexp(0.,-margin).mean(axis=1),
            "individual_accuracy": (margin > 0).mean(axis=1)}


def paired(x):
    rng = np.random.default_rng(REPLAY_SEED)
    draws = rng.integers(len(x),size=(10000,len(x)))
    return {"delta": float(x.mean()), "paired95": np.quantile(x[draws].mean(axis=1),[.025,.975]).tolist()}


def panel_summary(orders, questions, minimum):
    outcomes = {name: scores(items) for name,items in orders.items()}
    linked = np.asarray([r["anchored_foil"] for r in questions])
    matrices = {}
    for group, pick in (("all",np.ones(len(questions),dtype=bool)),("linked",linked),("unlinked",~linked)):
        if not pick.any():
            continue
        matrices[group] = {"cases":int(pick.sum()),
            "by_placement": {pos: {k:float(v[pick].mean()) for k,v in vals.items()} for pos,vals in outcomes.items()},
            "versus_middle": {pos: {k:paired(v[pick]-outcomes["middle"][k][pick])
                                    for k,v in vals.items() if k != "strict_mirrored" and k != "pooled_order"}
                              for pos,vals in outcomes.items() if pos != "middle"}}
        for pos in ("far","near"):
            for key in ("strict_mirrored","pooled_order"):
                matrices[group]["versus_middle"][pos][key] = paired(
                    outcomes[pos][key][pick].astype(float)-outcomes["middle"][key][pick].astype(float))
    primary = [matrices["all"]["versus_middle"][pos]["strict_mirrored"] for pos in ("near","far")]
    passed = all(r["delta"] >= minimum and r["paired95"][0] > 0 for r in primary)
    return matrices,passed


def evaluate(root, work, placement):
    import torch
    from torch.nn.functional import linear
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    p, inputs = validate(work)
    assert torch.cuda.get_device_name() == "NVIDIA L4"
    model_id,revision,_ = model_identity(root)
    assert (model_id,revision) == (p["llama_model"],p["llama_revision"])
    assert digest(root/"model"/"tokenizer.json") == p["tokenizer_sha256"]
    model, tokenizer = load_registered_model(root)
    labels = [tokenizer.encode(c,add_special_tokens=False) for c in ("A","B")]
    assert all(len(i)==1 for i in labels) and labels[0] != labels[1] and model.lm_head.bias is None
    projection = model.lm_head.weight.index_select(0,torch.tensor([i[0] for i in labels],device="cuda"))
    rows = inputs[placement]
    output = []
    torch.cuda.synchronize()
    start = perf_counter()
    with torch.inference_mode(), mixed_precision(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        position = torch.arange(WIDTH,device="cuda").expand(2,-1)
        for i in range(0,len(rows),2):
            pair = rows[i:i+2]
            ids = torch.tensor([o["ids"] for o in pair],device="cuda")
            result = model.model(input_ids=ids,position_ids=position,use_cache=False)
            logits = linear(result.last_hidden_state[:,-1],projection).float()
            for item, (a,b) in zip(pair,logits.tolist(),strict=True):
                margin = b-a
                output.append({k:item[k] for k in ("id","family","expected")} | {"margin":margin})
    torch.cuda.synchronize()
    write_json(work/f"ld-native-flash-{placement}.json", {
        "protocol":PROTOCOL,"placement":placement,"manifest_sha256":digest(work/"manifest.json"),
        "runner_sha256":digest(Path(__file__)),
        "model":model_id,"revision":revision,"gpu":torch.cuda.get_device_name(),"torch":torch.__version__,
        "backend":"forced FLASH_ATTENTION in native Llama SDPA; no adapters, no cache",
        "elapsed_prefill_seconds":perf_counter()-start,"results":output,
    })


def summarize(work,output,archive):
    manifest = work/"manifest.json"
    p = read(manifest)
    assert p["protocol"] == PROTOCOL and p["feasibility_passed"]
    signed,orders,bodies,clock,hardware = {},{},{},{},set()
    expect = [(r["id"],r["family"],i) for r in p["questions"] for i in (0,1)]
    for pos in PLACEMENTS:
        file = work/f"ld-native-flash-{pos}.json"
        result = read(file)
        assert (result["protocol"],result["manifest_sha256"],result["placement"]) == (PROTOCOL,digest(manifest),pos)
        assert (result["model"],result["revision"]) == (p["llama_model"],p["llama_revision"])
        assert result["runner_sha256"] == digest(Path(__file__))
        assert [(r["id"],r["family"],r["expected"]) for r in result["results"]] == expect
        hardware.add((result["gpu"],result["torch"],result["backend"]))
        orders[pos],bodies[file.stem],signed[file.stem] = result["results"],file.read_text(),digest(file)
        clock[pos] = result["elapsed_prefill_seconds"]
    assert len(hardware) == 1
    matrix,passed = panel_summary(orders,p["questions"],p["primary_minimum_accuracy_delta"])
    write_json(output,{"protocol":PROTOCOL+"-summary","manifest_sha256":digest(manifest),"raw_sha256":signed,
                       "primary_passed":passed,"results":matrix,"timing_seconds":clock,
                       "hardware":next(iter(hardware))})
    archive.write_bytes(gzip.compress((json.dumps(bodies,separators=(",",":"),sort_keys=True)+"\n").encode(),mtime=0))


def fixture():
    family = [{"anchored_foil": i%2 == 0} for i in range(48)]
    good = [{"expected":o,"margin": signed} for _ in family for o,signed in ((0,-1.),(1,1.))]
    tied = [r | {"margin":0.} for r in good]
    _, positive = panel_summary({"near":good,"middle":tied,"far":good},family,.05)
    _, negative = panel_summary({"near":good,"middle":tied,"far":tied},family,.05)
    assert positive and not negative
    assert scores(tied)["strict_mirrored"].sum() == scores(tied)["pooled_order"].sum() == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("fixture","validate","score","summary"))
    parser.add_argument("work",type=Path)
    parser.add_argument("--root",type=Path)
    parser.add_argument("--placement",choices=PLACEMENTS)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--archive",type=Path)
    args = parser.parse_args()
    if args.phase == "fixture":
        fixture()
    elif args.phase == "validate":
        validate(args.work)
    elif args.phase == "score":
        evaluate(args.root,args.work,args.placement)
    else:
        summarize(args.work,args.output,args.archive)
