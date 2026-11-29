#!/usr/bin/env python3
"""Train and score a matched question-only route objective."""
import argparse
from pathlib import Path

import torch

from audit_kam_natural_data import stable

from eval_kam_long_sparse import language_score, retrieval_score
from eval_kam_pretrained import next_logits
from eval_kam_route_content_crossover import CrossoverAttention
from kam_adapter_preservation import digest
from kam_direct_route_supervision import LAYERS, RUNS, load_updated, train
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_query_window_flash import WindowAttention
from prepare_kam_evidence_loss import read
from prepare_kam_query_routing_fit import CUES, PROTOCOL


def score_routes(model, stack, projection, attention, spec, panels):
    output = {tag: [] for tag,_,_ in CUES}
    for pair, items in zip(spec["pairs"],panels,strict=True):
        for name, orientation, query in CUES:
            row = items[name]
            assert row["id"] == pair["id"]
            assert stable(row["question"]) == pair["question_sha256"][query]
            tokens = torch.tensor([row["ids"]],device="cuda")
            assert tokens.shape == (1,8192)
            attention.targets = [torch.tensor(t,device="cuda") for t in pair["block_targets"][orientation]]
            attention.hits = {}
            next_logits(model,stack,tokens,torch.ones_like(tokens,dtype=torch.bool),projection=projection)
            assert set(attention.hits)==set(LAYERS)
            output[name].append({"id":pair["id"],"hits":attention.hits})
    return output


@torch.inference_mode()
def evaluate(root,source,work,index):
    name, settings, checkpoint, model, stack, projection, attention = load_updated(
        root, source, work, index, CrossoverAttention, position_train=True, question_route=True)
    folder = work / "question-route-fit"
    fixture, raw = folder/"native-manifest.json", folder/"native-inputs.json"
    spec, panels = map(read,(fixture,raw))
    assert spec["protocol"]==PROTOCOL and spec["input_sha256"]==digest(raw)
    assert spec["source_sha256"]==digest(work/"musique-route-transfer"/"manifest.json")
    transfer = work/"transfer-manifest.json"
    fresh = work/"replication-manifest.json"
    native = work/"musique-lexical-challenge-train-v2"/"manifest.json"
    assert spec["carrier_fixture_sha256"]==digest(transfer)
    fresh_input = work/"replication-inputs.json"
    assert read(fresh)["input_sha256"]==digest(fresh_input)
    with attention.installed():
        attention.mode = "protected"
        routes = score_routes(model,stack,projection,attention,spec,panels)
    # Accuracy and perplexity use the uninstrumented protected and Flash readers.
    plain = WindowAttention(model)
    outcomes = {}
    with plain.installed():
        for width in (4096,8192):
            prose_path = work/f"transfer-{width}.json"
            native_path = native.with_name(f"challenge-{width}.json")
            assert read(transfer)["fixture"][str(width)]["sha256"] == digest(prose_path)
            assert read(native)["fixture"][str(width)]["sha256"] == digest(native_path)
            prose = read(prose_path)
            selection = {"musique":read(native_path)["original"]}
            if width==8192:
                selection["hotpot"] = read(fresh_input)
            outcomes[str(width)] = {}
            for policy in ("protected","flash"):
                plain.mode = policy
                outcomes[str(width)][policy] = {"pg19":language_score(model,stack,prose,context=width)} | {
                    label:retrieval_score(model,stack,projection,{"retrieval":panel},context=width)
                    for label,panel in selection.items()}
    write_json(work/f"question-route-eval-{name}.json",settings | {"protocol":PROTOCOL,
        "checkpoint_sha256":checkpoint,"fixture_sha256":digest(fixture),
        "quality_fixtures":{p.name:digest(p) for p in (transfer,fresh,native)},
        "route_outcomes":routes,"quality_outcomes":outcomes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","work"):
        parser.add_argument(key,type=Path)
    parser.add_argument("mode",choices=("pilot","train","evaluate"))
    parser.add_argument("index",type=int,choices=range(len(RUNS)))
    a = parser.parse_args()
    assert torch.cuda.get_device_name()==GPU
    if a.mode=="evaluate":
        evaluate(a.root,a.source,a.work,a.index)
    else:
        assert a.mode!="pilot" or a.index<2
        train(a.root,a.source,a.work,a.index,a.mode=="pilot",position_train=True,question_route=True)
