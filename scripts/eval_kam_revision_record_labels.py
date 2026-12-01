#!/usr/bin/env python3
"""Separate record selection from decimal generation on archival development views."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from audit_kam_natural_data import digest
from eval_kam_revision_update_reader import identity, POLICIES, VIEWS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-revision-record-id-dev-v1"
RENDERINGS = ("hashed", "reversed-labels")


def freeze(work, previous):
    old, lock = identity(previous)
    original = previous/"revision-reader-dev-inputs.json"
    assert lock["development_only"] and digest(original) == lock["frozen_prompts_sha256"]
    views = reparse(read(original))
    staged = []
    for cid, cases in views.items():
        assert len(cases) == lock["presentations"]//lock["pairs"] == 7
        for (policy, view), lines, suffix in cases:
            question = suffix.splitlines()[0]
            assert question.endswith(" Give the number.")
            question = question.removesuffix(" Give the number.")
            records = sorted(lines, key=lambda line: sha256(f"{PROTOCOL}:{cid}:{line}".encode()).digest())
            indexed = {line:i+1 for i,line in enumerate(records)}
            assert len(indexed) == len(lines)
            for rendering in RENDERINGS:
                if not lines and rendering != RENDERINGS[0]:
                    continue
                numbered = [(indexed[line] if rendering==RENDERINGS[0] else len(records)+1-indexed[line], line)
                            for line in lines]
                table = "\n".join(f"{i} | {line}" for i,line in numbered)
                prompt = ("Available archive records\nID | Country | Observation month | Publication date | Value\n"
                          f"{table}\n\n{question}\nReply only with the ID of the matching record. "
                          "Reply 0 when there is no matching record.")
                staged.append({"id":cid,"policy":policy,"view":view,"rendering":rendering,"text":prompt,
                               "allowed":list(range(len(records)+1))})
    work.mkdir(parents=True,exist_ok=True)
    prompts = work/"revision-record-labels-inputs.json"
    write_json(prompts,staged)
    write_json(work/"revision-record-labels-manifest.json", {
        "protocol":PROTOCOL,"script_sha256":digest(Path(__file__)),"parent_manifest_sha256":digest(old),
        "prompts_sha256":digest(prompts),
        "oracle_sha256":lock["sealed_oracle_sha256"],"pairs":lock["pairs"],"rows":len(staged),
        "development_only":True,
    })


def reparse(rows):
    cases = {}
    for row in rows:
        header, suffix = row["text"].rsplit("\n\n",1)
        lines = header.splitlines()[2:]
        assert len(lines) == row["record_count"]
        cases.setdefault(row["id"],[]).append(((row["policy"],row["view"]),lines,suffix))
    return cases


def validate(work):
    mark = work/"revision-record-labels-manifest.json"
    permit = read(mark)
    assert permit["protocol"] == PROTOCOL and permit["script_sha256"] == digest(Path(__file__))
    return mark, permit


def run(work, model_root, batch, *, validator=validate):
    import torch
    from eval_kam_pretrained import next_logits, pad
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import AdapterStack

    manifest, lock = validator(work)
    inp = work/"revision-record-labels-inputs.json"
    assert digest(inp)==lock["prompts_sha256"]
    cases = read(inp)
    model, tokenizer = load_registered_model(model_root)
    stack = AdapterStack(model,"pretrained")
    largest = max(max(r["allowed"]) for r in cases)
    ids = [tokenizer.encode(str(j),add_special_tokens=False) for j in range(largest+1)]
    assert all(len(tokens)==1 for tokens in ids) and len({d[0] for d in ids})==len(ids)
    columns = torch.tensor([r[0] for r in ids],device="cuda",dtype=torch.long)
    projection = model.lm_head.weight.index_select(0,columns).contiguous()
    strings = [tokenizer.apply_chat_template([{"role":"user","content":r["text"]}],tokenize=False,
                                              add_generation_prompt=True) for r in cases]
    tokens = tokenizer(strings,add_special_tokens=False)["input_ids"]
    assert max(map(len,tokens)) <= 4096
    order = sorted(range(len(tokens)),key=lambda j:(len(tokens[j]),j))
    result, elapsed = [], []
    for start in range(0,len(order),batch):
        indices = order[start:start+batch]
        x, mask = pad([tokens[j] for j in indices],tokenizer.pad_token_id)
        allowed = torch.tensor([[j in cases[i]["allowed"] for j in range(largest+1)] for i in indices],
                               device="cuda",dtype=torch.bool)
        torch.cuda.synchronize()
        t = perf_counter()
        z,_ = next_logits(model,stack,x,mask,projection=projection)
        chosen = z.masked_fill(~allowed,-torch.inf).argmax(-1).tolist()
        torch.cuda.synchronize()
        elapsed.append(perf_counter()-t)
        for idx, label in zip(indices,chosen,strict=True):
            assert label in cases[idx]["allowed"]
            fields = {key:cases[idx][key] for key in ("id","view","policy","rendering")}
            result.append(fields|{"label":label,"tokens":len(tokens[idx])})
        if (start//batch)%10==0:
            print(start+len(indices),len(cases),flush=True)
    write_json(work/"revision-record-labels-predictions.json", {
        "protocol":lock["protocol"],"manifest_sha256":digest(manifest),"gpu":torch.cuda.get_device_name(),
        "model":model_identity(model_root)[:2],"checkpoint_program_sha256":digest(model_root/"model-sha256.txt"),
        "scores":result,"batch_seconds":elapsed,
    })


def summarize(work, oracle, output):
    manifest, spec = validate(work)
    prediction_file = work/"revision-record-labels-predictions.json"
    result = read(prediction_file)
    assert result["manifest_sha256"] == digest(manifest) and len(result["scores"]) == spec["rows"]
    assert digest(oracle)==spec["oracle_sha256"]
    gold = {r["id"]:r["answers"] for r in read(oracle)}
    inputs = work/"revision-record-labels-inputs.json"
    assert digest(inputs) == spec["prompts_sha256"]
    seen = {(r["id"],r["policy"],r["view"],r["rendering"]):r for r in read(inputs)}
    fits, group = {}, {}
    for row in result["scores"]:
        key = tuple(row[k] for k in ("id","policy","view","rendering"))
        case, policy, view, format_ = key
        label = row["label"]
        assert key not in fits and label in seen[key]["allowed"]
        country, year, month = case.rsplit("-",3)[1:]
        eligible, visible = [], {}
        for line in seen[key]["text"].split("\n\n",1)[0].splitlines()[2:]:
            tag, c, obs, pub, raw_decimal = line.split(" | ")
            record, value = int(tag), Decimal(raw_decimal)
            visible[record] = value
            if c == country and obs == f"{year}-{month}":
                eligible.append((pub, record, value))
        hit = False
        if view != "shared":
            assert eligible and max(eligible)[2] == Decimal(gold[case][view])
            hit = label in visible and visible[label] == Decimal(gold[case][view])
        exact_record = label == (max(eligible)[1] if eligible else 0)
        fits[key] = (hit, exact_record, label==0)
    for policy in POLICIES:
        for format_ in RENDERINGS:
            measured = Counter()
            if policy=="suffix-only":
                if format_ == RENDERINGS[0]:
                    measured["abstained_views"] = sum(fits[c,policy,"shared",format_][2] for c in gold)
                else:
                    continue
            else:
                for c in gold:
                    rows = [fits[c,policy,v,format_] for v in VIEWS]
                    for v,(hit,exact,abstention) in zip(VIEWS,rows,strict=True):
                        measured[f"{v}_value"] += hit
                        measured[f"{v}_record"] += exact
                        measured[f"{v}_abstention"] += abstention
                    measured["paired_record_correct"] += rows[0][1] and rows[1][1]
                    measured["paired_value_correct"] += rows[0][0] and rows[1][0]
                    measured["all_three_records_correct"] += all(r[1] for r in rows)
            group[f"{policy}:{format_}"] = dict(measured)
    write_json(output, {
        "protocol":PROTOCOL,"manifest_sha256":digest(manifest),"private_predictions_sha256":digest(prediction_file),
        "cases":len(gold),"groups":group,"device":result["gpu"],"model":result["model"],
        "max_input_tokens":max(x["tokens"] for x in result["scores"]),"development_only":True,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("freeze","run","summary"))
    ap.add_argument("work",type=Path)
    for key in ("previous","model","oracle","output"):
        ap.add_argument(f"--{key}",type=Path)
    ap.add_argument("--batch",type=int,default=32)
    a = ap.parse_args()
    if a.phase == "freeze":
        freeze(a.work,a.previous)
    elif a.phase == "run":
        run(a.work,a.model,a.batch)
    else:
        summarize(a.work,a.oracle,a.output)
