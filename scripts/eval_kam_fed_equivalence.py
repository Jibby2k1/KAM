#!/usr/bin/env python3
"""Compare direct catalog selection with mirrored semantic verification on a fresh archive."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from run_kam_fed_query_resolution import external, lexical, midpoints

PROTOCOL = "kam-ld12-fed-mention-equivalence-v1"
ORDERS = ("ascending","descending","shuffled")
POLICIES = ("catalog","equivalence")


def identity(text):
    return sha256(text.encode()).hexdigest()


def freeze(work, reference, registry, archive, archive_manifest):
    ref = reference/"manifest.json"
    lock = read(ref)
    test = read(registry)
    cal_profiles = read(reference/"blind-encoding.json")["profiles"]["test"]
    test_profiles = {code:names[0] for code,names in test["series"].items()}
    assert set(cal_profiles).isdisjoint(test_profiles)
    assert digest(archive)==read(archive_manifest)["candidate_inputs_sha256"]
    episodes = read(archive)
    assert {r["series"] for r in episodes} == set(test_profiles)
    counts = Counter(r["series"] for r in episodes)
    old = {}
    for row,gold in zip(external(reference,lock,"test","queries"),external(reference,lock,"test","gold"),strict=True):
        assert row["id"]==gold["id"]
        if row["kind"] in ("alias","unknown","ambiguous-alias"):
            old[row["measure"]] = gold["codes"]
    target = {name:[code] for code,aliases in test["series"].items() for name in aliases[1:]}
    target.update(test["ambiguous"])
    target.update({v:[] for v in test["unknown"]})
    assert set(old).isdisjoint(target)

    cases, truth = [], {}
    for phase,texts,profiles in (("calibration",old,cal_profiles),("test",target,test_profiles)):
        for text,code in sorted(texts.items()):
            alias_id = identity(phase+":"+text)
            truth[alias_id] = {"phase":phase,"codes":code,"test_addresses":counts[code[0]] if phase=="test" and len(code)==1 else 0}
            shortlist = sorted(profiles,key=lambda c:(-lexical(text,profiles[c]),identity(c)))[:2]
            for candidate in shortlist:
                for variant in (0,1):
                    yes,no = (1,2) if not variant else (2,1)
                    message = (f"Requested variable: {text!r}\nCatalog variable: {profiles[candidate]!r}\n"
                               "Does the request unambiguously identify this exact catalog variable? "
                               "Check each stated qualifier, including population, sector, price basis, tax treatment, "
                               "and which components are included. Nearby concepts and unspecified choices are different.\n"
                               f"{yes}. Exact equivalent\n{no}. Different or insufficiently specified\nReply with the ID only.")
                    cases.append({"id":alias_id,"phase":phase,"method":"equivalence","code":candidate,
                                  "rendering":str(variant),"labels":[yes,no],"text":message})
            for layout in ORDERS:
                codes = sorted(profiles,reverse=(layout=="descending"))
                if layout=="shuffled":
                    codes.sort(key=lambda v:identity(PROTOCOL+v))
                table = "\n".join(f"{j}. {profiles[v]}" for j,v in enumerate(codes,1))
                final = len(codes)+1
                message = (f"Choose the exact economic measure denoted by this expression: {text!r}.\n"
                           "Treat differences in scope, units, or price basis as different measures. "
                           f"Use only the catalog below.\n0. No match\n{table}\n{final}. More than one plausible catalog measure\n"
                           "Reply with only the ID of the exact choice.")
                cases.append({"id":alias_id,"phase":phase,"method":"catalog","rendering":layout,
                              "labels":list(range(final+1)),"lookup":["unknown",*codes,"ambiguous"],"text":message})
    work.mkdir(parents=True,exist_ok=True)
    inputs, labels = work/"requests.json",work/"answer-key.json"
    write_json(inputs,cases)
    write_json(labels,truth)
    model_pin = read(reference/"frozen-measure-encoding.json")["model_manifest_sha256"]
    write_json(work/"manifest.json",{"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),
                                    "calibration_parent_sha256":digest(ref),"test_registry_sha256":digest(registry),
                                    "test_archive_manifest_sha256":digest(archive_manifest),"label_sha256":digest(labels),
                                    "requests_sha256":digest(inputs),"calibration_forms":len(old),"test_forms":len(target),
                                    "test_addresses":len(episodes),"primary":"retained known aliases at 10% unknown allowance",
                                    "calibration_unknown_cap":.10,"calibration_ambiguous_false_accept_cap":.25,
                                    "model_manifest_sha256":model_pin,"payloads_excluded_from_gpu":True})


def validate(work):
    p = work/"manifest.json"
    lock = read(p)
    assert lock["protocol"]==PROTOCOL and lock["source_sha256"]==digest(Path(__file__))
    assert lock["requests_sha256"]==digest(work/"requests.json")
    return p,lock


def run(work, model_root, batch):
    import torch

    from eval_kam_pretrained import next_logits,pad
    from kam_adapter_preservation import load_registered_model
    from kam_pretrained_adapters import AdapterStack

    p,lock = validate(work)
    assert digest(model_root/"model-sha256.txt")==lock["model_manifest_sha256"]
    model,tokenizer = load_registered_model(model_root)
    stack = AdapterStack(model,"pretrained")
    rows = read(work/"requests.json")
    upper = max(max(r["labels"]) for r in rows)
    digits = [tokenizer.encode(str(i),add_special_tokens=False) for i in range(upper+1)]
    assert all(len(chars)==1 for chars in digits)
    assert len({c[0] for c in digits})==len(digits)
    vocab = torch.tensor([x[0] for x in digits],device="cuda")
    projection = model.lm_head.weight.index_select(0,vocab).contiguous()
    render = [tokenizer.apply_chat_template([{"role":"user","content":r["text"]}],tokenize=False,
                                            add_generation_prompt=True) for r in rows]
    tokens = tokenizer(render,add_special_tokens=False)["input_ids"]
    assert max(map(len,tokens)) <= 512
    values, elapsed = {}, {}
    for method in POLICIES:
        order = sorted((i for i,r in enumerate(rows) if r["method"]==method),key=lambda i:(len(tokens[i]),i))
        times = []
        for s in range(0,len(order),batch):
            group = order[s:s+batch]
            x, mask = pad([tokens[i] for i in group],tokenizer.pad_token_id)
            torch.cuda.synchronize()
            start = perf_counter()
            z,_ = next_logits(model,stack,x,mask,projection=projection)
            logits = z.float().cpu().numpy()
            torch.cuda.synchronize()
            times.append(perf_counter()-start)
            for i,a in zip(group,logits,strict=True):
                options = rows[i]["labels"]
                values[str(i)] = a[options].tolist()
        elapsed[method] = {"forward_seconds":sum(times),"presentations":len(order),
                           "input_tokens":sum(len(tokens[i]) for i in order)}
    write_json(work/"logits.json",{"protocol":PROTOCOL,"manifest_sha256":digest(p),
                                  "gpu":torch.cuda.get_device_name(),"timing":elapsed,
                                  "indexed_logits":values,"answer_key_loaded":False})


def read_predictions(work):
    p,lock = validate(work)
    f = work/"logits.json"
    x = read(f)
    assert x["manifest_sha256"]==digest(p) and not x["answer_key_loaded"]
    pairs, direct = {},{}
    for i,item in enumerate(read(work/"requests.json")):
        case = item["id"]
        z = np.array(x["indexed_logits"][str(i)])
        assert np.isfinite(z).all() and len(z)==len(item["labels"])
        if item["method"]=="equivalence":
            pairs.setdefault(case,{}).setdefault(item["code"],{})[item["rendering"]] = float(z[0]-z[1])
        else:
            direct.setdefault(case,{})[item["rendering"]] = item["lookup"][int(z.argmax())]
    assert pairs.keys()==direct.keys()
    paired = {}
    for case,options in pairs.items():
        paired[case] = {}
        for code,span in options.items():
            assert set(span)=={"0","1"}
            paired[case][code] = (span["0"]+span["1"])/2
    return lock, x, paired,direct


def assess(work, output):
    lock,x,pairs,direct = read_predictions(work)
    f = work/"answer-key.json"
    assert digest(f)==lock["label_sha256"]
    labels = read(f)
    assert labels.keys()==pairs.keys()
    calibration = {k:v["codes"] for k,v in labels.items() if v["phase"]=="calibration"}
    tests = {k:v for k,v in labels.items() if v["phase"]=="test"}
    assert len(calibration)==lock["calibration_forms"] and len(tests)==lock["test_forms"]

    def selected(k,t):
        return tuple(c for c,score in pairs[k].items() if score>=t)

    def summary(scored, invocations):
        metrics = {kind:Counter() for kind in ("known","unknown","ambiguous")}
        for key,info in invocations.items():
            code = info["codes"]
            kind = "known" if len(code)==1 else ("ambiguous" if code else "unknown")
            q = scored[key]
            m = metrics[kind]
            m["forms"] += 1
            m["accepted_one"] += len(q)==1
            m["at_least_one_proposal"] += bool(q)
            m["exact_known"] += len(code)==1 and sorted(q)==code
            if len(code)==1:
                m["paired_records_count"] += info["test_addresses"]
                m["paired_records_exact"] += info["test_addresses"]*(sorted(q)==code)
        return metrics
    panel = {k:{"codes":v,"test_addresses":0} for k,v in calibration.items()}
    grid = midpoints([p for k in panel for p in pairs[k].values()])
    chosen = None
    objective = None
    for t in grid:
        metrics = summary({k:selected(k,t) for k in panel},panel)
        a,b,c = (metrics[x] for x in ("known","unknown","ambiguous"))
        if (b["at_least_one_proposal"] > lock["calibration_unknown_cap"]*b["forms"]
            or c["accepted_one"] > lock["calibration_ambiguous_false_accept_cap"]*c["forms"]):
            continue
        ranking = (a["exact_known"],-b["at_least_one_proposal"],-c["accepted_one"],float(t))
        if objective is None or ranking>objective:
            chosen,objective = float(t),ranking
    assert chosen is not None
    cal = summary({k:selected(k,chosen) for k in panel},panel)
    verification = summary({k:selected(k,chosen) for k in tests},tests)
    explain = {}
    for layout in ORDERS:
        selection = {k:(result[layout],) if result[layout] not in ("unknown","ambiguous") else ()
                     for k,result in direct.items() if k in tests}
        explain[layout] = summary(selection,tests)
    old,test = {},{}
    for mode,panel_rows,output_dict in (("cal",panel,old),("test",tests,test)):
        for k,v in panel_rows.items():
            if len(v["codes"])==1:
                output_dict[k] = v["codes"][0] in pairs[k]
    assert old and test
    write_json(output,{"protocol":PROTOCOL,"manifest_sha256":digest(work/"manifest.json"),
                       "prediction_sha256":digest(work/"logits.json"),"gpu":x["gpu"],"timing":x["timing"],
                       "calibration_selected_margin":chosen,"calibration":cal,"verification":verification,
                       "direct_catalog":explain,"lexical_shortlist_recall":{
                           "calibration_unique":[sum(old.values()),len(old)],"test_unique":[sum(test.values()),len(test)]},
                       "same_archive_lookup_after_exact_series_resolution":True,
                       "note":"archive-weighted outcomes repeat independently authored wording across known addresses"})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run","score"))
    parser.add_argument("work",type=Path)
    for name in ("reference","registry","archive","archive_manifest","model","output"):
        parser.add_argument("--"+name.replace("_","-"),type=Path)
    a=parser.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.reference,a.registry,a.archive,a.archive_manifest)
    elif a.phase=="run":
        run(a.work,a.model,32)
    else:
        assess(a.work,a.output)
