#!/usr/bin/env python3
"""Evaluate a joint catalog-and-query reader on already frozen archive mentions."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from audit_kam_natural_data import digest
from eval_kam_revision_record_labels import run
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld12-fed-catalog-reader-v1"
LAYOUTS = ("ascending", "descending", "hashed")
ABSTAIN = "unresolved"
UNKNOWN = "unknown"


def order(profile, layout):
    if layout=="hashed":
        return sorted(profile,key=lambda c:sha256((PROTOCOL+c).encode()).digest())
    return sorted(profile,reverse=layout=="descending")


def freeze(work, resolution, encoding):
    manifest = resolution/"manifest.json"
    lock = read(manifest)
    blind = resolution/"blind-encoding.json"
    train = resolution/"fit-calibration-mentions.json"
    test = resolution/"test-queries.json"
    assert lock["blind_sha256"]==digest(blind)
    assert lock["calibration_mentions_sha256"]==digest(train)
    assert lock["splits"]["test"]["query_sha256"]==digest(test)
    model = read(encoding)["model_manifest_sha256"]
    profiles = read(blind)["profiles"]
    texts = {"calibration":{row["measure"] for row in read(train)["calibration"]},
             "test":{row["measure"] for row in read(test) if row["kind"] not in ("code","catalog-name")}}
    prompts, indexes = [], []
    for split, mentions in sorted(texts.items()):
        profile = profiles[split]
        limit = len(profile)+1
        for layout in LAYOUTS:
            codes = order(profile,layout)
            lookup = [UNKNOWN]+codes+[ABSTAIN]
            table = "\n".join(f"{i}. {profile[code]}" for i,code in enumerate(codes,1))
            for alias in sorted(mentions):
                query = (f"Choose the exact economic measure denoted by this expression: {alias!r}.\n"
                         "Treat differences in scope, units, or price basis as different measures. "
                         "Use only the catalog below.\n"
                         f"0. No match\n{table}\n{limit}. More than one plausible catalog measure\n"
                         "Reply with only the ID of the exact choice.")
                case = {"id":sha256((split+alias).encode()).hexdigest(),"view":split,
                        "policy":"catalog-direct","rendering":layout}
                prompts.append(case|{"allowed":list(range(len(lookup))),"text":query})
                indexes.append(case|{"mention":alias,"label_to_code":lookup})
    work.mkdir(parents=True,exist_ok=True)
    p, mapping = work/"revision-record-labels-inputs.json",work/"lookup.json"
    write_json(p,prompts)
    write_json(mapping,indexes)
    write_json(work/"revision-record-labels-manifest.json",{
        "protocol":PROTOCOL,"script_sha256":digest(Path(__file__)),
        "reader_sha256":digest(Path(__file__).with_name("eval_kam_revision_record_labels.py")),
        "parent_sha256":digest(manifest),"prompts_sha256":digest(p),"lookup_sha256":digest(mapping),
        "model_manifest_sha256":model,"rows":len(prompts),"model_sees_answer_values":False,
        "posthoc_baseline_after_embedding_result":True,
    })


def validate(work):
    manifest = work/"revision-record-labels-manifest.json"
    lock = read(manifest)
    assert lock["protocol"]==PROTOCOL and lock["script_sha256"]==digest(Path(__file__))
    assert lock["reader_sha256"]==digest(Path(__file__).with_name("eval_kam_revision_record_labels.py"))
    return manifest,lock


def score(work, resolution, output):
    roster,lock = validate(work)
    pred, mapping = work/"revision-record-labels-predictions.json",work/"lookup.json"
    legacy = resolution/"manifest.json"
    old = read(legacy)
    assert digest(legacy)==lock["parent_sha256"] and digest(mapping)==lock["lookup_sha256"]
    saved = read(pred)
    assert saved["manifest_sha256"]==digest(roster) and saved["checkpoint_program_sha256"]==lock["model_manifest_sha256"]
    inputs, gold = resolution/"test-queries.json",resolution/"test-gold.json"
    assert digest(inputs)==old["splits"]["test"]["query_sha256"] and digest(gold)==old["splits"]["test"]["gold_sha256"]
    cases = list(zip(read(inputs),read(gold),strict=True))
    cal = resolution/"fit-calibration-mentions.json"
    assert digest(cal)==old["calibration_mentions_sha256"]
    calibration = read(cal)["calibration"]
    lookup = {(r["id"],r["rendering"]):r for r in read(mapping)}
    post = defaultdict(dict)
    for r in saved["scores"]:
        m = lookup[r["id"],r["rendering"]]
        assert m["view"]==r["view"] and m["policy"]==r["policy"] and m["mention"] not in post[r["view"],r["rendering"]]
        post[r["view"],r["rendering"]][m["mention"]] = m["label_to_code"][r["label"]]
    results = {}
    for layout in LAYOUTS:
        out = {name:Counter() for name in ("alias","ambiguous-alias","unknown")}
        out_distinct = {kind:{} for kind in out}
        for q,a in cases:
            assert q["id"]==a["id"]
            kind = q["kind"]
            if kind not in out:
                continue
            labels = a["codes"]
            target = labels[0] if len(labels)==1 else (ABSTAIN if labels else UNKNOWN)
            result = post["test",layout][q["measure"]]
            out[kind]["n"] += 1
            out[kind]["exact"] += result==target
            out[kind]["rejected"] += result in (UNKNOWN,ABSTAIN)
            out_distinct[kind][q["measure"]] = result==target
        development = Counter()
        for case in calibration:
            codes = case["codes"]
            target = codes[0] if len(codes)==1 else (ABSTAIN if codes else UNKNOWN)
            tag = "known" if len(codes)==1 else target
            development[tag+"_total"] += 1
            development[tag+"_correct"] += post["calibration",layout][case["measure"]]==target
        results[layout] = {"weighted_by_address":out,"calibration_diagnostics":development,
                           "distinct_forms":{name:{"n":len(r),"exact":sum(r.values())}
                                             for name,r in out_distinct.items()}}
    write_json(output,{"protocol":PROTOCOL,"prediction_sha256":digest(pred),"freeze_sha256":digest(roster),
                       "gpu":saved["gpu"],"forward_seconds":sum(saved["batch_seconds"]),
                       "scoring_scope":"classification of supplied measure span; dated execution exact after correct resolution",
                       "posthoc_baseline":True,"results":results})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run","score"))
    parser.add_argument("work",type=Path)
    for name in ("resolution","encoding","model","output"):
        parser.add_argument(f"--{name}",type=Path)
    a = parser.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.resolution,a.encoding)
    elif a.phase=="run":
        assert digest(a.model/"model-sha256.txt")==validate(a.work)[1]["model_manifest_sha256"]
        run(a.work,a.model,16,validator=validate)
    else:
        score(a.work,a.resolution,a.output)
