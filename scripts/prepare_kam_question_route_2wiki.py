#!/usr/bin/env python3
"""Freeze a fresh 2Wiki question-only routing confirmation panel."""
import argparse
from collections import Counter
from pathlib import Path

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import ROLES, doc_keys, read
from prepare_kam_evidence_loss_transfer import encode, freeze
from prepare_kam_long_sparse import literal, load_locked_tokenizer
from prepare_kam_musique_lexical_challenge import visible
from prepare_kam_query_routing_fit import PROTOCOL, build_pair, template
from prepare_kam_route_position_training import training_span
from prepare_kam_route_query_specificity import match_questions

WIDTH = 8192
BLOCK = 64
RAW_PER_LINK = 24
MINIMUM_PER_LINK = 16


def prepare(root, work, source, history):
    tokenizer, tok = load_locked_tokenizer(root)
    train = work/"evidence-manifest.json"
    training_docs = work/"evidence-train-documents.json"
    parent = (work/"twowiki-manifest.json",work/"direct-route-holdout"/"twowiki-manifest.json")
    a,b=map(read,parent)
    assert (a["protocol"],a["source_sha256"])==(b["protocol"],b["source_sha256"])
    assert b["previous_fixture_sha256"]==digest(parent[0])
    reserved = a | {"fixture": {key:{"questions":[*a["fixture"][key]["questions"],*b["fixture"][key]["questions"]]}
                               for key in a["fixture"]}}
    out = work/"question-route-2wiki"
    out.mkdir(exist_ok=True)
    hold = out/"previous-fixtures.json"
    write_json(hold,reserved)
    freeze(source,history,train,training_docs,out,reserve_fixture=hold,per_cohort=RAW_PER_LINK)
    raw_path = out/"twowiki-raw.json"
    raw = read(raw_path)
    visible_by_link = Counter()
    for row in raw["cases"]:
        earlier, gold = [visible(tokenizer,row[k]) for k in ("earlier","gold")]
        if literal(row["anchor"],earlier) and literal(row["anchor"],gold) and any(literal(a,gold) for a in row["answers"]):
            visible_by_link[row["anchored_foil"]] += 1
    per_link = 2 * (min(visible_by_link[False],visible_by_link[True],RAW_PER_LINK)//2)
    eligibility = {"visible_by_link":visible_by_link,"per_link":per_link,"passed":per_link>=MINIMUM_PER_LINK}
    write_json(out/"query-eligibility.json",eligibility)
    print("Exact visible 2Wiki capacity",dict(visible_by_link),flush=True)
    if not eligibility["passed"]:
        return
    write_json(raw_path,raw | {"per_cohort":per_link})
    encode(root,out)
    path = out/"twowiki-manifest.json"
    meta = read(path)
    assert meta["previous_fixture_sha256"]==digest(hold) and meta["tokenizer_sha256"]==digest(tok)
    data = read(out/"twowiki-raw.json")
    details = {x["id"]: x for x in data["cases"]}
    f = out/f"twowiki-{WIDTH}.json"
    assert meta["fixture"][str(WIDTH)]["sha256"]==digest(f)
    pairs = read(f)
    cases, questions = [], []
    for i,row in enumerate(meta["fixture"][str(WIDTH)]["questions"]):
        q=details[row["id"]]
        samples=pairs[2*i:2*i+2]
        assert all(x["id"]==q["id"] for x in samples) and q["anchored_foil"]==row["anchored_foil"]
        span=training_span(tokenizer,q,samples,width=WIDTH,max_shift=192)
        start,stop=span["span"]
        tag=samples[0]["ids"][start:stop]
        targets=sorted({t//BLOCK-start//BLOCK for hits in span["mentions"] for t in hits})
        assert targets and tag==samples[1]["ids"][start:stop]
        paragraphs=[q[k] for k in ROLES]
        questions.append({"id":q["id"],"family":q["family"],"linked":q["anchored_foil"],"question":q["question"],
                          "anchor":q["anchor"],"documents":set().union(*(doc_keys(d) for d in paragraphs)),
                          "visible":[visible(tokenizer,d) for d in paragraphs],"tagged":tag,"offset":start%BLOCK,
                          "relative_targets":targets})
    matches=match_questions(questions,per_link=per_link)
    counts=Counter(first["linked"] for first,_ in matches)
    assert counts=={False:per_link//2,True:per_link//2}
    books_manifest=work/"transfer-manifest.json"
    prose=work/f"transfer-{WIDTH}.json"
    assert read(books_manifest)["fixture"][str(WIDTH)]["sha256"]==digest(prose)
    carriers=[{"id":q["id"],"tokens":q["windows"][0][:WIDTH]} for q in read(prose)["pg19"]]
    format_tokens=template(tokenizer)
    panels=[]
    for pair in matches:
        prompts,meta=build_pair(tokenizer,pair,carriers,WIDTH,((25,39),(61,75)),format_tokens,"twowiki")
        panels.append(prompts)
        cases.append(meta)
    output=out/"inputs.json"
    write_json(output,panels)
    write_json(out/"manifest.json",{"protocol":PROTOCOL,"split":"fresh-2wiki","source_sha256":digest(path),
        "corpus_sha256":digest(source),"native_holdout_sha256":digest(work/"question-route-fit"/"native-manifest.json"),
        "prior_fixtures_sha256":list(map(digest,parent)),"carrier_fixture_sha256":digest(books_manifest),
        "tokenizer_sha256":digest(tok),"input_sha256":digest(output),"pairs":cases,"width":WIDTH})
    print("Fresh 2Wiki pairs",len(cases),dict(counts),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","work","source","history"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    prepare(a.root,a.work,a.source,a.history)
