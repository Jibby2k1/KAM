#!/usr/bin/env python3
"""Render untouched native MuSiQue candidate lists for held-out generation."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from audit_kam_natural_data import stable
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_candidate_free_deletion import DECODE_CAP, MARKER
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import display, literal, load_locked_tokenizer
from prepare_kam_musique_answerability import CLASSES, question_key

PROTOCOL = "kam-musique-native-open-generation-v1"
CALIBRATION = "kam-native-abstention-calibration-fixture-v1"
CALIBRATION_PER_DEPTH = 24
WIDTH = 8192
CHUNKS = ((0,60),(60,116),(116,176),(176,232))


def freeze_targets(archive, manifest, output):
    paper=read(manifest)
    split=paper["publisher_split"]
    assert split in ("dev","train") and digest(archive)==paper["archive_sha256"]
    required={r["id"] for r in paper["cases"]}
    hashes, gold = sha256(), {}
    with ZipFile(archive) as source, source.open(f"data/musique_full_v1.0_{split}.jsonl") as lines:
        for line in lines:
            hashes.update(line)
            row=json.loads(line)
            if row["answerable"] and row["id"] in required:
                assert row["id"] not in gold
                choices=list(dict.fromkeys([row["answer"],*row["answer_aliases"]]))
                assert choices and all(choice.strip() for choice in choices)
                gold[row["id"]]={"question_sha256":question_key(row["question"]),"answers":choices}
    assert hashes.hexdigest()==paper[f"{split}_member_sha256"] and set(gold)==required
    write_json(output,{"protocol":PROTOCOL,"publisher_manifest_sha256":digest(manifest),
        "member_sha256":hashes.hexdigest(),"answers":gold})


def prepare(root,work,gold,*,calibration=False):
    split="train" if calibration else "dev"
    native=work/"native-sufficiency-broad"/("fit" if calibration else "test")
    manifest, raw = native/"manifest.json", native/"native-pairs.json"
    panel,target = read(manifest),read(gold)
    fit=work/"answer-abstention-fit"/"manifest.json"
    fitting=read(fit)
    if not calibration:
        assert fitting["reference_sha256"]["native"]==digest(manifest)
    assert panel["publisher_split"]==split and panel["raw_cases_sha256"]==digest(raw)
    assert target["publisher_manifest_sha256"]==digest(manifest)
    assert panel[f"{split}_member_sha256"]==target["member_sha256"]
    tokenizer,lock=load_locked_tokenizer(root)
    assert panel["tokenizer_sha256"]==fitting["tokenizer_sha256"]==digest(lock)
    source={r["id"]:r for r in read(raw)["cases"]}
    all_cases=[source[r["id"]] for r in panel["cases"]]
    supports={doc_id for row in all_cases for doc_id in row["support_ids"]}
    pool={doc["id"]:doc for row in all_cases for status in CLASSES for doc in row[status]
          if doc["id"] not in supports}
    reference=panel["cases"]
    if calibration:
        fit_ids={r["id"] for r in fitting["cases"]}
        fit_family={r["family"] for r in fitting["cases"]}
        fit_support={doc_id for q in fit_ids for doc_id in source[q]["support_ids"]}
        source_gate=read(native.parent/"input-audit.json")
        exact_test=work/"candidate-free-deletion"/"manifest.json"
        native_test=native.parent/"test"/"manifest.json"
        assert source_gate["passed"] and source_gate["fit_manifest_sha256"]==digest(manifest)
        assert source_gate["test_manifest_sha256"]==fitting["reference_sha256"]["native"]==digest(native_test)
        assert fitting["reference_sha256"]["exact"]==digest(exact_test)
        forbidden={key:{r[key] for p in (native_test,exact_test) for r in read(p)["cases"]}
                   for key in ("id","family")}
        eligible=[r for r in reference if r["id"] not in fit_ids and r["family"] not in fit_family
                  and set(r["support_ids"]).isdisjoint(fit_support)
                  and all(r[key] not in denied for key,denied in forbidden.items())]
        reference=[]
        for depth in (2,3):
            ranked=sorted((r for r in eligible if r["depth"]==depth),key=lambda r:stable(CALIBRATION+r["id"]))
            assert len(ranked)>=CALIBRATION_PER_DEPTH
            reference.extend(ranked[:CALIBRATION_PER_DEPTH])
    for key in ("id","family"):
        assert {r[key] for r in fitting["cases"]}.isdisjoint(r[key] for r in reference)
    selected=[source[r["id"]] for r in reference]

    def encode(text):
        return tokenizer.encode(text,add_special_tokens=False)

    def excerpt(doc):
        text=display(doc)
        return tokenizer.decode(encode(text)[:panel["token_cap_per_native_passage"]])

    output, info = [], []
    for row,ref in zip(selected,reference,strict=True):
        assert (row["id"],row["family"],row["depth"])==(ref["id"],ref["family"],ref["depth"])
        assert all([doc["id"] for doc in row[status]]==ref["native_document_ids"][status] for status in CLASSES)
        answer=target["answers"][row["id"]]
        assert answer["question_sha256"]==question_key(row["question"])
        assert set(answer["answers"])<=set(row["support_checks"][-1]["literals"])
        filler=encode("Additional reference passages:\n\n")
        for doc_id in ref["supplemental_ids"]:
            text=display(pool[doc_id])
            assert not any(literal(term,text) for term in row["fill_terms"])
            filler+=encode(text+"\n\n")[:192]
        assert len(filler)>=WIDTH
        user=("Use only the Candidate passages to answer the question. Earlier reference passages can be ignored. "
              "Return the shortest exact answer with no explanation. If a required link is missing, write INSUFFICIENT.\n\n"
              +MARKER+"\n\nQuestion: "+row["question"])
        prompt=tokenizer.apply_chat_template([{"role":"user","content":user}],tokenize=False,add_generation_prompt=True)
        prefix,suffix=map(encode,prompt.split(MARKER))
        for status in CLASSES:
            sections=[(doc["id"],excerpt(doc)) for doc in row[status]]
            assert len(sections)==20
            if status=="present":
                assert all(any(doc_id==check["doc"] and literal(needle,text)
                               for doc_id,text in sections for needle in check["literals"])
                           for check in row["support_checks"])
            else:
                visible_ids={doc_id for doc_id,_ in sections}
                assert any(doc_id not in visible_ids for doc_id in ref["support_ids"])
            visible=encode("Candidate passages:\n\n"+"\n\n".join(text for _,text in sections))
            start=WIDTH-DECODE_CAP-len(visible)-len(prefix)-len(suffix)
            assert start>len(encode("Additional reference passages:\n\n"))
            ids=prefix+filler[:start]+visible+suffix
            assert len(ids)==WIDTH-DECODE_CAP
            output.append({"id":row["id"],"status":status,"ids":ids,"answers":answer["answers"]})
        assert output[-2]["ids"]!=output[-1]["ids"]
        info.append({key:ref[key] for key in ("id","family","depth","terminal_missing","shared_native_documents")})
    expected=2*CALIBRATION_PER_DEPTH if calibration else 116
    assert len(output)==2*expected and len(info)==expected and set(Counter(r["depth"] for r in info))=={2,3}
    out=work/("abstention-calibration" if calibration else "native-generation")
    out.mkdir(exist_ok=True)
    tokens=out/f"tokens-{WIDTH}.json"
    write_json(tokens,output)
    write_json(out/"manifest.json",{"protocol":CALIBRATION if calibration else PROTOCOL,"width":WIDTH,
        "decode_cap":DECODE_CAP,"chunks":((0,2*expected),) if calibration else CHUNKS,
        "fit_fixture_sha256":digest(fit),"native_manifest_sha256":digest(manifest),
        "tokenizer_sha256":digest(lock),"input_sha256":digest(tokens),"target_sha256":digest(gold),
        "publisher_member_sha256":target["member_sha256"],"cases":info})
    print(f"Passed disjoint native QA audit with {expected} questions and both original 20-passage sets.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    f=sub.add_parser("freeze-targets")
    for name in ("archive","manifest","output"):
        f.add_argument(name,type=Path)
    s=sub.add_parser("prepare")
    for name in ("root","work","gold"):
        s.add_argument(name,type=Path)
    s.add_argument("--calibration",action="store_true")
    a=p.parse_args()
    if a.mode=="freeze-targets":
        freeze_targets(a.archive,a.manifest,a.output)
    else:
        prepare(a.root,a.work,a.gold,calibration=a.calibration)
