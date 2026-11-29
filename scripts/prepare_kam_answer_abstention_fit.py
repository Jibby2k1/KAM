#!/usr/bin/env python3
"""Freeze answer and abstention targets on the disjoint exact-support training pairs."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
from zipfile import ZipFile

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_candidate_free_deletion import DECODE_CAP, MARKER, WIDTHS
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import display, load_locked_tokenizer
from prepare_kam_musique_answerability import PASSAGE_TOKENS, question_key
from prepare_kam_musique_oracle_answerability import LABELS

PROTOCOL = "kam-answer-abstention-fit-v1"
LAYOUTS = {f"{width}-{placement}":width for width in WIDTHS for placement in ("early","late")}
OBJECTIVES = ("control", "answer_only", "answer_and_abstention")
AUX_WEIGHT = .25
PARENT_LAYOUT = "8192-late"


def publisher_answers(archive, entry, reference, selected):
    state, result = sha256(), {}
    with ZipFile(archive) as source, source.open(f"data/musique_full_v1.0_{entry}.jsonl") as stream:
        for line in stream:
            state.update(line)
            row = json.loads(line)
            if row["answerable"] and row["id"] in selected:
                assert row["id"] not in result
                result[row["id"]] = (question_key(row["question"]), row["answer"])
    assert state.hexdigest()==reference and set(result)==selected
    return result


def pair_inputs(tokenizer, source, case, positive, negative, answer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def frame(text):
        rendered = tokenizer.apply_chat_template([{"role":"user","content":text}],
                                                 tokenize=False, add_generation_prompt=True)
        return tuple(map(encode,rendered.split(MARKER)))

    question = source["question"]
    old_prefix, old_suffix = frame(
        "Use only the passages below. Decide whether they jointly contain enough evidence to answer the question. "
        "Reply with A or B.\n\nQuestion: " + question + "\n\n" + MARKER +
        "\n\nA. " + LABELS[0] + "\nB. " + LABELS[1] + "\n\nChoice:"
    )
    assert (positive["id"],negative["id"])==(case["id"]+"@present",case["id"]+"@missing")
    assert positive["family"]==negative["family"]==source["family"]==case["family"]
    assert (positive["expected"],negative["expected"])==(0,1)
    has_supports = set(source["support_ids"])
    visible = encode("Candidate passages:\n\n")
    for doc in source["present"]:
        if doc["id"] in has_supports:
            visible += encode(display(doc))[:PASSAGE_TOKENS] + encode("\n\n")
    a,b = positive["ids"], negative["ids"]
    assert all(tokens[:len(old_prefix)]==old_prefix and tokens[-len(old_suffix):]==old_suffix for tokens in (a,b))
    end = len(a)-len(old_suffix)
    start = end-len(visible)
    assert visible==a[start:end]
    at = case["removed_offsets"][PARENT_LAYOUT]["0"]
    until = at + case["removed_tokens"]
    assert start<at<until<=end and a[:at]==b[:at] and a[until:]==b[until:] and a[at:until]!=b[at:until]
    edited = b[start:end]
    available = a[len(old_prefix):start]
    assert available==b[len(old_prefix):start]
    filler_header = encode("Additional reference passages:\n\n")
    assert available[:len(filler_header)]==filler_header

    prefix,suffix = frame(
        "Use only the Candidate passages to answer the question. Earlier reference passages can be ignored. "
        "Return the shortest exact answer with no explanation. If a required link is missing, write INSUFFICIENT.\n\n"
        + MARKER + "\n\nQuestion: " + question
    )
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    targets = {}
    for status,text in (("present",answer),("missing","INSUFFICIENT")):
        content = encode(text)
        assert content and len(content)<DECODE_CAP and set(content).isdisjoint(tokenizer.all_special_ids)
        assert tokenizer.decode(content)==text
        targets[status] = content + [eot]
    rows = {}
    for layout,width in LAYOUTS.items():
        length = width-DECODE_CAP-len(prefix)-len(visible)-len(suffix)
        assert length>len(filler_header)
        extra = max(0,length-len(available))
        assert extra<len(available)-len(filler_header)
        filler = available[:length]+available[len(filler_header):len(filler_header)+extra]
        assert len(filler)==length
        position = len(prefix)+(at-start)+(0 if layout.endswith("early") else len(filler))
        records = []
        for status,evidence in (("present",visible),("missing",edited)):
            middle = evidence+filler if layout.endswith("early") else filler+evidence
            ids = prefix+middle+suffix
            assert len(ids)==width-DECODE_CAP
            records.append({"id":case["id"],"status":status,"ids":ids,"target":targets[status]})
        pos,neg = (record["ids"] for record in records)
        stop = position+case["removed_tokens"]
        assert pos[:position]==neg[:position] and pos[stop:]==neg[stop:] and pos[position:stop]!=neg[position:stop]
        rows[layout]=records
    for width in WIDTHS:
        for first,last in zip(rows[f"{width}-early"],rows[f"{width}-late"],strict=True):
            assert Counter(first["ids"])==Counter(last["ids"])
    return rows


def freeze_targets(archive, paired_manifest, publisher_receipt, heldout_manifest, output):
    parent,publisher,heldout = map(read,(paired_manifest,publisher_receipt,heldout_manifest))
    assert digest(archive)==publisher["archive_sha256"]
    reference = heldout["gold_member_sha256"]
    assert heldout["parent_sha256"]==parent["exact_holdout_sha256"]
    answers = publisher_answers(archive,"train",reference,{r["id"] for r in parent["cases"]})
    write_json(output,{"protocol":PROTOCOL,"paired_train_manifest_sha256":digest(paired_manifest),
                       "archive_sha256":publisher["archive_sha256"],"train_member_sha256":reference,
                       "answers":answers})


def prepare(root,work,gold):
    prior = work/"paired-sufficiency-fit"
    parent_path, gate_path = prior/"manifest.json", prior/"eligibility.json"
    parent,gate = map(read,(parent_path,gate_path))
    assert gate["passed"] and gate["paired_per_depth"]==27 and len(parent["cases"])==54
    fit_source = work/"native-sufficiency-broad"/"fit"/"native-pairs.json"
    fit_manifest = fit_source.with_name("manifest.json")
    fit = read(fit_manifest)
    assert gate["native_fit_sha256"]==digest(fit_manifest) and fit["raw_cases_sha256"]==digest(fit_source)
    target_receipt = read(gold)
    assert target_receipt["protocol"]==PROTOCOL
    assert target_receipt["paired_train_manifest_sha256"]==digest(parent_path)
    assert target_receipt["archive_sha256"]==fit["archive_sha256"]
    assert target_receipt["train_member_sha256"]==fit["train_member_sha256"]
    paths = {
        "exact":work/"candidate-free-deletion"/"manifest.json",
        "compact":work/"candidate-free-deletion-compact"/"manifest.json",
        "native":work/"native-sufficiency-broad"/"test"/"manifest.json",
    }
    refs={name:read(path) for name,path in paths.items()}
    assert refs["exact"]["parent_sha256"]==gate["exact_holdout_sha256"]
    assert digest(paths["native"])==gate["native_test_sha256"]
    for key in ("id","family"):
        reserved={c[key] for ref in refs.values() for c in ref["cases"]}
        assert reserved.isdisjoint(p[key] for p in parent["cases"])
    by_id={r["id"]:r for r in read(fit_source)["cases"]}
    ids={r["id"] for r in parent["cases"]}
    answers=target_receipt["answers"]
    assert set(answers)==ids
    tokenizer,lock=load_locked_tokenizer(root)
    assert all(ref["tokenizer_sha256"]==parent["tokenizer_sha256"]==digest(lock) for ref in refs.values())
    labels = prior/f"answerability-{PARENT_LAYOUT}.json"
    assert parent["input_sha256"][PARENT_LAYOUT]==digest(labels)
    matched=read(labels)
    rows={layout:[] for layout in LAYOUTS}
    targets=Counter()
    answer_norm=[]
    for i,case in enumerate(parent["cases"]):
        assert not case["same_witness_elsewhere"]
        source=by_id[case["id"]]
        wording,answer=answers[case["id"]]
        assert wording==question_key(source["question"])
        assert answer in source["support_checks"][-1]["literals"]
        answer_norm.append(wording)
        outputs=pair_inputs(tokenizer,source,case,matched[4*i],matched[4*i+3],answer)
        for layout,records in outputs.items():
            rows[layout].extend(records)
        targets.update(len(record["target"]) for record in outputs[PARENT_LAYOUT])
    assert len(set(answer_norm))==len(ids)==54 and sum(targets.values())==108
    out=work/"answer-abstention-fit"
    out.mkdir(exist_ok=True)
    hashes={}
    for layout,records in rows.items():
        path=out/f"tokens-{layout}.json"
        write_json(path,records)
        hashes[layout]=digest(path)
    write_json(out/"manifest.json",{"protocol":PROTOCOL,"cases":parent["cases"],"layouts":LAYOUTS,
        "input_sha256":hashes,"decode_cap":DECODE_CAP,"tokenizer_sha256":digest(lock),
        "target_length_histogram":dict(sorted(targets.items())),"gold_member_sha256":fit["train_member_sha256"],
        "paired_train_manifest_sha256":digest(parent_path),"fit_data_sha256":digest(fit_source),
        "target_receipt_sha256":digest(gold),
        "reference_sha256":{name:digest(path) for name,path in paths.items()}})
    print("Passed exact paired candidate-free source audit on 54 questions, two widths and two placements.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze-targets")
    prepare_p = sub.add_parser("prepare")
    for name in ("archive","paired_manifest","publisher_receipt","heldout_manifest","output"):
        freeze.add_argument(name,type=Path)
    for name in ("root","work","gold"):
        prepare_p.add_argument(name,type=Path)
    a=p.parse_args()
    if a.command=="freeze-targets":
        freeze_targets(a.archive,a.paired_manifest,a.publisher_receipt,a.heldout_manifest,a.output)
    else:
        prepare(a.root,a.work,a.gold)
