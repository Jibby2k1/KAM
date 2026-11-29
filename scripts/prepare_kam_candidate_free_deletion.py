#!/usr/bin/env python3
"""Rerender the locked single-support replacements without answer candidates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import display, load_locked_tokenizer
from prepare_kam_musique_answerability import PASSAGE_TOKENS, question_key
from prepare_kam_musique_oracle_answerability import LABELS

PROTOCOL = "kam-candidate-free-support-deletion-v1"
WIDTHS = (4096, 8192)
COMPACT_WIDTH = 1024
DECODE_CAP = 24
MARKER = "__MATCHED_PASSAGES__"


def freeze_gold(archive, parent_path, deletion_path, output):
    parent, deletion = map(read, (parent_path,deletion_path))
    assert deletion["parent_sha256"] == digest(parent_path)
    assert digest(archive) == parent["publisher_archive_sha256"]
    required = {r["id"] for r in deletion["cases"]}
    observed = sha256()
    answers = {}
    with ZipFile(archive) as source, source.open("data/musique_full_v1.0_train.jsonl") as lines:
        for line in lines:
            observed.update(line)
            row = json.loads(line)
            if row["answerable"] and row["id"] in required:
                assert row["id"] not in answers
                answers[row["id"]] = {"question_sha256":question_key(row["question"]),
                                      "answers":list(dict.fromkeys([row["answer"], *row["answer_aliases"]]))}
    assert observed.hexdigest() == parent["train_member_sha256"] and set(answers)==required
    write_json(output, {"deletion_manifest_sha256":digest(deletion_path),"answers":answers,
                        "train_member_sha256":observed.hexdigest()})


def prepare(root, work, gold_path, *, compact=False):
    widths = (COMPACT_WIDTH,) if compact else WIDTHS
    deletion = work / "musique-oracle-answerability"
    native = work / "musique-native-answerability"
    prior = read(deletion/"manifest.json")
    parent = read(native/"manifest.json")
    gold = read(gold_path)
    assert gold["deletion_manifest_sha256"] == digest(deletion/"manifest.json")
    assert gold["train_member_sha256"] == parent["train_member_sha256"]
    raw = native/"native-pairs.json"
    prior_inputs = deletion/"answerability-late.json"
    assert prior["parent_sha256"] == digest(native/"manifest.json")
    assert parent["raw_cases_sha256"] == digest(raw) and prior["input_sha256"]["late"] == digest(prior_inputs)
    tokenizer, lock = load_locked_tokenizer(root)
    assert parent["tokenizer_sha256"] == prior["tokenizer_sha256"] == digest(lock)
    raw_by_id = {row["id"]: row for row in read(raw)["cases"]}
    prior_rows = read(prior_inputs)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def framed(text):
        rendered = tokenizer.apply_chat_template([{"role":"user","content":text}], tokenize=False,
                                                 add_generation_prompt=True)
        return tuple(map(encode,rendered.split(MARKER)))

    layouts = {w: [] for w in widths}
    public = []
    candidate_header = encode("Candidate passages:\n\n")
    filler_header = encode("Additional reference passages:\n\n")
    ending = encode("\n\n")
    for j, info in enumerate(prior["cases"]):
        row = raw_by_id[info["id"]]
        positive, negative = prior_rows[4*j], prior_rows[4*j+3]
        assert positive["id"] == row["id"]+"@present" and negative["id"] == row["id"]+"@missing"
        assert positive["expected"] == 0 and negative["expected"] == 1 and row["family"] == info["family"]
        original_prompt = (
            "Use only the passages below. Decide whether they jointly contain enough evidence to answer the question. "
            "Reply with A or B.\n\nQuestion: " + row["question"] + "\n\n" + MARKER +
            "\n\nA. " + LABELS[0] + "\nB. " + LABELS[1] + "\n\nChoice:"
        )
        old_prefix, old_suffix = framed(original_prompt)
        visible_positive = candidate_header.copy()
        for doc in row["present"]:
            if doc["id"] in row["support_ids"]:
                visible_positive += encode(display(doc))[:PASSAGE_TOKENS] + ending
        old_rows = (positive["ids"], negative["ids"])
        for tokens in old_rows:
            assert tokens[:len(old_prefix)] == old_prefix and tokens[-len(old_suffix):] == old_suffix
        end = len(old_rows[0])-len(old_suffix)
        start = end-len(visible_positive)
        assert old_rows[0][start:end] == visible_positive
        visible_negative = old_rows[1][start:end]
        shift = info["removed_offsets"]["late"]["0"] - start
        stop = shift + info["removed_tokens"]
        assert 0 < shift < stop <= len(visible_positive)
        assert visible_positive != visible_negative
        assert visible_positive[:shift] == visible_negative[:shift] and visible_positive[stop:] == visible_negative[stop:]
        filler = old_rows[0][len(old_prefix):start]
        assert filler[:len(filler_header)] == filler_header and filler == old_rows[1][len(old_prefix):start]

        user = (
            "Use only the Candidate passages to answer the question. Earlier reference passages can be ignored. "
            "Return the shortest exact answer with no explanation. If a required link is missing, write INSUFFICIENT.\n\n" +
            MARKER + "\n\nQuestion: " + row["question"]
        )
        prefix, suffix = framed(user)
        labels = gold["answers"][row["id"]]
        assert labels["question_sha256"]==question_key(row["question"])
        answers = labels["answers"]
        assert set(answers) <= set(row["support_checks"][-1]["literals"])
        assert answers and all(x.strip() for x in answers)
        for width, cells in layouts.items():
            n = width-DECODE_CAP-len(prefix)-len(visible_positive)-len(suffix)
            # The 8K prompt has a reserved decode tail. If the old prompt had fewer
            # tokens, use tokens from the same disjoint filler, with repeat count recorded.
            assert n > len(filler_header)
            background = filler_header + filler[len(filler_header):]
            filler_body = filler[len(filler_header):]
            remaining = max(0,n-len(background))
            assert remaining < len(filler_body)
            background = background[:n] + filler_body[:remaining]
            assert len(background) == n
            for status, evidence in zip(("present","missing"), (visible_positive,visible_negative), strict=True):
                tokens = prefix+background+evidence+suffix
                assert len(tokens) == width-DECODE_CAP
                cells.append({"id":row["id"],"status":status,"ids":tokens,"answers":answers})
            a,b = (r["ids"] for r in cells[-2:])
            begin = len(prefix)+n+shift
            stop_index = len(prefix)+n+stop
            assert a[:begin] == b[:begin] and a[stop_index:] == b[stop_index:] and a[begin:stop_index] != b[begin:stop_index]
        public.append({k:info[k] for k in ("id","family","depth","same_witness_elsewhere","removed_tokens")})
    assert len(public) == 60 and sum(not row["same_witness_elsewhere"] for row in public) == 36
    out = work/("candidate-free-deletion-compact" if compact else "candidate-free-deletion")
    out.mkdir(exist_ok=True)
    hashes = {}
    for width, samples in layouts.items():
        dest = out/f"tokens-{width}.json"
        write_json(dest,samples)
        hashes[str(width)] = digest(dest)
    write_json(out/"manifest.json", {"protocol":PROTOCOL,"cases":public,"widths":widths,"decode_cap":DECODE_CAP,
                                   "parent_sha256":digest(deletion/"manifest.json"),"tokenizer_sha256":digest(lock),
                                   "input_sha256":hashes,"gold_sha256":digest(gold_path),
                                   "gold_member_sha256":gold["train_member_sha256"]})
    print(f"Frozen {len(public)} original exact replacements with identical candidate sections across {len(widths)} width(s).",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("gold",type=Path)
    p.add_argument("--compact",action="store_true")
    a=p.parse_args()
    prepare(a.root,a.work,a.gold,compact=a.compact)
