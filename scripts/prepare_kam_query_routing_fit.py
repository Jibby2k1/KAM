#!/usr/bin/env python3
"""Freeze question-only routing pairs with two authentic annotated bridges."""
import argparse
from collections import Counter
from pathlib import Path

from audit_kam_natural_data import stable, words
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import ROLES, doc_keys, read
from prepare_kam_long_hotpot_transfer import candidate, dataset, documents
from prepare_kam_long_sparse import MARKER, load_locked_tokenizer, retrieval_segments
from prepare_kam_musique_endpoint_pairs import literal
from prepare_kam_musique_lexical_challenge import visible
from prepare_kam_route_content_crossover import header_length
from prepare_kam_route_query_specificity import match_questions, native_views

PROTOCOL = "kam-fit-question-conditioned-routing-v1"
BLOCK = 64
CUES = (("00", 0, 0), ("01", 0, 1), ("10", 1, 0), ("11", 1, 1))
QUESTION_MARKER = "KAM_QUESTION_POSITION_PLACEHOLDER"


def encode(tokenizer, value):
    return tokenizer.encode(value, add_special_tokens=False)


def template(tokenizer):
    body = "Identify the earlier passage that contains evidence for the question.\n\nOther passages:\n"
    after = ("\n\nQuestion: " + QUESTION_MARKER +
             "\n\nUse the question to determine which earlier passage contains an essential premise. "
             "Read the two earlier passages as independent sources. Choose the relevant earlier passage "
             "for this question and rely on the earlier text when making the choice.\n\nRelevant earlier passage:")
    prompt = tokenizer.apply_chat_template([{"role":"user","content":body+MARKER+after}],
                                           tokenize=False, add_generation_prompt=True)
    prefix, tail = prompt.split(MARKER)
    lead, trail = tail.split(QUESTION_MARKER)
    pieces = [encode(tokenizer,piece) for piece in (prefix,lead,trail)]
    assert len(pieces[-1]) > 32
    return pieces


def fitting_views(tokenizer, work, source):
    manifest = work/"evidence-manifest.json"
    inputs = work/"evidence-inputs.json"
    positions = work/"route-position-training.json"
    parent = read(manifest)
    pos = read(positions)
    assert parent["source_sha256"] == digest(source) and parent["input_sha256"] == digest(inputs)
    assert pos["source_manifest_sha256"] == digest(manifest) and pos["source_inputs_sha256"] == digest(inputs)
    meta = {r["id"]:r for r in parent["questions"]}
    raw = read(inputs)
    views, carriers = [], []
    archive = {r["_id"]:r for r in dataset(source) if r["_id"] in meta}
    mirrors = {a["id"]:(a,b) for a,b in zip(raw[::2],raw[1::2],strict=True) if a["id"]==b["id"]}
    assert len(meta)==len(archive)==len(mirrors)==128
    for key, row in meta.items():
        original = archive[key]
        item = candidate(original,documents(original),"train")
        a,b = mirrors[key]
        assert item and stable(" ".join(words(item["question"])))==row["question_sha256"]
        assert item["anchored_foil"]==row["anchored_foil"]
        assert [item[k]["id"] for k in ("earlier","gold")]==row["support_ids"] and item["foil"]["id"]==row["foil_id"]
        docs = [item[k] for k in ROLES]
        texts = [visible(tokenizer,d) for d in docs]
        left,right = retrieval_segments(tokenizer,item,texts[0],tuple(texts[1:]))
        left,right = map(lambda p: encode(tokenizer,p),(left,right))
        assert a["ids"][:len(left)]==left and a["ids"][-len(right):]==right
        start,stop = pos["positions"][key]["span"]
        tagged = a["ids"][start:stop]
        assert tagged == b["ids"][start:stop] and header_length(tokenizer,tagged)>0
        assert literal(item["anchor"],tokenizer.decode(tagged))
        targets = sorted({t//BLOCK-start//BLOCK for hits in pos["positions"][key]["mentions"] for t in hits})
        assert targets and all(0 <= t <= (stop-1)//BLOCK-start//BLOCK for t in targets)
        carriers.append({"id":key,"tokens":a["ids"][len(left):-len(right)]})
        views.append({"id":key,"family":item["family"],"linked":row["anchored_foil"],
                      "question":item["question"],"anchor":item["anchor"],"visible":texts,"tagged":tagged,
                      "offset":start % BLOCK,"relative_targets":targets,
                      "documents":set().union(*(doc_keys(d) for d in docs))})
    return views,carriers,digest(manifest)


def build_carrier(tokenizer, pair, carriers, width, digest_id):
    start = int(digest_id[:15],16) % len(carriers)
    out, hashes = [], []
    for row in carriers[start:]+carriers[:start]:
        if row["id"] in {c["id"] for c in pair}:
            continue
        decoded = tokenizer.decode(row["tokens"])
        if any(literal(c["anchor"],decoded) for c in pair):
            continue
        if out and any(literal(c["anchor"],tokenizer.decode(out[-32:]+row["tokens"][:32])) for c in pair):
            continue
        out.extend(row["tokens"])
        hashes.append(stable(str(row["id"])))
        if len(out)>=width:
            break
    assert len(out)>=width
    return out[:width],hashes


def build_pair(tokenizer, pair, carriers, width, bounds, format_tokens, label):
    pid = stable(f"{PROTOCOL}:{label}:{pair[0]['id']}:{pair[1]['id']}")
    hash_number = int(pid[:16],16)
    blocks = [lo+((hash_number >> (10*i)) % (hi-lo+1)) for i,(lo,hi) in enumerate(bounds)]
    offsets = [b*BLOCK for b in blocks]
    width_slots = BLOCK*max((c["offset"]+len(c["tagged"])+BLOCK-1)//BLOCK for c in pair)
    assert 0 < width_slots <= 6*BLOCK
    carrier, hashes = build_carrier(tokenizer,pair,carriers,width,pid)
    prefix,pre_question,post_question = format_tokens
    tails = [pre_question+encode(tokenizer,c["question"])+post_question for c in pair]
    tail_edge = width-max(map(len,tails))
    assert len(prefix)<offsets[0] and offsets[0]+width_slots<offsets[1]
    assert offsets[1]+width_slots<tail_edge and width-len(post_question)<width-32
    same_fill = carrier[192:192+width_slots]
    bands = [same_fill[:c["offset"]]+c["tagged"]+same_fill[c["offset"]+len(c["tagged"]):] for c in pair]
    carriers2 = []
    for orientation in range(2):
        main = carrier.copy()
        main[:len(prefix)] = prefix
        for site,i in enumerate(offsets):
            main[i:i+width_slots] = bands[orientation ^ site]
        carriers2.append(main)
    assert Counter(carriers2[0])==Counter(carriers2[1])
    assert carriers2[0][:offsets[0]]==carriers2[1][:offsets[0]]
    assert carriers2[0][offsets[0]+width_slots:offsets[1]]==carriers2[1][offsets[0]+width_slots:offsets[1]]
    assert carriers2[0][offsets[1]+width_slots:]==carriers2[1][offsets[1]+width_slots:]
    choices, targets = {}, []
    for o in range(2):
        targets.append([[blocks[i]+t for t in pair[o ^ i]["relative_targets"]] for i in range(2)])
    for key,orientation,query in CUES:
        seen = carriers2[orientation].copy()
        seen[-len(tails[query]):] = tails[query]
        assert seen[:tail_edge]==carriers2[orientation][:tail_edge]
        assert len(seen)==width
        choices[key] = {"id":pid, "question":pair[query]["id"], "ids":seen}
    return choices,{"id":pid,"question_sha256":[stable(c["id"]) for c in pair],
        "families":[c["family"] for c in pair],"linked":pair[0]["linked"],"site_tokens":offsets,
        "slot_width":width_slots,"earliest_query_change":tail_edge,"block_targets":targets,"carrier_sha256":hashes}


def prepare(root,work,hotpot,member):
    tokenizer, tokenizer_file = load_locked_tokenizer(root)
    train, train_carriers, train_sha = fitting_views(tokenizer,work,hotpot)
    native, native_sha = native_views(tokenizer,work,member)
    assert set().union(*(c["documents"] for c in train)).isdisjoint(set().union(*(c["documents"] for c in native)))
    transfer_manifest = work/"transfer-manifest.json"
    transfer_inputs = work/"transfer-8192.json"
    assert read(transfer_manifest)["fixture"]["8192"]["sha256"] == digest(transfer_inputs)
    native_carriers = [{"id":b["id"],"tokens":b["windows"][0][:8192]} for b in read(transfer_inputs)["pg19"]]
    format_tokens = template(tokenizer)
    out = work/"question-route-fit"
    out.mkdir(exist_ok=True)
    for label, questions, carriers, width, bounds, wanted, source_hash in (
        ("train",train,train_carriers,4096,((7,17),(29,42)),64,train_sha),
        ("native",native,native_carriers,8192,((26,39),(62,75)),32,native_sha),
    ):
        pairs = match_questions(questions,per_link=wanted)
        counts = Counter(p[0]["linked"] for p in pairs)
        assert counts == {False:wanted//2,True:wanted//2}
        panel, cases = [], []
        for pair in pairs:
            payload, info = build_pair(tokenizer,pair,carriers,width,bounds,format_tokens,label)
            panel.append(payload)
            cases.append(info)
        inputs = out/f"{label}-inputs.json"
        write_json(inputs,panel)
        write_json(out/f"{label}-manifest.json", {"protocol":PROTOCOL,"split":label,"source_sha256":source_hash,
            "width":width,"input_sha256":digest(inputs),"tokenizer_sha256":digest(tokenizer_file),
            "pairs":cases,"carrier_fixture_sha256":train_sha if label=="train" else digest(transfer_manifest)})
        print(label,len(cases),dict(counts),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","work","hotpot","member"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    prepare(a.root,a.work,a.hotpot,a.member)
