"""Encode native TimeQA paired questions into candidate-mention features."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

YEARS = re.compile(r"(?<!\d)(?:1\d{3}|20\d{2})(?!\d)")
SHAM = re.compile(r"(?<!\w)[A-Za-z]{4}(?!\w)")
SENTENCE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9])")
YEAR = re.compile(r"\d{4}")


def time_endpoints(bounds):
    return tuple(int(YEAR.search(q)[0]) for q in bounds)


def question(path, relation, bounds, templates):
    subject = unquote(path.split("/wiki/", 1)[-1]).replace("_", " ")
    base = templates[relation]["template"][0]
    lo, hi = bounds
    slot = f"in {lo}" if lo == hi else f"from {lo} to {hi}"
    if "$4" in base:
        return base.replace("$1",subject).replace("$4",slot)
    if "$2" in base and lo == hi:
        return base.replace("$1",subject).replace("$2",slot)
    role = templates[relation]["meaning"]
    return f"What was the {role} of {subject} {slot}?"


def masks(text, mentions):
    protected = [span for group in mentions for span in group]
    def safe(m):
        return all(m.end() <= a or m.start() >= b for a,b in protected)
    years = [m for m in YEARS.finditer(text) if safe(m)]
    shams = [m for m in SHAM.finditer(text) if safe(m)][:len(years)]
    if not years or len(shams) != len(years):
        return None
    def blank(spans):
        pieces = list(text)
        for m in spans:
            pieces[m.start():m.end()] = " " * (m.end()-m.start())
        return "".join(pieces)
    return blank(years), blank(shams)


def time_features(text, span, bounds):
    start, end = span
    left, right = 0, len(text)
    for boundary in SENTENCE.finditer(text):
        if boundary.start() < start:
            left = boundary.end()
        elif boundary.start() >= end:
            right = boundary.start()
            break
    nearby = []
    for match in YEARS.finditer(text,left,right):
        y = int(match[0])
        gap = min(abs(match.start()-end), abs(start-match.end()))
        distance = max(bounds[0]-y, y-bounds[1], 0)
        nearby.append((y, gap, distance))
    strength = max((1/(1+gap/36) for _, gap, d in nearby if d == 0), default=0)
    closest = max((1/((1+gap/36)*(1+d)) for _, gap, d in nearby), default=0)
    return strength, closest


def encode(rows, model_path, templates, workspace, split, device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_path, use_safetensors=True,
                                                            local_files_only=True).eval().to(device)
    info = []
    for idx,row in enumerate(rows):
        _,relation,path,_,text,bounds,_,gold,mentions = row
        views = [text]
        edits = masks(text, mentions)
        if edits:
            views.extend(edits)
        for side in range(2):
            q = question(path, relation, bounds[side], templates)
            for view, passage in enumerate(views):
                info.append((idx, side, view, q, passage, time_endpoints(bounds[side]), mentions, gold[side]))
    width = max(sum(map(len,row[-1])) for row in rows)
    features, options, present, golds, meta = [],[],[],[],[]
    failures = Counter()
    for base in range(0,len(info),24):
        batch = info[base:base+24]
        batch_tokens = tokenizer([r[3] for r in batch], [r[4] for r in batch],
                                 padding=True,truncation="only_second",max_length=384,
                                 return_offsets_mapping=True,return_tensors="pt")
        offsets = batch_tokens.pop("offset_mapping").numpy()
        labels = [batch_tokens.sequence_ids(i) for i in range(len(batch))]
        with torch.inference_mode():
            prediction = model(**{k:v.to(device) for k,v in batch_tokens.items()})
        first,last = prediction.start_logits.cpu().numpy(),prediction.end_logits.cpu().numpy()
        for i,(idx,side,view,q,text,bounds,mentions,gold) in enumerate(batch):
            context = np.array([j for j,v in enumerate(labels[i]) if v==1 and offsets[i,j,1]>0])
            row=[]; opt=[]; good=[]; observed=[]
            for candidate, spans in enumerate(mentions):
                for span in spans:
                    a,b=span
                    covered=context[(offsets[i,context,0]<b)&(offsets[i,context,1]>a)]
                    has_span = bool(len(covered) and offsets[i,covered[0],0]<=a
                                    and offsets[i,covered[-1],1]>=b)
                    qa = float(first[i,covered[0]]+last[i,covered[-1]]) if has_span else -1e4
                    t1,t2 = time_features(text, span, bounds)
                    row.append((qa/10,t1,t2,a/max(1,len(text))))
                    opt.append(candidate)
                    good.append(span in gold and candidate==side)
                    observed.append(has_span)
            if not any(g and seen for g,seen in zip(good,observed)):
                failures[view]+=1
            missing=width-len(row)
            features.append(row+[(0,0,0,0)]*missing)
            options.append(opt+[-1]*missing)
            golds.append(good+[False]*missing)
            present.append(observed+[False]*missing)
            meta.append((idx,side,view))
    outfile=workspace/f"{split}.npz"
    np.savez_compressed(outfile,x=np.array(features),options=np.array(options),valid=np.array(present),
                        gold=np.array(golds),meta=np.array(meta),articles=np.array([r[2] for r in rows]))
    receipt={"pairs":len(rows),"queries":len(info),"truncated_gold_by_view":dict(failures),
             "sha256":hashlib.sha256(outfile.read_bytes()).hexdigest(),"torch":torch.__version__}
    (workspace/f"{split}-encoder.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panels",type=Path)
    p.add_argument("templates",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("workspace",type=Path)
    p.add_argument("split",choices=("train","dev","test"))
    p.add_argument("--device", default="cuda")
    a=p.parse_args()
    if a.split=="test" and not (a.workspace/"seal.json").is_file():
        raise RuntimeError("cannot access held panels before seal")
    encode(json.loads(a.panels.read_text())[a.split],a.model,json.loads(a.templates.read_text()),
           a.workspace,a.split,torch.device(a.device))
