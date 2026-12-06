"""Materialize identical, intact-document causal record tapes for all arms."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from modern import paragraphs
from prepare import K, TOKENIZER, VOCAB, reference, sha, tokenize, write

BOOKS = {"jerome": ("308", r"(?m)^CHAPTER I\.$"),
         "collins": ("155", r"(?m)^PROLOGUE$"),
         "gaskell": ("4276", r"(?m)^CHAPTER I\.$")}
YEARS = ("2022", "2023")
PROTOCOL = "dc93186bea1f5825e9a2589542ffa66615f57b64b5876ed97c5755be9c026e44"


def candidates(tokens, positions):
    values = np.zeros((len(positions), K), dtype=np.uint16)
    seconds, ages = np.zeros_like(values), np.zeros_like(values)
    depth = np.zeros((len(positions), K), dtype=np.uint8)
    history = {}
    target = 0
    for t in range(max(1, positions[0] - 2048), positions[-1] + 1):
        keys = [tuple(tokens[t-size:t]) for size in range(min(4,t),0,-1)]
        if t == positions[target]:
            found = {}
            for key in keys:
                for i in reversed(history.get(key, ())):
                    if t - i > 2048:
                        break
                    if t - i >= 8:
                        found.setdefault(i, len(key))
                    if len(found) == K:
                        break
                if len(found) == K:
                    break
            for k, (i, size) in enumerate(found.items()):
                values[target, k], seconds[target, k] = tokens[i], tokens[i+1]
                ages[target, k], depth[target, k] = t-i, size
            target += 1
            if target == len(positions):
                break
        for key in keys:
            history.setdefault(key, deque(maxlen=24)).append(t)
    if target != len(positions):
        raise ValueError("missed candidate target")
    return values, seconds, ages, depth


def digest(row):
    return hashlib.sha256(row.tobytes()).digest()


def window_digests(docs):
    out = set()
    for ids in docs.values():
        out.update(digest(ids[i:i+129]) for i in range(len(ids)-128))
    return out


def pack(root, name, docs, cap, excluded=()):
    blocked = set(excluded)
    groups, arrays = [], {n: [] for n in ("windows", "value", "second", "age", "depth")}
    checks = duplicate = records = 0
    for group, ids in sorted(docs.items()):
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(group.encode()).digest()[:8], "big"))
        starts = np.arange(0, len(ids)-128, 64)
        if len(starts) > cap:
            starts = np.sort(rng.choice(starts, cap, replace=False))
        rows = ids[starts[:,None] + np.arange(129)]
        keep = []
        for row in rows:
            token_hash = digest(row)
            keep.append(token_hash not in blocked)
            blocked.add(token_hash)
        duplicate += len(keep) - sum(keep)
        if not any(keep):
            raise ValueError(f"source has no surviving windows: {group}")
        rows = rows[keep]
        labels = (starts[keep,None] + np.arange(65,129)).ravel()
        verified = candidates(ids, labels)
        values, second, age, depth = verified
        np.testing.assert_array_equal(rows[:,65:].ravel(), ids[labels])
        masks = depth > 0
        old = labels[:,None] - age
        if np.any(old[masks] + 1 >= np.broadcast_to(labels[:,None], old.shape)[masks]):
            raise ValueError("record successor is outside the visible prefix")
        np.testing.assert_array_equal(ids[old[masks]], values[masks])
        np.testing.assert_array_equal(ids[old[masks]+1], second[masks])
        for index in rng.choice(len(labels), min(4, len(labels)), replace=False):
            t = labels[index]
            brute = reference(ids, t)
            assert brute == [(int(d),int(t-a)) for d,a in zip(depth[index],age[index]) if d]
            mutated = ids.copy()
            mutated[t:] = (mutated[t:] + 119) % VOCAB
            for baseline, replay in zip(verified, candidates(mutated, np.asarray([t]))):
                np.testing.assert_array_equal(baseline[index], replay[0])
            checks += 1
        groups.extend([group]*len(rows))
        arrays["windows"].append(rows.astype(np.uint16))
        for key, array in zip(("value", "second", "age", "depth"), verified):
            arrays[key].append(array.reshape(len(rows),64,K))
        records += int(masks.sum())
    dest = root / f"{name}.npz"
    np.savez_compressed(dest, groups=np.asarray(groups), **{k:np.concatenate(v) for k,v in arrays.items()})
    return {"sha256":sha(dest), "groups":len(docs), "windows":len(groups),
            "targets":len(groups)*64, "records":records, "fixture_checks":checks,
            "excluded_exact_windows":duplicate}


def book(path, pattern, tok):
    raw = path.read_text(encoding="utf-8-sig")
    raw = re.split(r"(?m)^\*\*\* END OF THE PROJECT GUTENBERG EBOOK.*$", raw, maxsplit=1)[0]
    boundary = re.search(pattern, raw)
    if boundary is None:
        raise ValueError(f"missing narrative header in {path.name}")
    ids = tokenize(tok, raw[boundary.start():])
    return {f"{path.stem}:{i//4096:03d}":ids[i:i+4096] for i in range(0, len(ids)-128, 4096)}


def build(root, opened, additional, tokenizer, stage):
    if sha(root/"PROTOCOL.md") != PROTOCOL or sha(tokenizer) != TOKENIZER:
        raise ValueError("protocol or tokenizer changed")
    tok = Tokenizer.from_file(str(tokenizer))
    open1 = json.loads(opened.read_text())
    open2 = json.loads(additional.read_text())
    train = {k:tokenize(tok,v) for k,v in open1["train"].items()}
    dev = {k:tokenize(tok,v) for k,v in {**open2["philosophy"],**open2["economics"]}.items()}
    if len(train)!=29 or len(dev)!=46 or set(train)&set(dev):
        raise ValueError("incorrect document roster")
    train_windows = window_digests(train)
    if stage == "fit":
        result = {"train":pack(root,"train",train,240), "dev":pack(root,"dev",dev,10,train_windows)}
        write(root/"fit-source.json", {"protocol":PROTOCOL, "original":[sha(opened),sha(additional)], "domains":result})
        return
    exact_seen = train_windows | window_digests(dev)
    raw = root/"raw"
    meeting_files = sorted(set(re.findall(r"fomcminutes202[23]\d{4}\.htm", (raw/"calendar.htm").read_text())))
    if len(meeting_files) != 16:
        raise ValueError("incorrect held meeting roster")
    definitions = {}
    for year in YEARS:
        paths = [raw/n for n in meeting_files if n[11:15] == year]
        if len(paths)!=8:
            raise ValueError(f"missing meetings in {year}")
        definitions[year] = ({p.stem:tokenize(tok,"\n".join(paragraphs(p))) for p in paths}, 24,
                             {p.name:sha(p) for p in paths})
    for label,(number,pattern) in BOOKS.items():
        path=raw/f"{number}.txt"
        definitions[label] = (book(path,pattern,tok), 8, {path.name:sha(path)})
    held = {}
    for name,(docs,cap,files) in definitions.items():
        held[name] = {**pack(root,name,docs,cap,exact_seen),"raw":files}
        exact_seen.update(window_digests(docs))
    write(root/"held-source.json",{"protocol":PROTOCOL,"domains":held})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "held"))
    for arg in ("root", "opened", "additional", "tokenizer"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    build(a.root,a.opened,a.additional,a.tokenizer,a.stage)
