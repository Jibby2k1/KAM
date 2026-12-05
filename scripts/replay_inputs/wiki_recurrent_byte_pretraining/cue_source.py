"""Lock native repeated-word cue and matched sham views, private to HPG."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from audit import seal
from qualify_e243 import ArticleParser, parquet_rows

WORD = re.compile(rb"[A-Za-z]+")
MIN_TARGETS, MIN_ARTICLES, LIMIT = 300, 30, 2048


def casing(word):
    if word.islower():
        return "lower"
    if word.isupper():
        return "upper"
    if word[:1].isupper() and word[1:].islower():
        return "title"
    return ""


def apply_case(word, style):
    return word.lower() if style == "lower" else (word.upper() if style == "upper" else word.capitalize())


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def vocabulary(train):
    distinct = Counter()
    for row in train:
        text = row.tobytes()
        distinct.update(m[0].lower() for m in WORD.finditer(text)
                        if 5 <= len(m[0]) <= 12 and m.start() and m.end() < len(text))
    banks = defaultdict(list)
    for word, count in sorted(distinct.items(), key=lambda p: (-p[1], p[0])):
        if len(banks[len(word)]) < 192 and count >= 3:
            banks[len(word)].append(word)
    return banks


def band(distance):
    return 0 if distance < 32 else (1 if distance < 64 else 2)


def replace(raw, span, new):
    start, end = span
    assert end - start == len(new)
    return raw[:start] + new + raw[end:]


def select(body, group, banks):
    marks = [(m.start(), m.end(), m[0]) for m in WORD.finditer(body)]
    starts = [m[0] for m in marks]
    for i, (start, end, word) in enumerate(marks):
        length = len(word)
        left = end - 129
        if not 5 <= length <= 12 or start < 128 or not banks[length]:
            continue
        previous = marks[bisect_left(starts, left+1, hi=i):i]
        matches = [(a, b, w) for a,b,w in previous if w.lower() == word.lower()]
        if len(matches) != 1:
            continue
        a,b,cue = matches[0]
        distance = start-a
        kind = casing(cue)
        if not kind or distance > 112 or b > start-17:
            continue
        possible = [(abs(start-c-distance), c, d, other) for c,d,other in previous
                    if other.lower() != cue.lower() and len(other) == length and casing(other) == kind
                    and d <= start-17 and band(start-c) == band(distance) and abs(start-c-distance) <= 24]
        if not possible:
            continue
        visible = {w.lower() for _,_,w in previous} | {word.lower()}
        raw = body[left:end]
        for _, c, d, sham in sorted(possible):
            replacements = [new for new in banks[length] if new not in visible]
            # A stable content hash rotates the frequency-qualified candidates.
            replacements.sort(key=lambda w: sha256(raw+b"\0"+w).digest())
            eligible = [apply_case(w,kind) for w in replacements
                        if hamming(cue,apply_case(w,kind)) == hamming(sham,apply_case(w,kind))]
            if not eligible:
                continue
            new = eligible[0]
            original_cue = (a-left,b-left)
            original_sham = (c-left,d-left)
            cue_raw = replace(raw, original_cue, new)
            sham_raw = replace(raw, original_sham, new)
            assert len(raw) == len(cue_raw) == len(sham_raw) == 129
            assert raw[-length-17:] == cue_raw[-length-17:] == sham_raw[-length-17:]
            assert (raw != cue_raw and raw != sham_raw and cue_raw != sham_raw)
            yield sha256(b"kam-wt-recurrent-cue-v1\0"+raw).digest(), group, length, distance, raw, cue_raw, sham_raw
            break


def make(tape, archive, out):
    tape_receipt = (tape/"tape.safe.json").read_bytes()
    manifest = json.loads(tape_receipt)
    lock = json.loads(Path(__file__).with_name("SOURCE_LOCK_E243.json").read_text())
    inventory = {}
    train_path = tape/"train-bytes.npy"
    assert sha256(train_path.read_bytes()).hexdigest() == manifest["train"]["byte_array_sha256"]
    banks = vocabulary(np.load(train_path, allow_pickle=False))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for role in ("validation","test"):
        source_file = archive/f"wiki-{role}.parquet"
        assert seal(source_file, lock["files"][f"prior_{role}"]) == manifest["seals"][role]
        group_file = tape/f"{role}-groups.npy"
        assert sha256(group_file.read_bytes()).hexdigest() == manifest[role]["article_array_sha256"]
        allowed = set(np.load(group_file, allow_pickle=False).tolist())
        articles = ArticleParser(parquet_rows(source_file), lock["max_source_decoded_bytes_per_shard"], True)
        unique = {}
        for record in articles:
            if record.ordinal not in allowed:
                continue
            for row in select(record.body, record.ordinal, banks):
                unique.setdefault(row[0], row)
        rows = sorted(unique.values())[:LIMIT]
        wire = out/f"{role}.npz"
        np.savez_compressed(wire,
            groups=np.array([r[1] for r in rows], np.int32),
            lengths=np.array([r[2] for r in rows], np.uint8),
            distances=np.array([r[3] for r in rows], np.uint8),
            **{name:np.frombuffer(b"".join(r[j] for r in rows),np.uint8).reshape(-1,129)
               for name,j in (("clean",4),("cue",5),("sham",6))})
        groups=len({r[1] for r in rows})
        inventory[role]={"groups":groups,"items":len(rows),
                         "all_qualified_before_cap":len(unique), "capacity_passed":len(rows)>=MIN_TARGETS and groups>=MIN_ARTICLES,
                         "distance_band_counts":dict(Counter(str(band(r[3])) for r in rows)),
                         "wire_sha256":sha256(wire.read_bytes()).hexdigest()}
    (out/"cue.safe.json").write_text(json.dumps({"tape_sha256":sha256(tape_receipt).hexdigest(),"roles":inventory},
                                              sort_keys=True,allow_nan=False)+"\n")


def fixture():
    body=b"abcd "*19+b"river "+b"-- "+b"tiger "+b"context without another "*2+b"river"
    rows=list(select(body, 3, defaultdict(list,{5:[b"green",b"wools",b"cloud",b"sheep"]})))
    assert len(rows)==1
    _,_,length,_,raw,cue,sham=rows[0]
    assert length==5 and raw[-22:]==cue[-22:]==sham[-22:]
    assert cue.count(b"river")==1 and sham.count(b"river")==2
    assert hamming(raw,cue)==hamming(raw,sham)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("tape",type=Path,nargs="?")
    p.add_argument("archive",type=Path,nargs="?")
    p.add_argument("out",type=Path,nargs="?")
    a=p.parse_args()
    fixture()
    if a.tape is not None:
        make(a.tape,a.archive,a.out)
