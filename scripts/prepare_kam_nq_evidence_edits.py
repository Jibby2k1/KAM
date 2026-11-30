#!/usr/bin/env python3
"""Freeze matched annotated-witness removal and sham edits on Natural Questions."""

import argparse
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from audit_kam_natural_data import digest, stable
from audit_kam_natural_questions_answerability import LEAVES, label
from audit_kam_qasper_open_answer import normalize, prompt, span_in
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_qasper_sufficiency import BATCH, intervals, keyed, read


PROTOCOL = "kam-nq-full-context-evidence-edits-v1"


def union(ranges):
    merged = []
    for low, high in sorted(ranges):
        if merged and low <= merged[-1][1]:
            previous, end = merged.pop()
            low, high = previous, max(end, high)
        merged.append((low, high))
    return merged


def exclude(ranges, cut):
    left, right = cut
    kept = []
    for low, high in ranges:
        if max(low, left) >= min(high, right):
            kept.append((low, high))
        else:
            if low < left:
                kept.append((low, left))
            if right < high:
                kept.append((right, high))
    return kept


def candidates(gaps, width, target):
    locations = {max(low, min(target, high-width)) for low,high in gaps if high-low >= width}
    return sorted(locations, key=lambda start: (abs(start-target), start))


def token_geometry(row, tokenizer):
    doc = row["document"]
    tokens, html = doc["tokens"]["token"], doc["tokens"]["is_html"]
    raw_starts, starts, ends, words = [], [], [], []
    prefix = doc["title"] + "\n\n"
    cursor = len(prefix)
    for index,(token,markup) in enumerate(zip(tokens,html,strict=True)):
        if markup:
            continue
        raw_starts.append(index)
        starts.append(cursor)
        words.append(token)
        cursor += len(token)
        ends.append(cursor)
        cursor += 1
    article = prefix + " ".join(words)
    query = prompt(tokenizer,article,row["question"]["text"])
    origin = query.index(article)
    packed = tokenizer(query,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
    intact = packed["input_ids"]
    witness = []
    for annotation in row["annotations"]["long_answer"]:
        i,j = annotation["start_token"], annotation["end_token"]
        if annotation["candidate_index"] >= 0 and 0 <= i < j <= len(tokens):
            first, stop = bisect_left(raw_starts,i), bisect_left(raw_starts,j)
            if first < stop:
                witness.append((starts[first],ends[stop-1]))
    offsets = packed["offset_mapping"]
    areas = union(intervals(offsets,origin,witness,len(article)).values())
    assert areas
    good = intervals(offsets,origin,[(len(prefix),len(article))],len(article))[0]
    return intact,areas,good


def matched_edit(tokenizer, intact, areas, good, aliases):
    gaps = [good]
    for area in areas:
        gaps = exclude(gaps,area)

    edited, sham, ranges = intact.copy(), intact.copy(), []
    for left,right in sorted(areas,key=lambda row: (-(row[1]-row[0]),row[0])):
        width = right-left
        selected = None
        for home in candidates(gaps,width,left):
            untouched = exclude(gaps,(home,home+width))
            donor = next((item for item in candidates(untouched,width,home)
                          if intact[item:item+width] not in (intact[left:right],intact[home:home+width])), None)
            if donor is not None:
                selected = home, donor, untouched
                break
        if selected is None:
            return "no_disjoint_sham_and_donor", None
        home, donor, untouched = selected
        replacement = intact[donor:donor+width]
        edited[left:right] = replacement
        sham[home:home+width] = replacement
        gaps = exclude(untouched,(donor,donor+width))
        ranges.append({"removed": [left,right], "sham": [home,home+width], "donor": [donor,donor+width]})

    missing, preserved = (normalize(tokenizer.decode(seq)) for seq in (edited,sham))
    if any(span_in(alias,missing) or not span_in(alias,preserved) for alias in aliases):
        return "literal_alias_check_failed", None
    views = {"ids":intact,"removed":edited,"sham":sham}
    assert len({len(x) for x in views.values()}) == 1
    return "eligible", {"edit_ranges":ranges,"views":views,"views_sha256":{k:keyed(v) for k,v in views.items()}}


def represent(row, base, tokenizer):
    tokens = row["document"]["tokens"]
    group, aliases = label(row,tokens["token"],tokens["is_html"])
    assert group == "supported"
    if not any(len(alias.split()) >= 2 for alias in aliases):
        return "single_token_alias", None
    intact, areas, good = token_geometry(row,tokenizer)
    assert len(intact) == base["input_tokens"] and keyed(intact) == base["input_sha256"]
    reason, edit = matched_edit(tokenizer,intact,areas,good,aliases)
    return reason, base | edit if edit is not None else None


def freeze(paths, model, manifest, destination, raw):
    panel = read(manifest)
    wanted = {r["supported"]["id"]:r["supported"] for r in panel["pairs"]}
    tokenizer, file = load_locked_tokenizer(model)
    assert digest(file) == panel["sha256"]["tokenizer"]
    found, rows, sources = Counter(), [], {}
    for p in paths:
        src = digest(p)
        assert src == panel["sources"][p.name]["sha256"]
        sources[p.name] = src
        for group in pq.ParquetFile(p).iter_batches(batch_size=32, columns=list(LEAVES)):
            for row in group.to_pylist():
                if row["id"] in wanted:
                    reason, processed = represent(row,wanted.pop(row["id"]),tokenizer)
                    found[reason] += 1
                    if processed is not None:
                        rows.append(processed)
    assert not wanted
    rows.sort(key=lambda r: stable(PROTOCOL+r["id"]))
    panels = [[r for r in rows if low < r["input_tokens"] <= high] for low,high in ((2048,4096),(4096,8128))]
    per_band = min(24,min(map(len,panels))//BATCH*BATCH)
    assert per_band >= 12, found
    selected = sorted((r for band in panels for r in band[:per_band]),key=lambda r:r["input_tokens"])
    write_json(raw,selected)
    write_json(destination,{"protocol":PROTOCOL,"sources":sources,"test_panel_sha256":digest(manifest),
              "fixture_sha256":digest(raw),"audit":dict(found),"eligible_per_band":list(map(len,panels)),
              "tokenizer_sha256":digest(file),"cases":[{k:v for k,v in r.items() if k != "views"} for r in selected]})
    print(dict(found), "selected", len(selected), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("path","model","manifest","destination","raw"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--additional-file", action="append", type=Path, default=[])
    a = parser.parse_args()
    freeze([a.path,*a.additional_file],a.model,a.manifest,a.destination,a.raw)
