"""Freeze independent NASA audit report windows without loading model weights."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata

import numpy as np
from tokenizers import Tokenizer

from prepare import WINDOW, TARGETS, digest, sha_file, source_host, token_keys
from prepare_held import audit, history, pinned_tokenizer, previous_batches
from prepare_stronger_hold import entries
from readout import read, write

MIN_REPORTS = 12
PER_REPORT = 4


@dataclass
class Window:
    index: int
    boundary: int
    tokens: np.ndarray


def body(text):
    text=unicodedata.normalize("NFC",text)
    text=re.sub(r"NASA Office of Inspector General\s*IG[-‐‑–—]?[0-9–-]+\s*(?:\|\s*\d+)?", " ",text)
    text=re.sub(r"(?m)^\s*\d{1,3}\s*$","",text)
    chunks=[]
    for chunk in text.split("\n\n"):
        cleaned=" ".join(chunk.split())
        if cleaned:
            chunks.append(cleaned)
    return "\n\n".join(chunks)


def options(pages, tokenizer, fallback):
    in_order = [body(raw) for raw in pages]
    tokenized = []
    for text in in_order:
        words = text.split()
        alpha = sum(any(ch.isalpha() for ch in word) for word in words)
        if len(words) < 130 or alpha < .8*len(words):
            tokenized.append(np.empty(0,dtype="<u2"))
        else:
            tokenized.append(np.asarray(tokenizer.encode(text,add_special_tokens=False).ids,dtype="<u2"))
    result = []
    for index,page in enumerate(tokenized):
        if index < 4:
            continue
        if len(page) >= WINDOW:
            jump=(len(page)-WINDOW)//2
            result.append(Window(index,-1,page[jump:jump+WINDOW]))
        if not fallback or len(page) < 257:
            continue
        previous=tokenized[index-1]
        if len(previous)<128:
            continue
        here=min(len(page),WINDOW-128)
        needed=WINDOW-here
        if len(previous)>=needed:
            merged=np.concatenate((previous[-needed:],page[:here]))
            result.append(Window(index,needed,merged))
    return result


def select(candidates, blocked):
    used = set()
    reports = {}
    for report,run in sorted(candidates.items()):
        staged, seen_pages, hashes = [],set(),set()
        for row in run:
            keys = token_keys(row.tokens)
            unique = set(keys)
            if row.index in seen_pages or len(keys)!=len(unique):
                continue
            if any(set_.intersection(unique) for set_ in (used,hashes,blocked)):
                continue
            staged.append(row)
            seen_pages.add(row.index)
            hashes.update(unique)
            if len(staged)==PER_REPORT:
                reports[report]=staged
                used.update(hashes)
                break
    return reports


def run(out,base,prior,legacy):
    raw=out/"pages"
    extracted=raw/"EXTRACTED.json"
    catalog=out/"NASA_NATURAL_CANDIDATES.json"
    source=out/"source.json"
    snapshot=read(extracted)
    assert snapshot["source_sha256"]==sha_file(source)
    assert read(source)["candidates_sha256"]==sha_file(catalog)
    ck=read(base/"CHECKPOINT_VERIFIED.json")
    tokenizer=pinned_tokenizer(prior)
    assert sha_file(tokenizer)==ck["files"]["tokenizer.json"]
    tok=Tokenizer.from_file(str(tokenizer))
    archive=[prior.parent/n for n in ("kam_context_state_dec06_v1","kam_learned_projection_dec06_v1",
                                     "kam_complementary_dec06_v1")]
    exact,seen,seen_docs=history(prior,archive)
    study=legacy/"pretrained_address_isolation"
    for folder in ("held_tape","support_holdout/tape","factor_holdout/tape"):
        exact.update(entries(study/folder))
    exact.update(entries(base/"fresh/tape"))
    legacy_groups={}
    for folder in ("scale/tape","capacity_scale/tape","transfer/tape","next_transfer/transfer/tape",
                   "broad_transfer/tape","manual_transfer/tape","capacity_transfer/tape",
                   "utility_weighted_address/tape","temporal_policy_prose/tape",
                   "pretrained_address_isolation/joint_holdout/tape"):
        legacy_groups.update(entries(legacy/folder))
    for path,_ in (*exact.values(),*legacy_groups.values()):
        with np.load(path,allow_pickle=False) as row:
            seen.update(row["hosts"].tolist())
            if "docs" in row:
                seen_docs.update(row["docs"].tolist())
    publisher_host=source_host("https://oig.nasa.gov/audits/")
    assert digest(publisher_host).hex() not in seen and publisher_host not in seen
    same_page={}
    augmented={}
    lookup={}
    for record in snapshot["records"]:
        assert record["published"] >= "2025-01-01"
        identifier=record["id"]
        assert identifier not in seen and identifier not in seen_docs and identifier not in lookup
        pagefile=raw/record["pages_file"]
        assert sha_file(pagefile)==record["pages_sha256"]
        pages=read(pagefile)
        assert len(pages)==record["pages"]
        lookup[identifier]=record
        same_page[identifier]=options(pages,tok,False)
        augmented[identifier]=options(pages,tok,True)
    query={key for rows in augmented.values() for row in rows for key in token_keys(row.tokens)}
    blocked,check=audit(prior/"exact_audit",query,previous_batches(exact))
    chosen=select(same_page,blocked)
    fallback=len(chosen)<MIN_REPORTS
    if fallback:
        chosen=select(augmented,blocked)
    if len(chosen)<MIN_REPORTS:
        write(out/"NASA_REJECTED.json",dict(qualified=len(chosen),audit=check,
              candidates={r:len(rows) for r,rows in augmented.items()}))
        raise ValueError("insufficient independent reports")
    tokens,groups,pages,boundaries=[],[],[],[]
    for report,rows in chosen.items():
        for row in rows:
            assert row.boundary < WINDOW-257
            tokens.append(row.tokens)
            groups.append(report)
            pages.append(row.index)
            boundaries.append(row.boundary)
    tape=out/"NASA_HELD.npz"
    np.savez(tape,tokens=np.stack(tokens),hosts=groups,docs=groups,pages=pages,boundaries=boundaries)
    write(out/"NASA_SOURCE.json",dict(archive={k:v[1] for k,v in exact.items()},audit=check,legacy={k:v[1] for k,v in legacy_groups.items()},
          publisher=publisher_host,code=sha_file(Path(__file__)),tape=sha_file(tape),
          resolver=sha_file(catalog),source=sha_file(source),extraction=sha_file(extracted),
          protocol=sha_file(out/"NASA_NATURAL_TRANSFER.md"),tokenizer=sha_file(tokenizer),
          reports={r:lookup[r] for r in chosen},fallback=fallback,positions=len(tokens)*TARGETS,
          windows=len(tokens),groups=len(chosen)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("out","base","prior","legacy"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.out,a.base,a.prior,a.legacy)
