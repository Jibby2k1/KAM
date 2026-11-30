#!/usr/bin/env python3
"""Freeze official PG-19 books and matched exposure for the live-selector continuation."""

import argparse
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from gzip import open as gzip_open
from hashlib import md5, sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from audit_kam_natural_data import digest, stable
from kam_math_kl_protocol import write_json

PROTOCOL = "kam-live-linear-scale-v1"
BUCKET = "https://storage.googleapis.com/deepmind-gutenberg/"
LISTING = "https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o"
COUNTS = {"train": 224, "validation": 50, "test": 100}
WIDTH = 2048
SCORE_WIDTH = 8192
STEPS = 1024
TARGETS = 512
EVAL_WINDOWS = 4


def acquire(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=35) as stream:
                return stream.read()
        except OSError:
            if attempt == 2:
                raise


def list_books(split):
    def request(params):
        return json.loads(acquire(LISTING + "?" + urlencode(params)))

    params = {"prefix": split + "/", "maxResults": 1000, "fields": "items(name,size,md5Hash,generation),nextPageToken"}
    packet = request(params)
    entries = packet["items"]
    while "nextPageToken" in packet:
        packet = request({**params, "pageToken": packet["nextPageToken"]})
        entries.extend(packet["items"])
    entries = [row for row in entries if row["name"].endswith(".txt")]
    if split == "train":
        assert len(entries) == 28602
        entries = [row for row in entries if 150_000 <= int(row["size"]) <= 1_500_000]
        entries.sort(key=lambda row: stable(f"{PROTOCOL}:{row['name']}"))
        entries = entries[:COUNTS[split]]
    assert len(entries) == COUNTS[split], (split,len(entries))
    return sorted(entries,key=lambda row: row["name"])


def download(work):
    source = work / "pg19-source.json"
    with ThreadPoolExecutor(max_workers=3) as pool:
        baseline = dict(zip(COUNTS,pool.map(list_books,COUNTS),strict=True))
    all_names = [Path(row["name"]).name for entries in baseline.values() for row in entries]
    assert len(set(all_names)) == sum(COUNTS.values())

    def fetch(entry):
        name=entry["name"]
        output=work / name
        data = output.read_bytes() if output.exists() else acquire(BUCKET + name + "?generation=" + entry["generation"])
        assert len(data) == int(entry["size"]) and md5(data).digest() == b64decode(entry["md5Hash"]), name
        output.write_bytes(data)
        return {**entry,"sha256":sha256(data).hexdigest()}

    for split in COUNTS:
        (work/split).mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=18) as pool:
        observed = {split:list(pool.map(fetch,entries)) for split,entries in baseline.items()}
    schemes = [{row["sha256"] for row in observed[s]} for s in COUNTS]
    assert all(not a & b for i,a in enumerate(schemes) for b in schemes[i+1:])
    write_json(source,{"protocol":PROTOCOL,"publisher_bucket":BUCKET,"partitions":observed})


def freeze(work, root, old_manifest, old_results, old_records):
    import numpy as np

    from kam_adapter_preservation import SEEDS
    from prepare_kam_live_transfer import SCORE_TOKENS
    from prepare_kam_long_sparse import load_locked_tokenizer

    codec,tokenizer_file = load_locked_tokenizer(root)
    source = work / "pg19-source.json"
    partition = json.loads(source.read_text())
    prior = {r["id"]:r["blocks"] for r in json.loads(old_manifest.read_text())["pg19"]}
    assert len(prior)==24
    old_width = SCORE_TOKENS + 1
    result = json.loads(old_results.read_text())
    assert result["input_manifest_sha256"]==digest(old_manifest)
    with gzip_open(old_records,"rt") as raw:
        records=json.load(raw)
    pins={}
    for seed in SEEDS:
        for arm in ("soft-linear","top4-linear"):
            name=f"{seed}-{arm}"
            receipt=records[f"train-{name}"]
            first=receipt["history"][0]
            assert first["step"]==64 and receipt["identity"]["seed"]==seed and receipt["identity"]["arm"]==arm
            pins[name]={"train_sha256":result["train_sha256"][f"train-{name}"],"adapter_sha256":first["adapter_sha256"]}
    assert partition["protocol"] == PROTOCOL
    text_data = {}
    for split in COUNTS:
        rows = partition["partitions"][split]
        paths=[work/row["name"] for row in rows]
        assert all(digest(path)==row["sha256"] for path,row in zip(paths,rows,strict=True))
        if split=="test":
            assert set(prior)<={p.stem for p in paths}
        meta = []
        output = work / f"{split}.u32"
        with output.open("wb") as stream:
            for at in range(0,len(paths),8):
                chunk = paths[at:at+8]
                encoded = codec([p.read_text(errors="replace") for p in chunk], add_special_tokens=False,
                                verbose=False)["input_ids"]
                for path,tokens in zip(chunk,encoded,strict=True):
                    ids=np.asarray(tokens,dtype="<u4")
                    if split=="train":
                        starts = list(range(WIDTH+1,len(ids)-WIDTH,WIDTH+1))
                        width = WIDTH
                    else:
                        width = SCORE_WIDTH
                        old = [n*old_width for n in prior.get(path.stem,())] if split=="test" else []
                        # Vary the location across a book without ever overlapping prior live-token windows.
                        starts = [i for i in range(width+1,len(ids)-width,width+1)
                                  if all(i+width+1<=s or i>=s+old_width for s in old)]
                        starts = sorted(starts,key=lambda p:stable(f"{PROTOCOL}:{split}:{path.stem}:{p}"))[:EVAL_WINDOWS]
                    offset=stream.tell()//(4*(width+1))
                    for start in starts:
                        packed=ids[start:start+width+1]
                        assert len(packed)==width+1
                        stream.write(packed.tobytes())
                    meta.append({"id":path.stem,"offset":offset,"starts":starts,"original_tokens":len(ids)})
        text_data[split]={"books":meta,"sha256":digest(output),"windows":sum(len(m["starts"]) for m in meta)}
    assert text_data["train"]["windows"]>=2*STEPS
    test=[m for m in text_data["test"]["books"] if m["starts"]]
    assert len(test)>=65 and sum(len(m["starts"]) for m in test)>=190
    assert text_data["validation"]["windows"]>=80
    write_json(work/"scale-input-lock.json",{"protocol":PROTOCOL,"pg19-source_sha256":digest(source),
        "prior_live_pg19_sha256":digest(old_manifest),"prior_receipts_sha256":digest(old_records),"checkpoint_pins":pins,
        "tokenizer_sha256":digest(tokenizer_file),"train_context":WIDTH,"score_context":SCORE_WIDTH,
        "train_steps":STEPS,"targets_per_window":TARGETS,"partitions":text_data})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    cli=p.add_subparsers(dest="stage",required=True)
    f=cli.add_parser("fetch")
    f.add_argument("work",type=Path)
    f=cli.add_parser("freeze")
    for field in ("work","root","prior_live_manifest","prior_live_results","prior_live_receipts"):
        f.add_argument(field,type=Path)
    args=p.parse_args()
    if args.stage=="fetch":
        download(args.work)
    else:
        freeze(args.work,args.root,args.prior_live_manifest,args.prior_live_results,args.prior_live_receipts)
