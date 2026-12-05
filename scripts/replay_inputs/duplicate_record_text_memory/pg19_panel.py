"""Build a held Gutenberg book tape without looking at loss or predictions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

WIDTH=129
PER_BOOK=32


def file_sha(p):
    return sha256(p.read_bytes()).hexdigest()


def build(raw, tape, target):
    manifest=json.loads((raw/"pg19-pin.json").read_text())
    assert len(manifest)==100
    seen_windows=set()
    text_hashes=set()
    role_hashes={}
    wiki_meta=json.loads((tape/"tape.safe.json").read_text())
    for role in ("train","validation","test"):
        path=tape/f"{role}-bytes.npy"
        role_hashes[role]=file_sha(path)
        assert role_hashes[role]==wiki_meta[role]["byte_array_sha256"]
        rows=np.load(path,allow_pickle=False)
        assert rows.dtype==np.uint8 and rows.shape[1]==WIDTH
        seen_windows.update(bytes(row) for row in rows)
    objects=[]
    source=[]
    rejected=0
    for i,item in enumerate(manifest):
        path=raw/"books"/f"{item['book']}.txt"
        payload=path.read_bytes()
        assert sha256(payload).hexdigest()==item["sha256"]
        if item["sha256"] in text_hashes:
            continue
        text_hashes.add(item["sha256"])
        usable=len(payload)//WIDTH
        # A fixed per-book permutation gives a uniform no-replacement draw over that book.
        seed=int.from_bytes(sha256(f"KAM-PG19-DUPLICATES-v1:{item['book']}".encode()).digest()[:8],"big")
        choices=np.random.default_rng(seed).permutation(usable)
        count=0
        for j in choices:
            k=int(j)*WIDTH
            candidate=payload[k:k+WIDTH]
            if candidate in seen_windows:
                rejected+=1
                continue
            seen_windows.add(candidate)
            objects.append(candidate)
            source.append(i)
            count+=1
            if count>=PER_BOOK:
                break
    rows=np.frombuffer(b"".join(objects),dtype=np.uint8).reshape(-1,WIDTH)
    groups=np.asarray(source,dtype=np.int32)
    assert len(set(source))>=95 and len(rows)>=3000
    target.mkdir(exist_ok=False,parents=True)
    np.save(target/"rows.npy",rows,allow_pickle=False)
    np.save(target/"groups.npy",groups,allow_pickle=False)
    report=dict(rows=len(rows),books=len(set(source)),targets=len(rows)*128,
                wiki_dependencies=role_hashes,duplicate_skips=rejected,
                book_pin=file_sha(raw/"pg19-pin.json"),
                files={k:file_sha(target/k) for k in ("rows.npy","groups.npy")})
    (target/"panel.safe.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","tape","target"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    build(a.raw,a.tape,a.target)
