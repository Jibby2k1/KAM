"""Build a held cue cohort without opening fit weights or model results."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit import seal
from cue_source import band, select, vocabulary
from qualify_e243 import ArticleParser, component_id, group_articles, parquet_rows, sha, window_ranges

N_ARTICLES, N_MIN, N_MAX = 128, 6, 8
WIDTH = 129


def blob_hash(data):
    return sha256(data).hexdigest()


def load_tape(tape):
    path = tape/"tape.safe.json"
    raw = path.read_bytes()
    cards = json.loads(raw)
    arrays = {}
    for role in ("train","validation","test"):
        path = tape/f"{role}-bytes.npy"
        assert blob_hash(path.read_bytes()) == cards[role]["byte_array_sha256"]
        arrays[role] = np.load(path,allow_pickle=False)
        assert arrays[role].dtype == np.uint8 and arrays[role].shape[1] == WIDTH
    occupied = {sha(row.tobytes()) for a in arrays.values() for row in a}
    banks = vocabulary(arrays["train"])
    return cards, blob_hash(raw), occupied, banks


def source_reservations(root, article_by_ordinal):
    info=json.loads(Path(__file__).with_name("plans.json").read_text())
    reserved=set()
    for k,(name,digest,n) in info.items():
        raw=(root/name).read_bytes()
        assert blob_hash(raw)==digest
        if k=="e249-development":
            assert len(raw)==WIDTH*n
            dev={sha(raw[i:i+WIDTH]) for i in range(0,len(raw),WIDTH)}
            assert len(dev)==n
            continue
        rows=json.loads(raw)["entries"]
        assert len(rows)==n and len({r["article_ordinal"] for r in rows})==n
        for r in rows:
            ordinal,start=r["article_ordinal"],r["start_byte"]
            body=article_by_ordinal[ordinal].body
            assert blob_hash(body[start:start+WIDTH])==r["window_sha256"]
            reserved.add(ordinal)
    return reserved,dev,{k:{"sha256":v[1],"items":v[2]} for k,v in info.items()}


def select_components(groups,titles,bodies,reserved):
    for g in groups:
        if any(a.title_sha in titles or a.body_sha in bodies or a.ordinal in reserved for a in g):
            continue
        reps = sorted(g,key=lambda a:(-len(a.body),a.title_sha,a.body_sha,a.ordinal))
        yield sha(b"kam-oldword-held-docs-v1\0"+component_id(g)),reps[0],g


def qualify(tape,first_dir,candidate,plan_root,out):
    lock=json.loads(Path(__file__).with_name("SOURCE_LOCK_E243.json").read_text())
    caps=lock["max_source_decoded_bytes_per_shard"]
    cuts,tape_hash,occupied,banks=load_tape(tape)
    receipts={}
    titles,bodies=set(),set()
    for role in ("train","validation","test"):
        path=first_dir/f"wiki-{role}.parquet"
        receipts[role]=seal(path,lock["files"][f"prior_{role}"])
        assert receipts[role]==cuts["seals"][role]
        for a in ArticleParser(parquet_rows(path),caps,True):
            titles.add(a.title_sha)
            bodies.add(a.body_sha)
    receipts["candidate"]=seal(candidate,lock["files"]["candidate"])
    archive=list(ArticleParser(parquet_rows(candidate),caps,False))
    holds,dev,plans=source_reservations(plan_root,{a.ordinal:a for a in archive})
    components=list(group_articles(archive))
    candidates=sorted(select_components(components,titles,bodies,holds),key=lambda t:t[0])
    recent=set()
    chosen=[]
    ledger=Counter()
    ordinals=set()
    for _,rep,members in candidates:
        if any(sha(a.body[i:i+WIDTH]) in dev for a in members for i in window_ranges(a.body,WIDTH)):
            ledger["previous_development"]+=1
            continue
        rows=[]
        for row in select(rep.body,rep.ordinal,banks):
            if any(sha(v) in occupied or sha(v) in recent for v in row[4:]):
                ledger["byte_overlap"]+=1
                continue
            rows.append(row)
        unique={}
        for row in sorted(rows):
            unique.setdefault(row[0],row)
        rows=list(unique.values())[:N_MAX]
        if len(rows)<N_MIN:
            ledger["too_few_cues"]+=1
            continue
        chosen.extend(rows)
        ordinals.add(rep.ordinal)
        recent.update(sha(v) for r in rows for v in r[4:])
        if len(ordinals)==N_ARTICLES:
            break
    assert ordinals.isdisjoint(holds)
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    receipt={"tape_sha256":tape_hash,"roles":{},"source":receipts,"reserved_roles":plans,
             "source_components":len(components),"eligible_before_cue_scan":len(candidates),
             "excluded_prior_held_ordinals":len(holds),"filtered_from_evaluated_source":dict(ledger)}
    receipt["capacity_gate"]=len(ordinals)==N_ARTICLES
    if receipt["capacity_gate"]:
        path=out/"fresh.npz"
        np.savez_compressed(path,
            groups=np.array([r[1] for r in chosen],np.int32), lengths=np.array([r[2] for r in chosen],np.uint8),
            distances=np.array([r[3] for r in chosen],np.uint8),
            **{name:np.frombuffer(b"".join(r[k] for r in chosen),np.uint8).reshape(-1,WIDTH)
               for name,k in (("clean",4),("cue",5),("sham",6))})
        receipt["roles"]["fresh"]={"groups":len(ordinals),"items":len(chosen),"capacity_passed":True,
                                   "distance_band_counts":dict(Counter(band(r[3]) for r in chosen)),
                                   "wire_sha256":blob_hash(path.read_bytes())}
    (out/"cue.safe.json").write_text(json.dumps(receipt,sort_keys=True,allow_nan=False)+"\n")


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    for n in ("tape","first_dir","candidate","plan_root","out"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    qualify(a.tape,a.first_dir,a.candidate,a.plan_root,a.out)
