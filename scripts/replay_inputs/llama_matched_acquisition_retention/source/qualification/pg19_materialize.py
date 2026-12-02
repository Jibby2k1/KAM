"""Bounded generation-pinned source data; no checkpoint/model access."""
from argparse import ArgumentParser
from base64 import b64decode
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import re
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from tokenizers import Tokenizer

from fetch_old import ROOT, RECEIPT, hash_file, require
from metadata import CATALOGING, PRIOR
from old_capacity import TOKENIZER_SHA, WIDTH, h, norm, write

KEY="KAM/E176/PG19/fresh-content-513/v1"
BYTES=83_000_000
SCALE=Path("/private/tmp/kam-day-nov30/selector-scale/pg19")


def read(p):
    return json.loads(p.read_bytes())


def rank(*rest):
    return h("\x1f".join([KEY,*map(str,rest)]).encode())


class FetchFailure(ValueError):
    pass


class Budget:
    def __init__(self,n):
        self.cap=n
        self.used=0
        self.lock=Lock()

    def reserve(self,n):
        with self.lock:
            require(self.used+n<=self.cap,"Fixed PG-19 body cap exhausted")
            self.used+=n


def fetch(meta, where, budget):
    name=meta["name"]
    generation=meta["generation"]
    require(re.fullmatch(r"train/[0-9]+\.txt",name) is not None and generation.isdigit(),
            "Unlocked PG-19 object identity")
    limit=int(meta["size"])
    path=where/Path(name).name
    if not path.exists():
        budget.reserve(limit)
        url="https://storage.googleapis.com/deepmind-gutenberg/"+name+"?generation="+generation
        try:
            with urlopen(Request(url,headers={"Accept-Encoding":"identity"}),timeout=40) as answer:
                expected=answer.headers.get("Content-Length")
                require(answer.status==200 and (expected is None or int(expected)==limit),"Public generation size changed")
                got=answer.read(limit)
        except (HTTPError,URLError,TimeoutError):
            raise FetchFailure("immutable_publisher_object_unavailable") from None
        if len(got)!=limit or md5(got,usedforsecurity=False).digest()!=b64decode(meta["md5Hash"]):
            raise FetchFailure("immutable_publisher_length_or_md5_mismatch")
        with path.open("xb") as handle:
            handle.write(got)
        path.chmod(0o600)
    got=path.read_bytes()
    if len(got)!=limit or md5(got,usedforsecurity=False).digest()!=b64decode(meta["md5Hash"]):
        raise FetchFailure("local_publisher_object_behind_commitment")
    return got


def old_catalog():
    spec=spec_from_file_location("e160_source_catalog",CATALOGING)
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    known,pins,_=mod.reserve(Path("/private/tmp"))
    existing=mod.candidates(Path("/private/tmp"))
    e160=read(PRIOR/"private-source-v1"/"cached-catalog.json")
    require(e160["prior_span_manifest_sha256"]==pins,"Previous reserve bodies departed prior map")
    official=defaultdict(list)
    for panel in e160["catalog"].values():
        for row in panel:
            item=Path(row["object_name"])
            meta={"raw":None,"size":row["publisher_size_bytes"],"md5":row["publisher_md5_b64"]}
            official[item.stem].append((Path("/private/tmp")/row["local_path"],meta))
    source=read(SCALE/"pg19-source.json")
    locked=read(SCALE/"scale-input-lock.json")
    require(hash_file(SCALE/"pg19-source.json")==locked["pg19-source_sha256"],"Older scaled publisher identity changed")
    for panel in source["partitions"].values():
        for row in panel:
            name=Path(row["name"])
            official[name.stem].append((SCALE/name,{"raw":row["sha256"],"size":int(row["size"]),"md5":row["md5Hash"]}))
    for k,vals in known.items():
        expected={x["raw_sha256"] for x in vals if x["raw_sha256"] is not None}
        if expected:
            require(len(expected)==1,"Older verified publisher body hash is inconsistent")
            raw=next(iter(expected))
            for _,p in existing.get(k+".txt",[]):
                official[k].append((p,{"raw":raw,"size":None,"md5":None}))
    blocked=set(known)
    blocked.update(Path(row["object_name"]).stem for panel in e160["catalog"].values() for row in panel)
    known_bodies={}
    raw_hashes=set()
    norm_hashes=set()
    for name in sorted(blocked):
        for path,meta in official[name]:
            if not path.is_file():
                continue
            data=path.read_bytes()
            if meta["size"] is not None and len(data)!=meta["size"]:
                continue
            if meta["md5"] is not None and md5(data,usedforsecurity=False).digest()!=b64decode(meta["md5"]):
                continue
            carry=h(data)
            if meta["raw"] is not None and carry!=meta["raw"]:
                continue
            raw_hashes.add(carry)
            norm_hashes.add(h(norm(data.decode("utf-8",errors="replace")).encode()))
            known_bodies[name]=(path,carry)
            break
    return blocked,known,known_bodies,raw_hashes,norm_hashes


def material(args):
    meta=ROOT/"metadata-v2"/"metadata-receipt.json"
    require(hash_file(meta)==RECEIPT,"E176 frozen metadata did not match")
    base=read(meta)
    old_pass=read(ROOT/"old-v1"/"source-capacity.json")
    require(old_pass["independent_old_group_preflight_passed"] and not old_pass["outcomes_or_models_opened"],
            "Frozen old-domain capacity gate failed")
    roster=ROOT/"metadata-v2"/"pg19-candidates-private.json"
    require(hash_file(roster)==base["pg19"]["private_immutable_candidate_roster_sha256"],"Frozen PG-19 candidates changed")
    candidates=read(roster)
    require(hash_file(args.tokenizer)==TOKENIZER_SHA,"Registered Llama tokenizer changed")
    tok=Tokenizer.from_file(str(args.tokenizer))
    blocked,_,known_bodies,prior_raw,prior_norm=old_catalog()
    require(len(blocked)==base["pg19"]["blocked_author_IDs_unique"],"Prior blocked author book roster changed")
    dest=args.out
    dest.mkdir(mode=0o700)
    originals=dest/"raw-generation-private"
    originals.mkdir(mode=0o700)
    budget=Budget(BYTES)
    opened={}
    selected={}
    reasons=Counter()
    seen_raw=set(prior_raw)
    seen_norm=set(prior_norm)
    seen_windows=set()
    for role in ("fit","development","held"):
        pick=candidates[role]
        initial=pick["primary"]
        require(all(Path(x["name"]).stem not in blocked for x in initial+pick["reserve"]),
                "Original PG-19 publication or author ID repeated")
        def download(entry):
            try:
                return fetch(entry,originals,budget)
            except FetchFailure as exc:
                return str(exc)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results=list(pool.map(download,initial))
        selected[role]=[]
        opened[role]={}
        for i,entry in enumerate(initial+pick["reserve"]):
            if len(selected[role])==len(initial):
                break
            data=results[i] if i<len(initial) else download(entry)
            if isinstance(data,str):
                reasons[data]+=1
                continue
            raw=h(data)
            text=data.decode("utf-8",errors="replace")
            norm_sha=h(norm(text).encode())
            if raw in seen_raw or norm_sha in seen_norm:
                reasons["raw_or_normalized_prior_or_cross_role_duplicate"]+=1
                continue
            tokens=np.asarray(tok.encode(text,add_special_tokens=False).ids,dtype="<u4")
            count=2 if role=="fit" else 1
            book=entry["name"]
            order=sorted(range(0,len(tokens)-WIDTH+1,WIDTH),key=lambda v:rank(role,book,v))
            chosen=[]
            local=set()
            for point in order:
                window=tokens[point:point+WIDTH]
                window_sha=h(window.tobytes())
                if window_sha in seen_windows or window_sha in local:
                    continue
                chosen.append((point,window,window_sha))
                local.add(window_sha)
                if len(chosen)==count:
                    break
            if len(chosen)!=count:
                reasons["not_enough_unique_fixed_width_book_windows"]+=1
                continue
            seen_raw.add(raw)
            seen_norm.add(norm_sha)
            seen_windows.update(local)
            selected[role].append((book,chosen))
            opened[role][book]={"publisher_generation":entry["generation"],"publisher_md5":entry["md5Hash"],
                               "publisher_bytes":len(data),"raw_sha256":raw,"normalized_sha256":norm_sha,
                               "windows":[{"start_token":q,"window_sha256":d} for q,_,d in chosen]}
        require(len(selected[role])==len(initial),"Precommitted source reserves exhausted before a matched book roster")
    outputs={}
    for role in ("fit","development","held"):
        side=dest/(("fit-dev" if role!="held" else "held")+"-private")
        side.mkdir(mode=0o700,exist_ok=True)
        p=side/(role+".npy")
        array=np.stack([window for _,rows in selected[role] for _,window,_ in rows])
        require(array.shape==(len(selected[role])*(2 if role=="fit" else 1),513),"E176 shape mismatch")
        with p.open("xb") as handle:
            np.save(handle,array,allow_pickle=False)
        p.chmod(0o600)
        lineage=side/(role+"-lineage.json")
        write(lineage,opened[role])
        outputs[role]={"books":len(selected[role]),"windows":len(array),
                       "npy_sha256":hash_file(p),"lineage_sha256":hash_file(lineage)}
    report={"study":base["study"],"scope":"publisher train identities held at study level",
            "metadata_receipt_sha256":RECEIPT,"roster_metadata_sha256":hash_file(roster),
            "weight_or_outcomes_read":False,"source_sha256":hash_file(Path(__file__)),
            "prior_blocked_author_id_count":len(blocked),"prior_authenticated_original_book_bodies":len(known_bodies),
            "no_shared_known_author_ids":True,"no_exact_raw_or_normalized_duplicate_on_verified_bodies":True,
            "prior_anchor_raw_tape_audit_pending":True,"reserved_transfer_bytes":budget.used,
            "actual_retained_generation_files_bytes":sum(p.stat().st_size for p in originals.glob("*.txt")),
            "failure_and_objective_replacement_reasons":dict(reasons),"panels":outputs}
    write(dest/"source-materialization.json",report)
    print("E176 PG-19 matching source-only materialization completed.",{k:v["books"] for k,v in outputs.items()})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    material(p.parse_args())
