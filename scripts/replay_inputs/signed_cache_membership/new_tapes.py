"""Create article-disjoint WikiText and dated Congressional test tapes."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from native_tape import SPAN,TARGETS,block_keys,save,sha,write
from qualify_e243 import (ArticleParser, component_id, file_attest, group_articles,
                          parquet_rows, projection_titles, sha as digest,title_digest)

COUNTS=dict(wiki=56,crec=8)
SAMPLES=dict(wiki=32,crec=128)


def read(p):
    return json.loads(p.read_text())


def article_rows(first,second,projected):
    source=read(Path(__file__).with_name("SOURCE_LOCK_E243.json"))
    cap=source["max_source_decoded_bytes_per_shard"]
    files={f"prior_{role}":first/f"wiki-{role}.parquet" for role in ("train","validation","test")}
    files["candidate"]=second
    pins={r:file_attest(p,source["files"][r]) for r,p in files.items()}
    titles,_=projection_titles(projected,sha(projected),source)
    titles.update(title_digest(t) for t in source["additional_public_preview_title_names"])
    bodies=set()
    for r in ("prior_train","prior_validation","prior_test"):
        for a in ArticleParser(parquet_rows(files[r]),cap,keep_last=True):
            titles.add(a.title_sha)
            bodies.add(a.body_sha)
    roster=[]
    by_component={}
    earlier_domain=source["domain"].encode()+b"\0"
    for group in group_articles(list(ArticleParser(parquet_rows(second),cap,keep_last=False))):
        if any(a.title_sha in titles or a.body_sha in bodies for a in group):
            continue
        eligible=[a for a in group if len(a.body)>=129]
        if not eligible:
            continue
        ident=component_id(group)
        rep=min(eligible,key=lambda item:(item.title_sha,item.body_sha,item.raw_sha,item.ordinal))
        roster.append((digest(earlier_domain+b"roster\0"+ident),ident))
        by_component[ident]=rep
    disallowed={row[1] for row in sorted(roster)[:2*source["associated_eval_components_each"]]}
    wall=[(ident,a) for ident,a in by_component.items() if ident not in disallowed and len(a.body)>=9000]
    wall.sort(key=lambda item:digest(b"kam-signed-membership/wiki-v1\0"+item[0]))
    result=[(f"wiki-{i:02}",a.body,ident.hex()) for i,(ident,a) in enumerate(wall[:COUNTS["wiki"]+8])]
    assert len(result)>=COUNTS["wiki"]
    return result,dict(files=pins,old_selected_excluded=len(disallowed),earlier_title_projection=sha(projected),
                       qualifying_components=len(wall),reserved_titles=len(titles),reserved_bodies=len(bodies))


def old_stream(native,strong):
    for root,roles in ((native/"tape",("train","validation","test")),
                       (native/"transfer"/"tape",("book","crec")),
                       (strong/"held_tape",("book","crec"))):
        spec=read(root/"receipt.json")
        for role in roles:
            path=root/f"{role}.npz"
            assert sha(path)==spec["roles"][role]["sha256"]
            with np.load(path,allow_pickle=False) as npz:
                yield npz["raw"]


def main(root,out,first,second,projected,native,strong,scanner):
    wiki,note=article_rows(first,second,projected)
    givens=read(root/"clean-receipt.json")
    history=set()
    for folder in (native/"transfer",strong/"source"):
        history.update(read(folder/"clean-receipt.json")["documents"])
    dates=[]
    for name,info in givens["documents"].items():
        assert name not in history
        path=root/"clean"/f"{name}.txt"
        assert sha(path)==info["body_sha256"]
        dates.append((name,path.read_bytes(),info["body_sha256"]))
    pools={}
    query=set()
    for role,docs in (("wiki",wiki),("crec",dates)):
        pools[role]=[]
        for j,(ident,body,docsha) in enumerate(docs):
            start=np.arange(SPAN,len(body)-TARGETS+1,128)
            rng=np.random.default_rng(730101+j+(0 if role=="wiki" else 2000))
            chosen=rng.permutation(start)[:int(1.5*SAMPLES[role])]
            rows=[body[t-SPAN:t+TARGETS] for t in chosen]
            query.update(k for row in rows for k in block_keys(row))
            pools[role].append((ident,docsha,rows))
    with tempfile.TemporaryDirectory(prefix="kam-member-fresh-") as tmp:
        target,reference,output=(Path(tmp)/x for x in ("query","older","matches"))
        target.write_bytes(b"".join(sorted(query)))
        with reference.open("wb") as out_ref:
            for block in old_stream(native,strong):
                block.tofile(out_ref)
        log=subprocess.run([scanner,target,reference,output],check=True,text=True,capture_output=True)
        offsets,unique,overlap=map(int,log.stdout.split())
        raw=output.read_bytes()
        assert len(raw)==128*overlap and unique==len(query)
        reserved={raw[i:i+128] for i in range(0,len(raw),128)}
    out.mkdir(mode=0o700,exist_ok=False)
    roles={}
    manifest={}
    for role,docs in pools.items():
        accepted=[]
        panels=[]
        for n,(label,h,rows) in enumerate(docs):
            usable=[]
            for row in rows:
                keys=block_keys(row)
                if reserved.isdisjoint(keys):
                    reserved.update(keys)
                    usable.append((n,row))
                if len(usable)==SAMPLES[role]:
                    break
            if len(usable)!=SAMPLES[role]:
                continue
            accepted.extend(usable)
            panels.append({"id":label,"body_or_component_sha256":h,"examples":len(usable)})
            if len(panels)==COUNTS[role]:
                break
        assert len(panels)==COUNTS[role]
        roles[role]=save(out,role,accepted)
        manifest[role]=panels
    write(out/"receipt.json",dict(roles=roles,docs=manifest,source_note=note,congress=sha(root/"clean-receipt.json"),
             original=sha(native/"tape"/"receipt.json"),compared_offsets=offsets,prior_overlap=overlap,query_count=unique))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out","first","second","projected","native","strong","scanner"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    main(a.root,a.out,a.first,a.second,a.projected,a.native,a.strong,a.scanner.resolve())
