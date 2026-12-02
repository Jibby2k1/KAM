"""Materialize only the fixed source-only Wiki/Python group-qualified windows."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from fetch_old import ROOT, RECEIPT, hash_file, require

WIDTH=513
TOKENIZER_SHA="c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
DOMAIN="KAM/E176/old-documented-article-or-repository/v1"
ANCHOR_PREFIX_BYTES=512<<10


@dataclass(frozen=True)
class Doc:
    family: str
    ordinal: int
    text: str
    norm_sha: str
    raw_sha: str
    byte_len: int


def h(raw):
    return sha256(raw).hexdigest()


def domain_key(*parts):
    return h("\x1f".join([DOMAIN,*map(str,parts)]).encode())


def write(path,data):
    with path.open("x") as stream:
        json.dump(data,stream,sort_keys=True,indent=2)
        stream.write("\n")
    path.chmod(0o600)


def norm(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def doc(family,ordinal,text):
    payload=text.encode("utf-8").replace(b"\x00",b"")
    return Doc(family,ordinal,payload.decode(),h(norm(text).encode()),h(payload),len(payload)+3)


def wiki_docs(path):
    table=pq.ParquetFile(path)
    require(table.schema_arrow.names==["text"],"Pinned wiki column changed")
    heading=re.compile(r"^\s*=\s+([^=].*?)\s+=\s*$")
    group=None
    ordinal=0
    article=[]
    for batch in table.iter_batches(columns=["text"],batch_size=2048):
        for line in batch.column(0).to_pylist():
            m=heading.match(line)
            if m:
                if group is not None:
                    yield doc("article:"+group,ordinal,"".join(article))
                    ordinal+=1
                else:
                    require(all(not s.strip() for s in article),"Wiki body before first exact top-level article")
                group=norm(m.group(1))
                article=[]
            article.append(line)
    if group is not None:
        yield doc("article:"+group,ordinal,"".join(article))


def code_docs(path):
    table=pq.ParquetFile(path)
    wanted=["repository_name","whole_func_string","language","split_name"]
    require(set(wanted)<=set(table.schema_arrow.names),"Pinned code repository boundary columns changed")
    ordinal=0
    for batch in table.iter_batches(columns=wanted,batch_size=1024):
        for item in batch.to_pylist():
            text=item["whole_func_string"]
            require(item["language"]=="python" and item["split_name"] in {"validation","valid"},
                    "Wrong publisher code validation partition")
            if text and len(text)>32:
                repo=norm(item["repository_name"])
                require(re.fullmatch(r"[^/\s]+/[^/\s]+",repo) is not None,"Missing exact repo grouping")
                yield doc("repo:"+repo,ordinal,text)
            ordinal+=1


def components(docs):
    nodes={d.family:d.family for d in docs}
    def root(key):
        while nodes[key]!=key:
            nodes[key]=nodes[nodes[key]]
            key=nodes[key]
        return key
    first={}
    for d in docs:
        p=first.setdefault(d.norm_sha,d.family)
        left,right=sorted((root(p),root(d.family)))
        nodes[right]=left
    return {key:root(key) for key in nodes}


def prefix_families(docs,groups):
    prefix=set()
    seen=set()
    bytes_=0
    for d in docs:
        if not d.text.strip() or d.norm_sha in seen:
            continue
        seen.add(d.norm_sha)
        bytes_+=d.byte_len
        prefix.add(groups[d.family])
        if bytes_>=ANCHOR_PREFIX_BYTES:
            break
    require(bytes_>=ANCHOR_PREFIX_BYTES,"Original byte-budget heuristic not supported by full source")
    return prefix,bytes_


def load_qualifying(docs,groups,tok,domain):
    chosen=defaultdict(list)
    count=Counter()
    # Plain strings only. The corpus is never executed.
    for i in range(0,len(docs),128):
        pack=docs[i:i+128]
        encoded=tok.encode_batch([d.text for d in pack],add_special_tokens=False)
        for d,result in zip(pack,encoded,strict=True):
            tokens=result.ids
            if len(tokens)<WIDTH:
                continue
            count[groups[d.family]]+=1
            chosen[groups[d.family]].append((d,np.asarray(tokens,dtype="<u4")))
    bank={}
    idx={}
    for group,items in chosen.items():
        parent,tokens=min(items,key=lambda v:domain_key(domain,"document",group,v[0].ordinal,v[0].norm_sha))
        start=min(range(0,len(tokens)-WIDTH+1,WIDTH),key=lambda v:domain_key(domain,"offset",group,parent.raw_sha,v))
        bank[group]=np.ascontiguousarray(tokens[start:start+WIDTH],dtype="<u4")
        idx[group]={"original_group":group,"member_doc_family":parent.family,"member_ordinal":parent.ordinal,
                    "doc_normalized_sha256":parent.norm_sha,"doc_raw_sha256":parent.raw_sha,
                    "start_token":start,"window_sha256":h(bank[group].tobytes())}
    return bank,idx,count


def roster_for(domain,rows,dev,held,tok):
    identities=components(rows)
    prefix,prefix_bytes=prefix_families(rows,identities)
    bank,pins,counts=load_qualifying(rows,identities,tok,domain)
    order=sorted(bank,key=lambda group:(group not in prefix,domain_key(domain,"development",group)))
    picked_dev=order[:dev]
    candidates=sorted(set(bank)-prefix-set(picked_dev),key=lambda group:domain_key(domain,"held",group))
    picked_test=candidates[:held]
    fits=len(picked_dev)==dev and len(picked_test)==held
    if fits:
        vals=[pins[k]["window_sha256"] for k in picked_dev+picked_test]
        fits=len(set(vals))==len(vals)
    capacity={"publisher_rows_or_articles":len(rows),"direct_repository_or_article_ids":len(identities),
              "normalized_duplicate_connected_groups":len(set(identities.values())),
              "qualifying_513_token_windows_group_count":len(bank),"qualifying_individual_docs":sum(counts.values()),
              "conservative_prior_prefix_groups":len(prefix),"conservative_prior_prefix_bytes":prefix_bytes,
              "qualifying_groups_in_prefix":len(prefix.intersection(bank)),
              "eligible_held_groups_after_prefix_and_development":len(candidates),"development_requested":dev,
              "held_requested":held,"passed_locked_materialization":fits}
    return capacity,bank,pins,picked_dev,picked_test


def main(out,tok_path):
    path=ROOT/"metadata-v2"/"metadata-receipt.json"
    require(hash_file(path)==RECEIPT,"Unpinned source pointer")
    receipt=json.loads(path.read_bytes())
    old=receipt["old"]["members"]
    require(hash_file(tok_path)==TOKENIZER_SHA,"Original Llama tokenizer differs")
    options=json.loads((ROOT/"metadata-plan.json").read_text())["old"]
    tok=Tokenizer.from_file(str(tok_path))
    selected={}
    for domain,reader in (("wiki",wiki_docs),("code",code_docs)):
        obj=ROOT/"old-payloads-private"/(domain+".parquet")
        require(obj.stat().st_size==old[domain]["payload_bytes"] and hash_file(obj)==old[domain]["payload_sha256"],
                "Official dataset payload differs from locked pointer")
        docs=list(reader(obj))
        if domain=="wiki":
            require(len(docs)==60,"WikiText author documented validation article count differs")
        slots=options[domain]
        prefix="article" if domain=="wiki" else "repository"
        selected[domain]=roster_for(domain,docs,slots[prefix+"_development"],slots[prefix+"_held"],tok)
    out.mkdir(mode=0o700)
    census={d:v[0] for d,v in selected.items()}
    gate=all(x["passed_locked_materialization"] for x in census.values())
    private_paths={}
    if gate:
        for phase,pick_index in (("development",3),("held",4)):
            dest=out/(phase+"-private")
            dest.mkdir(mode=0o700)
            for domain in ("wiki","code"):
                data=selected[domain]
                chosen=data[pick_index]
                payload=np.stack([data[1][g] for g in chosen])
                with (dest/(domain+".npy")).open("xb") as handle:
                    np.save(handle,payload,allow_pickle=False)
                (dest/(domain+".npy")).chmod(0o600)
                manifest=dest/(domain+"-lineage.json")
                write(manifest,[data[2][g] for g in chosen])
                private_paths[f"{domain}-{phase}"]={"npy_sha256":hash_file(dest/(domain+".npy")),
                    "lineage_sha256":hash_file(manifest),"rows":len(payload)}
    report={"study":receipt["study"],"official_publisher_validation_only":True,"independent_old_group_preflight_passed":gate,
            "capacity":census,"source_pointer_receipt_sha256":RECEIPT,"old_window_custody":private_paths,
            "historical_exact_doc_and_token_tapes_check_pending":True,"outcomes_or_models_opened":False,
            "human_facing_receipt_contains_no_groups_or_windows":True,"local_cpu_only":True,
            "registered_source_body_sha256":{d:x["payload_sha256"] for d,x in old.items()},
            "code_sha256":hash_file(Path(__file__))}
    write(out/"source-capacity.json",report)
    print(json.dumps({"passed":gate,"capacity":census},sort_keys=True))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--tokenizer",type=Path,required=True)
    a=parser.parse_args()
    main(a.out,a.tokenizer)
