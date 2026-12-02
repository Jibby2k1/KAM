"""Verify E193's exact prior-source collision and count Code candidates without writing rows."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest,sha256
import ast
import json
from pathlib import Path
import re
import sys

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


WIKI="5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
CODE="22eaacb46ed7e74d582409b85692ef63f5a43e99f9395c2eb736b5c8451422bb"
TOKENIZER="c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
SOURCE_DESIGN="68f32ea3b8984e691fe3d8ba71e5c4cee2b2f35b8ea94d73bc91263bbe07a971"
POINTER="aefaad083a6f61cab1a2aa75d233c2ea04274d206e97a4713ea884460de0ba99"
REGISTRY="f48b71f288fae32ae5dabbe27fc0a2a12f27d97284f3c4e25e8424f987ae6289"
REGISTRY_DOC="99af462ec231efd0de76a84367cce6ced7b78a0a55ba9ce363edc0454e146668"
E176_CAPACITY="473212829d0b6d0ecc1a592c5beefb89a27e4b7587e4a417389b534fef1ebdb8"
PARSER="b072aaff6386e757de1a83c251947120a4d5bfd5ff018283a48ef1fbb1bcaffc"
FETCHER="2aed1c0e180ff896840c81799d503f5f07364f40c5d866aedd678af4e9ea971f"
HEAD=re.compile(r"= [^=\s][^=]* =")
WIDTH=513


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def pin(path,expected):
    require(digest(path)==expected,"Source pin differs for "+path.name)
    return path


def checked(path,expected):
    return json.loads(pin(path,expected).read_bytes())


def old_rows(e176):
    registered=checked(e176/"old-v1/source-capacity.json",E176_CAPACITY)
    reserved=[]
    windows=set()
    for key,receipt in registered["old_window_custody"].items():
        domain,side=key.split("-")
        folder=e176/"old-v1"/(side+"-private")
        packet=checked(folder/(domain+"-lineage.json"),receipt["lineage_sha256"])
        data=np.load(pin(folder/(domain+".npy"),receipt["npy_sha256"]),allow_pickle=False)
        require(data.dtype==np.dtype("<u4") and data.shape==(receipt["rows"],WIDTH)
                and len(packet)==len(data),"Historic old source geometry differs")
        for row,entry in zip(data,packet,strict=True):
            value=sha256(row.tobytes()).hexdigest()
            require(value==entry["window_sha256"],"Historic old exact token row differs")
            windows.add(value)
            reserved.append(entry)
    require(len(reserved)==len(windows)==80,"Incomplete or duplicate E176 role registry")
    return reserved,windows


def capacity(args):
    root=args.study_root
    pin(root/"SOURCE_PROSPECTIVE.md",SOURCE_DESIGN)
    pointer=checked(root/"pointer-locked.json",POINTER)
    require(pointer["expected_sha256"]==WIKI and pointer["expected_bytes"]==732610
            and pointer["design_sha256"]==SOURCE_DESIGN
            and pointer["publisher_member"]=="wikitext-103-raw-v1/test-00000-of-00001.parquet"
            and pointer["publisher_revision"]=="b08601e04326c79dfdd32d625aee71d232d685c3",
            "E193 exact publisher body lock differs")
    raw=pin(root/"wiki-publisher-test-private.parquet",WIKI)
    require(raw.stat().st_size==pointer["expected_bytes"],"Publisher body byte count differs")
    path=pin(args.repository/"scripts/eval_kam_wikitext_full.py",REGISTRY)
    pin(args.repository/"docs/research/WIKITEXT_FULL_PERPLEXITY.md",REGISTRY_DOC)
    tree=ast.parse(path.read_text())
    literals={name.id:n.value.value for n in tree.body if isinstance(n,ast.Assign)
              and isinstance(n.value,ast.Constant) for name in n.targets if isinstance(name,ast.Name)}
    require(literals["RELEASE"]==WIKI and literals["PROTOCOL"]=="kam-wikitext103-full-strided-ppl-v1",
            "Previous complete-test exact source identity differs")
    rows=pq.read_table(raw,columns=["text"]).column("text").to_pylist()
    require(len(rows)==4358 and sum(HEAD.fullmatch(r.strip()) is not None for r in rows)==62,
            "Prior article partition rule differs")
    tokenizer=Tokenizer.from_file(str(pin(args.tokenizer,TOKENIZER)))
    complete=tokenizer.encode("\n\n".join(rows),add_special_tokens=False)
    require(len(complete.ids)-1==289075,"Complete prior raw stream target denominator differs")
    del rows,complete

    e176=args.e176
    pin(e176/"old_capacity.py",PARSER)
    pin(e176/"fetch_old.py",FETCHER)
    sys.path.insert(0,str(e176))
    from old_capacity import code_docs,components,wiki_docs

    require(len(list(wiki_docs(raw)))==62,"E176 syntax does not agree on the Wiki article denominator")
    reserved,past_windows=old_rows(e176)
    blocked_family={v[k] for v in reserved for k in ("member_doc_family","original_group")}
    blocked_norm={v["doc_normalized_sha256"] for v in reserved}
    obj=pin(e176/"old-payloads-private/code.parquet",CODE)
    require(obj.stat().st_size==30_742_555,"Code validation source does not match the E176 object size")
    docs=list(code_docs(obj))
    groups=components(docs)
    blocked_code={groups[d.family] for d in docs
                  if d.family in blocked_family or d.norm_sha in blocked_norm or groups[d.family] in blocked_family}
    counts=Counter()
    lengths=set()
    candidates=set()
    owners={}
    collided=set()
    for i in range(0,len(docs),128):
        packet=docs[i:i+128]
        tokenized=tokenizer.encode_batch([d.text for d in packet],add_special_tokens=False)
        for doc,encoded in zip(packet,tokenized,strict=True):
            ids=encoded.ids
            if len(ids)<WIDTH:
                continue
            group=groups[doc.family]
            lengths.add(group)
            if group in blocked_code:
                counts["eligible_length_docs_in_e176_component"]+=1
                continue
            for start in range(0,len(ids)-WIDTH+1,WIDTH):
                value=sha256(np.ascontiguousarray(ids[start:start+WIDTH],dtype="<u4").tobytes()).hexdigest()
                if value in past_windows:
                    counts["aligned_candidate_rows_equal_to_e176_window"]+=1
                    continue
                found=owners.setdefault(value,group)
                if found!=group:
                    collided.add(value)
                candidates.add(group)
    safe_after_shared={group for value,group in owners.items() if value not in collided}
    return {"study":"E193-source-capacity-v1","source_decision":"stop-before-candidate-materialization",
            "blocking_rule":"prior complete publisher WikiText test reservation",
            "wiki":{"required_fresh_groups":24,"publisher_rows":4358,"prior_reserved_groups":62,
                    "prior_scored_target_count_reproduced":289075,"unreserved_groups":0,
                    "same_prior_publisher_member_sha256":WIKI,
                    "previous_full_source_code_sha256":REGISTRY,"previous_full_source_registry_doc_sha256":REGISTRY_DOC,
                    "distinct_article_parsers_agree":True},
            "code":{"required_hypothetical_groups":32,"source_sha256":CODE,"publisher_docs_longer_than_text_filter":len(docs),
                    "normalized_repo_components":len(set(groups.values())),"eligible_513_token_groups_before_prior_exclusion":len(lengths),
                    "excluded_e176_component_count":len(blocked_code),"aligned_candidate_groups_after_e176_exact_checks":len(candidates),
                    "groups_retaining_at_least_one_globally_unique_aligned_candidate_window":len(safe_after_shared),
                    "same_window_multiple_code_components":len(collided),**counts,
                    "original_archive_family_and_anchor_tape_exclusion_verified":False},
            "e176_old_roles_authentication":E176_CAPACITY,"e176_exact_old_window_count":len(past_windows),
            "publisher_pointer_sha256":POINTER,"prospective_source_protocol_sha256":SOURCE_DESIGN,
            "source_verifier_sha256":digest(Path(__file__)),
            "candidate_memberships_or_token_rows_written":False,"model_outcomes_or_weights_opened":False,
            "additional_source_downloads":0,"hpg_calls":0}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for f in ("study-root","repository","e176","tokenizer","output"):
        p.add_argument("--"+f,required=True,type=Path)
    a=p.parse_args()
    result=capacity(a)
    with a.output.open("x") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print("E193 fresh Wiki articles:",result["wiki"]["unreserved_groups"],"; joint source qualification stopped.")
