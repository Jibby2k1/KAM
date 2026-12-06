"""Seal publisher-distinct GovInfo report text windows before model evaluation."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from prepare import TARGETS, WINDOW, sha_file, token_keys
from prepare_held import audit, history, pick, pinned_tokenizer, previous_batches
from prepare_stronger_hold import entries
from readout import read, write

PER_HALF=12
PER_REPORT=4
CAP=12


def run(root,base,prior,legacy,nasa):
    document=root/"CRPT_ACQUIRED.json"
    material=read(document)
    assert material["sha256"]==sha_file(root/"index.xml")
    assert material["code"]==sha_file(root/"acquire_crpt_reports.py")
    cert=read(base/"CHECKPOINT_VERIFIED.json")
    tokenizer=pinned_tokenizer(prior)
    assert cert["files"]["tokenizer.json"]==sha_file(tokenizer)
    tok=Tokenizer.from_file(str(tokenizer))
    archive=[prior.parent/n for n in ("kam_context_state_dec06_v1","kam_learned_projection_dec06_v1",
                                     "kam_complementary_dec06_v1")]
    exact,seen,seen_docs=history(prior,archive)
    for folder in ("held_tape","support_holdout/tape","factor_holdout/tape"):
        exact.update(entries(legacy/"pretrained_address_isolation"/folder))
    exact.update(entries(base/"fresh/tape"))
    original=read(nasa/"NASA_SOURCE.json")
    tape=nasa/"NASA_HELD.npz"
    assert original["tape"]==sha_file(tape)
    exact[str(tape)]=(tape,original["tape"])
    others={}
    for folder in ("scale/tape","capacity_scale/tape","transfer/tape","next_transfer/transfer/tape",
                   "broad_transfer/tape","manual_transfer/tape","capacity_transfer/tape",
                   "utility_weighted_address/tape","temporal_policy_prose/tape",
                   "pretrained_address_isolation/joint_holdout/tape"):
        others.update(entries(legacy/folder))
    for path,_ in (*exact.values(),*others.values()):
        with np.load(path,allow_pickle=False) as data:
            seen.update(data["hosts"].tolist())
            if "docs" in data:
                seen_docs.update(data["docs"].tolist())
    choices={}
    lookup={}
    for record in material["records"]:
        if "text_file" not in record:
            continue
        package=record["package"]
        assert package.startswith("CRPT-119hrpt")
        assert "2026-01-01"<=record["published"]<="2026-12-06"
        path=root/"text"/record["text_file"]
        assert record["text_sha256"]==sha_file(path)
        if any(k in seen or k in seen_docs for k in (package,record["url"],record["text_sha256"])):
            continue
        vec=np.asarray(tok.encode(path.read_text(),add_special_tokens=False).ids,dtype="<u2")
        if len(vec)//WINDOW<PER_REPORT:
            continue
        number=len(vec)//WINDOW
        seed=int.from_bytes(sha256(package.encode()).digest()[:8],"little")
        order=np.random.default_rng(seed).permutation(number)[:CAP]
        choices[package]=[vec[i*WINDOW:(i+1)*WINDOW] for i in order]
        lookup[package]=record
    query={key for rows in choices.values() for row in rows for key in token_keys(row)}
    blocked,audit_result=audit(prior/"exact_audit",query,previous_batches(exact))
    selected=defaultdict(dict)
    used=set()
    for package,rows in choices.items():
        half=1+(lookup[package]["published"][5:7]>"06")
        if len(selected[half])>=PER_HALF:
            continue
        window=pick(rows,PER_REPORT,blocked,used)
        if window:
            selected[half][package]=window
    counts={key:len(value) for key,value in selected.items()}
    if counts!={1:PER_HALF,2:PER_HALF}:
        write(root/"CRPT_REJECTED.json",dict(selected=counts,audit=audit_result,
              qualifying={half:sum((s["published"][5:7]>"06")==bool(half-1)
                                   for s in lookup.values()) for half in (1,2)}))
        raise ValueError("CRPT source quota not met")
    hosts=[]
    rows=[]
    records={}
    for half,pack in sorted(selected.items()):
        for package,window in pack.items():
            records[package]=dict(lookup[package],half=f"2026H{half}")
            hosts.extend([package]*len(window))
            rows.extend(window)
    output=root/"CRPT_HELD.npz"
    np.savez(output,tokens=np.stack(rows),hosts=hosts,docs=hosts)
    write(root/"CRPT_SOURCE.json",dict(source=sha_file(document),catalog=material["sha256"],
          code=sha_file(Path(__file__)),tape=sha_file(output),audit=audit_result,groups=len(records),
          targets=len(rows)*TARGETS,tokenizer=sha_file(tokenizer),nasa=sha_file(nasa/"NASA_SOURCE.json"),
          protocol=sha_file(root/"CRPT_FEEDBACK_TRANSFER.md"),records=records,
          exact_archives=len(exact),legacy_archives=len(others)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","base","prior","legacy","nasa"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    run(a.root,a.base,a.prior,a.legacy,a.nasa)
