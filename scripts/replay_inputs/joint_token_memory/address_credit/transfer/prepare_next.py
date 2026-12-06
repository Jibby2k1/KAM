"""Validate source reservation and exclude exact prefixes from prior tapes."""
import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer


def prepare(prior, study, project):
    # Load from the sealed scratch module after this entry point has been loaded.
    from bank import build
    from prepare import KEY,TARGETS,WINDOW,sha_file,token_keys
    from prepare_fresh import pool
    from train import read,write
    destination=study/"transfer"
    first=project/"transfer"

    def roster(d):
        with (d/"SOURCES.tsv").open(newline="") as f:
            rows=list(csv.reader(f,delimiter="\t"))
        return {(kind, author.casefold() if kind=="book" else doc):doc
                for kind,doc,author,_ in rows}

    named=roster(destination)
    assert len(named)==16 and set(named).isdisjoint(roster(first))
    tok=Tokenizer.from_file(str(prior/"tokenizer.json"))
    rows,source=pool(destination,tok)
    blocked=set()
    earlier={}
    candidate={k for r in rows.values() for window in r for k in token_keys(window)}
    with TemporaryDirectory() as t:
        left,right,output=[Path(t)/s for s in ("query","earlier","matched")]
        left.write_bytes(b"".join(sorted(candidate)))
        count=0
        with right.open("wb") as f:
            for label,folder in (("native",prior/"tape"),("prior_transfer",prior/"transfer_tape"),
                                 ("latest_transfer",first/"tape")):
                details=read(folder/"receipt.json")["roles"]
                for role in sorted(details):
                    input_file=folder/f"{role}.npz"
                    digest=sha_file(input_file)
                    assert digest==details[role]["sha256"]
                    earlier[f"{label}/{role}"]=digest
                    with np.load(input_file,allow_pickle=False) as x:
                        ids=x["tokens"].astype("<u2",copy=False)
                        assert ids.shape[1]==WINDOW
                        count+=len(ids)
                        f.write(ids.tobytes())
        offsets,queried,overlap=map(int,subprocess.run([prior/"exact_audit",left,right,output],
               check=True,text=True,capture_output=True).stdout.split())
        assert offsets==count*(WINDOW-KEY+1) and queried==len(candidate)
        exact=output.read_bytes()
        step=2*KEY
        assert len(exact)==overlap*step
        blocked.update(exact[i:i+step] for i in range(0,len(exact),step))

    joined={"book":[],"fr":[]}
    for group,items in sorted(rows.items()):
        added,rejected=0,0
        for window in items:
            k=token_keys(window)
            if not blocked.isdisjoint(k):
                rejected+=1
                continue
            joined[group.split("-",1)[0]].append((group,window))
            blocked.update(k)
            added+=1
            if added==64:
                break
        assert added==64,(group,added)
        source[group].update(windows=added,exact_prefix_rejections=rejected)

    tape=destination/"tape"
    tape.mkdir()
    roles={}
    for name,windows in joined.items():
        fp=tape/f"{name}.npz"
        tags,v=zip(*windows,strict=True)
        assert len(set(tags))==8 and len(tags)==512
        np.savez(fp,hosts=tags,tokens=np.stack(v))
        roles[name]=dict(groups=8,windows=len(tags),targets=len(tags)*TARGETS,sha256=sha_file(fp))
    write(tape/"receipt.json",dict(sources=source,roles=roles,roster=sha_file(destination/"SOURCES.tsv"),
        tokenizer=sha_file(prior/"tokenizer.json"),protocol=sha_file(study/"PROTOCOL.md"),
        audit=dict(earlier=earlier,earlier_offsets=offsets,candidate_prefixes=queried,exact_overlap=overlap)))
    build(tape,destination/"bank")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("prior",type=Path)
    parser.add_argument("study",type=Path)
    parser.add_argument("project",type=Path)
    a=parser.parse_args()
    prepare(a.prior,a.study,a.project)
