"""Replay the frozen output bank with a bounded, future-free stream."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from online_bank import OnlineBank
from prepare_distant import book, detail, read, sha, write


def run(work,tokenizer,out):
    plan=read(work/"sources.json")
    assert sha(tokenizer)==plan["tokenizer"]
    tok=Tokenizer.from_file(str(tokenizer))
    roster=read(work/"held-roster.json")
    records={}
    for source_type in ("books","debates"):
        picked=[k for k,v in plan["domains"].items() if v["family"]==source_type][:2]
        for name in picked:
            row=roster[name]
            path=work/"raw"/row["raw"]
            src=detail(path,row)[0] if row["kind"]=="hansard" else book(path)
            ids=tok.encode(src,add_special_tokens=False).ids
            asserts=np.load(work/f"tape-{name}.npz",allow_pickle=False)
            seed=int.from_bytes(hashlib.sha256(("distant-dec05/"+name).encode()).digest()[:8],"big")
            start=1024 if row["kind"]=="book" else 512
            positions=np.sort(np.random.default_rng(seed).choice(np.arange(start,len(ids)),1024,replace=False))
            selected={int(pos):i for i,pos in enumerate(positions)}
            arrays={k:asserts[k] for k in ("local","full","far","outside512")}
            bank=OnlineBank()
            observed=query=0.
            total_queries=0
            max_keys=max_events=0
            for i,v in enumerate(ids):
                if i in selected:
                    row_index=selected[i]
                    for kind,records_arr in arrays.items():
                        expected=[tuple(map(int,z[:3])) for z in records_arr[row_index] if z[2]>0]
                        t=perf_counter()
                        actual=bank.query(kind,records_arr.shape[1])
                        query+=perf_counter()-t
                        assert actual==expected,(name,kind,i,actual,expected)
                        total_queries+=1
                t=perf_counter()
                bank.observe(int(v))
                observed+=perf_counter()-t
                if i % 128==0:
                    max_keys=max(max_keys,len(bank.index))
                    max_events=max(max_events,len(bank.age))
            assert max_events<=2048
            records[name]=dict(tokens=len(ids),checked_queries=total_queries,observed_seconds=observed,
                               query_seconds=query,max_observed_events=max_events,max_observed_keys=max_keys)
    write(out,dict(source=sha(work/"sources.json"),device="local Apple CPU",documents=records,
                   scope="streaming implementation parity; wall time excludes tokenization and LM inference"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","tokenizer","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.work,a.tokenizer,a.out)
