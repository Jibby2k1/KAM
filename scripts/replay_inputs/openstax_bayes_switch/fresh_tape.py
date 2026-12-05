"""Create frozen book-held tapes and exclude any shared prior byte window."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cache_tape import prepare,WIDTH


def hashes(rows):
    return {hashlib.sha256(row.tobytes()).hexdigest() for row in rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("documents",type=Path);p.add_argument("prior",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    candidates=json.loads(a.documents.read_text())
    seen=set()
    for role in ("train","dev","test_government","test_history"):
        seen.update(hashes(np.load(a.prior/f"{role}.npz")["windows"]))
    receipt={}
    for domain,docs in candidates.items():
        data,checks=prepare(docs,domain)
        all_rows=data["windows"]
        keep=np.array([hashlib.sha256(row.tobytes()).hexdigest() not in seen for row in all_rows])
        seen.update(hashes(all_rows[keep]))
        for name,values in data.items():
            data[name]=values[keep] if name in ("windows","chapter") else values[keep.repeat(WIDTH)]
        x=a.out/f"{domain}.npz"
        np.savez_compressed(x,**data)
        with x.open("rb") as f:
            d=hashlib.file_digest(f,"sha256").hexdigest()
        receipt[domain]={"chapters":len(set(data["chapter"])),"windows":int(keep.sum()),
                         "targets":int(keep.sum()*WIDTH),"overlap_exclusions":int((~keep).sum()),
                         "prefix_fixtures":checks,"sha256":d}
    (a.out/"tape-receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
