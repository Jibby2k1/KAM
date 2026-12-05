"""Audit the sealed PG-19 cache support without examining labels or predictions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from memory_fit import candidate_tape

root=Path(__file__).resolve().parent
local=root/"panel-local"
sealed=json.loads((local/"panel.safe.json").read_text())
for name,pin in sealed["files"].items():
    assert sha256((local/name).read_bytes()).hexdigest()==pin
prefix=np.load(local/"rows.npy",mmap_mode="r",allow_pickle=False)[:,:-1]
totals=Counter()
rng=np.random.default_rng(3758)
audits=set(rng.choice(len(prefix),24,replace=False).tolist())
torch.set_num_threads(1)
for start in range(0,len(prefix),32):
    view=prefix[start:start+32]
    features=candidate_tape(torch.from_numpy(view.copy()).long())
    available=features["available"]
    conflict=features["conflict"]
    totals["targets"]+=available.numel()
    totals["available"]+=available.sum().item()
    totals["conflicts"]+=conflict.sum().item()
    totals["unanimous"]+=(available & ~conflict).sum().item()
    totals["memory_admission_count"]+=features["mask"].sum().item()
    for j,row in enumerate(view):
        if start+j not in audits:
            continue
        for at in range(len(row)):
            candidate=[]
            for origin in range(1,max(1,at-5)):
                limit=min(6,origin+1)
                matches=0
                for offset in range(limit):
                    if row[at-offset]!=row[origin-offset]:
                        break
                    matches+=1
                if matches>=2:
                    candidate.append((matches,origin))
            candidate=sorted(candidate,reverse=True)[:8]
            valid=features["mask"][j,at]
            found=list(zip(features["lengths"][j,at,valid].int().tolist(),
                           features["offsets"][j,at,valid].tolist(),strict=True))
            assert found==candidate
            assert features["values"][j,at,valid].tolist()==[int(row[o+1]) for _,o in candidate]
            totals["reference_queries_checked"]+=1
out=dict(totals)
(root/"prefix-audit.safe.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
print(out)
