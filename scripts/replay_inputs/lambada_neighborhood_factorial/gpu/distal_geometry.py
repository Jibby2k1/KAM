"""E177 causal decoder with equal-count 2x2 E180 noncontiguous key masks."""
from dataclasses import dataclass, fields, replace
from itertools import product

from common import require
from geometry import Batch, Decoder as OriginalDecoder, build as build_original, mask

LETTERS=("a","b")
MODE_PARTS={f"center_{i}_neighbors_{j}":(f"center_{i}",f"neighbors_{j}") for i,j in product(LETTERS,repeat=2)}
MODES=("full","local",*MODE_PARTS)
PARTS=("center_a","center_b","neighbors_a","neighbors_b")
PRIVATE_POS={k:k+"_key_positions" for k in PARTS}
LATE=32


@dataclass
class NeighborhoodBatch(Batch):
    restored_keys: dict
    component_keys: dict
    source_rows: tuple
    physical_width: int


def valid_source_spans(row):
    n=len(row["context"])
    spans={p:row[k] for p,k in PRIVATE_POS.items()}
    for p,keys in spans.items():
        require(isinstance(keys,list) and len(keys) in ((1,2) if p.startswith("center") else (6,)) and
                all(type(k) is int and 0<=k<n-LATE for k in keys) and keys==sorted(set(keys)),
                "Invalid protected old key list")
    a,b=(spans[p] for p in PARTS[:2])
    require(len(a)==len(b) and (n-a[-1]-1)//16==(n-b[-1]-1)//16 and
            all(x==list(range(x[0],x[-1]+1)) for x in (a,b)),
            "Exact same-bin contiguous lexical center commitment changed")
    popped=[k for row in spans.values() for k in row]
    require(len(set(popped))==len(popped),"The four source factors are not wholly disjoint")
    matches=[]
    for center in (a,b):
        expected=list(range(center[0]-3,center[0]))+list(range(center[-1]+1,center[-1]+4))
        candidates=[p for p in PARTS[2:] if spans[p]==expected]
        require(len(candidates)==1,"Exact original same-neighborhood factor missing")
        matches.append(candidates[0])
    require(len(set(matches))==2,"Both centers did not have a distinct same-neighborhood factor")
    return spans


def build(torch,rows,width,pad,device):
    original=build_original(torch,rows,width,pad,device,keep=LATE)
    spans=[valid_source_spans(r) for r in rows]
    row_indices={part:[] for part in PARTS}
    key_indices={part:[] for part in PARTS}
    for i,row in enumerate(rows):
        offset=width-len(row["context"])-len(row["target"])+1
        for part in PARTS:
            row_indices[part].extend([i]*len(spans[i][part]))
            key_indices[part].extend(offset+x for x in spans[i][part])
    components={}
    for part in PARTS:
        bits=torch.zeros_like(original.local_keys)
        ri=torch.tensor(row_indices[part],device=device,dtype=torch.long)
        ki=torch.tensor(key_indices[part],device=device,dtype=torch.long)
        bits[ri,ki]=True
        components[part]=bits
    combined={mode:original.local_keys|components[a]|components[b] for mode,(a,b) in MODE_PARTS.items()}
    return NeighborhoodBatch(*(getattr(original,f.name) for f in fields(Batch)),combined,components,tuple(rows),width)


class Decoder(OriginalDecoder):
    def hidden(self,batch,mode,override=None,stock=False):
        require(mode in MODES and (not stock or mode=="full"),"Unexpected neighborhood key route")
        if mode in ("full","local"):
            return super().hidden(batch,mode,override,stock)
        return super().hidden(replace(batch,local_keys=batch.restored_keys[mode]),"local",override,False)

    def reduce(self,logits,gold):
        nll,pred=super().reduce(logits,gold)
        require(bool(self.torch.isfinite(logits).all() & self.torch.isfinite(nll).all()),
                "Nonfinite generated or held branch logits or NLL")
        return nll,pred


def scalar_audit(torch,batch):
    for i,row in enumerate(batch.source_rows):
        width=batch.physical_width
        count=len(row["context"])
        target=len(row["target"])
        offset=width-count-target+1
        require(batch.positions[i].tolist()==[0]*offset+list(range(width-offset)),
                "True unpadded position IDs or left padding changed")
        tail_start=offset+count-LATE
        totals=set()
        for mode in MODES:
            live={"full":batch.valid,"local":batch.local_keys,**batch.restored_keys}[mode]
            key_mask=mask(torch,live)[i,0].cpu().tolist()
            parts=MODE_PARTS.get(mode,())
            extras={offset+x for p in parts for x in row[PRIVATE_POS[p]]}
            actual=[k>=(offset if mode=="full" else tail_start) or k in extras for k in range(width)]
            require(live[i].tolist()==actual and all(
                q==[j>=k and legal for k,legal in enumerate(actual)] for j,q in enumerate(key_mask)),
                "Actual all-layer allowed wire keys or causal truth table differ")
            require(all(actual[tail_start:]) and all(offset<=p<tail_start for p in extras),
                    "Recent context or previous teacher-forced gold keys changed")
            if parts:
                totals.add(len(extras))
        require(totals=={6+len(row[PRIVATE_POS["center_a"]])},"Matched old-key budget fails")
        lo=offset+count-1
        chosen=batch.target_positions[batch.target_rows==i].tolist()
        gold=batch.gold[batch.target_rows==i].tolist()
        require(chosen==list(range(lo,width)) and gold==row["target"] and
                batch.ids[i,offset:].tolist()==row["context"]+row["target"][:-1],
                "Registered carrier or scored predecessor coordinates altered")
