"""Fixed-position recent context with a blinded add-back of two distal spans."""
from dataclasses import dataclass, fields, replace

from common import require
from geometry import Batch, Decoder as OriginalDecoder, build as build_original, mask, raw_equal

MODES=("full","local","keep_a","keep_b")
PRIVATE_POS={mode:mode+"_key_positions" for mode in MODES[2:]}
LATE=32


@dataclass
class DistalBatch(Batch):
    restored_keys: dict
    source_rows: tuple
    physical_width: int


def valid_source_spans(row):
    n=len(row["context"])
    known=[]
    for field in PRIVATE_POS.values():
        positions=row[field]
        require(isinstance(positions,list) and len(positions) in (1,2) and
                all(type(p) is int and 0<=p<n-LATE for p in positions) and
                positions==list(range(positions[0],positions[-1]+1)),
                "Source mask must be a contiguous, wholly distal original 1/2-token span")
        known.append(positions)
    a,b=known
    require(len(a)==len(b) and not set(a).intersection(b) and
            (n-a[-1]-1)//16==(n-b[-1]-1)//16,
            "Source masks overlap or differ in cardinality")
    return a,b


def build(torch,rows,width,pad,device):
    original=build_original(torch,rows,width,pad,device,keep=LATE)
    spans=[valid_source_spans(r) for r in rows]
    cut={}
    for which,mode in enumerate(PRIVATE_POS):
        live=original.local_keys.clone()
        row_ids=[]
        phys=[]
        for j,row in enumerate(rows):
            offset=width-len(row["context"])-len(row["target"])+1
            row_ids.extend([j]*len(spans[j][which]))
            phys.extend(offset+x for x in spans[j][which])
        flat=(
            torch.tensor(row_ids,device=device,dtype=torch.long),
            torch.tensor(phys,device=device,dtype=torch.long),
        )
        live[flat]=True
        cut[mode]=live
    return DistalBatch(*(getattr(original,f.name) for f in fields(Batch)),cut,tuple(rows),width)


class Decoder(OriginalDecoder):
    def hidden(self,batch,mode,override=None,stock=False):
        require(mode in MODES and (not stock or mode=="full"),"Unexpected distal route")
        if mode in ("full","local"):
            return super().hidden(batch,mode,override,stock)
        return super().hidden(replace(batch,local_keys=batch.restored_keys[mode]),"local",override,False)

    def reduce(self,logits,gold):
        # The likelihood and argmax themselves use the unchanged E164 operations.
        nll,pred=super().reduce(logits,gold)
        # nonfinite logits can otherwise yield valid-looking argmax positions.
        finite=bool(self.torch.isfinite(logits).all() & self.torch.isfinite(nll).all())
        require(finite,"Nonfinite generated or held branch logits or NLL")
        return nll,pred


def scalar_audit(torch,batch):
    for i,row in enumerate(batch.source_rows):
        width=batch.physical_width
        count=len(row["context"])
        target=len(row["target"])
        offset=width-count-target+1
        expected_positions=[0]*offset+list(range(width-offset))
        require(batch.positions[i].tolist()==expected_positions,
                "Absolute unpadded positions or left padding changed")
        tail_start=offset+count-LATE
        for mode in MODES:
            if mode=="full":
                live=batch.valid
            elif mode=="local":
                live=batch.local_keys
            else:
                live=batch.restored_keys[mode]
            key_mask=mask(torch,live)[i,0].cpu().tolist()
            add={offset+x for x in row[PRIVATE_POS[mode]]} if mode in PRIVATE_POS else set()
            available=[p>=(offset if mode=="full" else tail_start) or p in add for p in range(width)]
            require(live[i].tolist()==available and all(
                query==[q>=k and eligible for k,eligible in enumerate(available)]
                for q,query in enumerate(key_mask)),
                "All-layer physical source keys or causal truth table differ")
            require(all(available[tail_start:]) and all(offset<=p<tail_start for p in add),
                    "Local context or gold tokens were altered by a distal add-back")
        lo=offset+count-1
        chosen=batch.target_positions[batch.target_rows==i].tolist()
        gold=batch.gold[batch.target_rows==i].tolist()
        require(chosen==list(range(lo,width)) and gold==row["target"] and
                batch.ids[i,offset:].tolist()==row["context"]+row["target"][:-1],
                "Original carrier or teacher-forcing targets changed")


def generated_examples(random_rows):
    for row,(a,b) in zip(random_rows,(([0],[2]),([4,5],[9,10]),([3,4],[6,7]),([1],[6])),strict=True):
        row.update(keep_a_key_positions=a,keep_b_key_positions=b)
    return random_rows
