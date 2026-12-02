"""Independent exhaustive small counts and identities for minimal masked B8 packs."""
from math import ceil
from run_e405 import BATCH,batch_groups

size=12
for full in range(65):
    for short in range(65):
        if not (full+short):
            continue
        rows=[{"ordinal":i,"tokens":[1]*(size if i<full else size-1)} for i in range(full+short)]
        groups=list(batch_groups(rows,size,False))
        expected=max(ceil((full+short)/8),ceil(full/7))
        assert len(groups)==expected
        assert sorted(r["ordinal"] for real,_ in groups for r in real)==list(range(full+short))
        assert all(len(physical)==BATCH and any(len(r["tokens"])<size for r in physical) for _,physical in groups)
        assert all(real==physical[:len(real)] for real,physical in groups)
        assert expected==1 or 8*(expected-1)-max(0,expected-1-short)<len(rows)
        if short==0:
            again=list(batch_groups(rows,size,True))
            assert len(again)==ceil(full/8)
            assert all(all(len(r["tokens"])==size for r in physical) for _,physical in again)
print("E405 generated optimal masked batches preserve all real row identities in 4,224 shapes.")
