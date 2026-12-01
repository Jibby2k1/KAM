"""Prepare local-only metadata categories and bind separate held references."""
from collections import Counter
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
import json

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
import qualify


def main():
    gold=BASE/"rosters-private"/"gold.json"
    raw=qualify.read(gold)
    cfg=qualify.read(BASE/"aggregate.json")
    assert qualify.digest(gold)==cfg["private_locks"]["gold.json"]
    small=qualify.read(qualify.PRE/"metadata"/"small_test_id.json")
    _,entries,counts=qualify.native_roster(small)
    meta=qualify.PRE/"metadata"
    spec=importlib.util.spec_from_file_location("page_metadata",qualify.PRE/"metadata_audit.py")
    audit=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    pages=qualify.read(meta/"table_to_page.json")
    train=set(qualify.read(meta/"train_id.json"))
    validation=set(qualify.read(meta/"val_id.json"))
    known={audit.article_key(pages[i]) for i in train|validation if i in pages}
    simple=set(qualify.data("data/simple_test_id.json"))
    source=qualify.read(BASE/"rosters-private"/"tables.json")
    result={}
    for i,(table,_,label,ordinal,_) in enumerate(entries):
        hid=sha256(table.encode()).hexdigest()
        rid=sha256(f"{hid}\0{ordinal}".encode()).hexdigest()
        grid=source[hid]["grid"]
        page="missing" if table not in pages else "known_reused" if audit.article_key(pages[table]) in known else "known_disjoint"
        result[rid]={"category":"simple" if table in simple else "complex","article_mapping":page,
                  "row_count_bin":"2_to_10" if len(grid)<=10 else "11_to_20" if len(grid)<=20 else "21_plus",
                  "column_count_bin":"1_to_4" if len(grid[0])<=4 else "5_to_8" if len(grid[0])<=8 else "9_plus"}
        assert raw[rid]["legacy_row"]==bool(i) and raw[rid]["label"]==label
    assert set(raw)==set(result)
    private=BASE/"rosters-private"
    def write(name,value):
        with (private/name).open("x") as f:
            json.dump(value,f,sort_keys=True,separators=(",",":"));f.write("\n")
    write("strata.json",result)
    write("scorer-seal.json",{"separate_gold_sha256":qualify.digest(gold),
         "majority_val_sha256":qualify.digest(BASE/"majority-val.json"),"qualified_rows":len(result),
         "strata_counts_legacy":{k:dict(Counter(v[k] for a,v in result.items() if raw[a]["legacy_row"]))
                                 for k in next(iter(result.values()))},
         "strata_sha256":qualify.digest(private/"strata.json")})


if __name__=="__main__":
    main()
