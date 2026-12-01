"""Execute pinned author loader and accuracy functions without importing its training stack."""
from argparse import ArgumentParser
import ast
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import qualify


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    official=qualify.PRE/"metadata"/"run_BERT.py"
    tree=ast.parse(official.read_text())
    selected={x.name:x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef))}
    def SomeExample(**kwargs):
        return SimpleNamespace(**kwargs)
    env={"DataProcessor":object,"InputExample":SomeExample,"csv":csv,"sys":sys}
    read_ast=next(x for x in selected["DataProcessor"].body
                  if isinstance(x,ast.FunctionDef) and x.name=="_read_tsv")
    assert [type(x).__name__ for x in read_ast.decorator_list]==["Name"]
    read_ast.decorator_list=[]
    exec(compile(ast.Module(body=[read_ast,selected["QqpProcessor"],selected["simple_accuracy"]],type_ignores=[]),
                 str(official),"exec"),env)
    path=ROOT/"author-data-private"/"processed_datasets"/"tsv_data_horizontal"/"small_test.tsv"
    source=env["_read_tsv"](None,path)
    proc=env["QqpProcessor"]()
    rows=proc._create_examples(source,"small_test")
    native=list((row.guid.split("-",1)[1],row.text_b,int(row.label)) for row,_ in rows)
    identifiers=qualify.read(qualify.PRE/"metadata"/"small_test_id.json")
    full,replay,versions=qualify.official_tsv(identifiers)
    assert native==replay and len(full)-len(native)==1 and len({k for k,_,_ in replay})==298
    assert proc.get_labels()==["0","1"]
    import numpy as np
    x=np.array([0,1,0,1,1])
    y=np.array([0,0,0,1,0])
    fixed=env["simple_accuracy"](x,y)
    assert fixed==.60
    assert qualify.exact_accuracy([-2,0,-3,4,+.1],list(map(int,y)))==fixed
    counts={"official_code_sha256":qualify.digest(official),"registered_legacy_rows":len(native),
       "full_released_rows":len(full),"history_metadata_small_totals":versions,
       "strictly_verified_multiset_and_row_order":True,"all_tables":298,
       "legacy_binary_counts":dict(Counter(lbl for _,_,lbl in native)),
       "released_binary_counts":dict(Counter(lbl for _,_,lbl in full)),
       "historical_micro_accuracy_fixture":float(fixed),"mirrored_semantic_micro_accuracy_fixture":True,
       "model_runs":0}
    with args.out.open("x") as f:
        json.dump(counts,f,sort_keys=True,indent=2);f.write("\n")


if __name__=="__main__":
    main()
