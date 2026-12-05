"""Apply frozen copy thresholds to human-adjudicated PAWS-Wiki sentence pairs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
import torch

from features import document, features, normalized
from models import indicators, scores


def multiset(value):
    return Counter(re.findall(r"[^\W_]+",normalized(value)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("payload",type=Path)
    p.add_argument("seal",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    rows=pq.read_table(a.payload,columns=["id","sentence1","sentence2","label"]).to_pylist()
    assert len(rows)==8000 and len({item["id"] for item in rows})==8000
    dev=json.loads(a.seal.read_text())
    texts=[document(item[field]) for item in rows for field in ("sentence1","sentence2")]
    pairs=[(j,j+1) for j in range(0,len(texts),2)]
    labels=np.asarray([item["label"]==1 for item in rows])
    equal=np.asarray([multiset(x["sentence1"])==multiset(x["sentence2"]) for x in rows])
    results=scores(features(texts,pairs),dev["trained"])
    results["exact"]=np.asarray([normalized(x["sentence1"])==normalized(x["sentence2"]) for x in rows])
    groups={"all":np.ones(len(labels),dtype=bool),"same_word_multiset":equal}
    report={}
    for name,mask in groups.items():
        report[name]={}
        y=labels[mask]
        for model,values in results.items():
            row=indicators(values[mask],y,dev["cuts"].get(model,.5))
            row["negatives"]=int((~y).sum())
            row["false_merge_rate"]=row["fp"]/max(1,row["negatives"])
            report[name][model]=row
    receipt=dict(stress=report,selected=dev["selected"],source=sha256(a.payload.read_bytes()).hexdigest(),
                 seal=sha256(a.seal.read_bytes()).hexdigest())
    with a.output.open("x") as f:
        json.dump(receipt,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
