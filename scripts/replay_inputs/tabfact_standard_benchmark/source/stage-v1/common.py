"""Minimal reversible TabFact wire shared by the independent preparation and inference stages."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
import struct

ROOT=Path(__file__).resolve().parent
INSTRUCTION="Use only the caption and table to decide whether the claim is entailed or refuted."
ORDERS=(("Entailed","Refuted"),("Refuted","Entailed"))


def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p,obj):
    with p.open("x") as f:
        json.dump(obj,f,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)
        f.write("\n")


def settings():
    return read(ROOT/"protocol.json")


def render(grid,caption,claim,order):
    a,b=ORDERS[order]
    def encode(obj):
        return json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    rows="\n".join(encode(row) for row in grid)
    return (f"{INSTRUCTION}\n\nCaption (JSON string):\n{encode(caption)}"
            f"\n\nTable (JSON arrays, first row is column headers):\n{rows}"
            f"\n\nClaim (JSON string):\n{encode(claim)}\n\nA. {a}\nB. {b}\nAnswer with A or B.")


def tokenize(tokenizer,table,claim,order):
    prompt=render(table["grid"],table["caption"],claim,order)
    text=tokenizer.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True)
    return tokenizer(text,add_special_tokens=False)["input_ids"]


def token_fingerprint(ids):
    return sha256(struct.pack(f"<{len(ids)}I",*ids)).hexdigest()


def models(plan):
    m=plan["model"]
    return [(s,m["recipe"],a) for s in m["seeds"] for a in m["arms"]]+[(0,"untouched","pretrained")]


def name(triple):
    return "-".join(map(str,triple))


def private_roster(root,seal):
    tables,claims=(read(root/f"{f}.json") for f in ("tables","claims"))
    assert all(digest(root/f"{k}.json")==seal["private_prompt_files"][f"{k}.json"] for k in ("tables","claims"))
    assert len(tables)==298 and len(claims)==1998
    assert all(set(t)=={"grid","caption"} for t in tables.values())
    assert all(set(x)=={"table","claim"} and x["table"] in tables for x in claims.values())
    return tables,claims


def encode_panel(root,tokenizer,seal,plan):
    tables,claims=private_roster(root,seal)
    p=read(root/"token-pins.json")
    assert digest(root/"token-pins.json")==seal["private_prompt_files"]["token-pins.json"]
    assert set(p)==set(claims)
    enc={}
    for key,case in claims.items():
        pair=[tokenize(tokenizer,tables[case["table"]],case["claim"],i) for i in (0,1)]
        assert all(len(t)==w["width"] and token_fingerprint(t)==w["sha256"]
                   for t,w in zip(pair,p[key],strict=True))
        assert len(pair[0])==len(pair[1])<=plan["context"]
        enc[key]=pair
    assert max(len(x) for pair in enc.values() for x in pair)==plan["maximum_width"]
    return enc


def batches(cases):
    order=sorted(cases,key=lambda k:(len(cases[k][0]),k))
    assert len(order)%2==0
    return [[(key,which,cases[key][which]) for key in order[i:i+2] for which in (0,1)]
            for i in range(0,len(order),2)]
