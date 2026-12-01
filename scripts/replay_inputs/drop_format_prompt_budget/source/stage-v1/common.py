"""Shared E153 whole-passage prompts and token fingerprints."""
from hashlib import file_digest,sha256
import json
from pathlib import Path
import struct

ROOT=Path(__file__).resolve().parent


def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p,value):
    with p.open("x") as f:
        json.dump(value,f,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)
        f.write("\n")


def plan():
    return read(ROOT/"protocol.json")


def models(config):
    m=config["model"]
    return [(x,m["recipe"],y) for x in m["seeds"] for y in m["arms"]]+[(0,"untouched","pretrained")]


def ident(triple):
    return "-".join(map(str,triple))


def ids(tokenizer,p,q,instruction):
    content=f"{instruction}\n\nPassage:\n{p}\n\nQuestion:\n{q}"
    text=tokenizer.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True)
    return tokenizer(text,add_special_tokens=False)["input_ids"]


def token_sha(seq):
    return sha256(struct.pack(f"<{len(seq)}I",*seq)).hexdigest()


def encode_panel(root,part,tokenizer,spec,seal):
    path=root/f"{part}-prompts.json"
    assert sha(path)==seal["panels"][part]["sha256"]
    rows=read(path)
    schema={"id","passage","question","domain","token_pins"}
    assert len(rows)==sum(spec["source_layout"][part].values())
    assert len({x["id"] for x in rows})==len(rows)
    assert all(set(x)==schema for x in rows)
    for d,n in spec["source_layout"][part].items():
        assert sum(x["domain"]==d for x in rows)==n
    encoded={}
    for variant,text in spec["wording"].items():
        bank=[]
        for row in rows:
            seq=ids(tokenizer,row["passage"],row["question"],text)
            p=row["token_pins"][variant]
            assert len(seq)==p["width"] and token_sha(seq)==p["sha256"]
            assert len(seq)+spec["decode"]<=spec["context"]
            bank.append(seq)
        encoded[variant]=bank
    assert max(len(p) for bank in encoded.values() for p in bank)==seal["panels"][part]["max_prompt_width"]
    return rows,encoded


def batch_order(src,batch):
    ranks=sorted(range(len(src)),key=lambda i:(len(src[i]),i))
    assert len(ranks)%batch==0
    return [ranks[i:i+batch] for i in range(0,len(ranks),batch)]
