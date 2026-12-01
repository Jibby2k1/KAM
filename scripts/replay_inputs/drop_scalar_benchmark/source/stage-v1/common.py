"""Shared DROP wire and exact registered reader interface."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,value):
    with path.open("x") as f:
        json.dump(value,f,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False)
        f.write("\n")


def plan():
    return read(HERE/"protocol.json")


def message(passage,question,spec):
    return f"{spec['prompt']}\n\nPassage:\n{passage}\n\nQuestion:\n{question}"


def tokens(tokenizer,passage,question,spec):
    text=tokenizer.apply_chat_template(
        [{"role":"user","content":message(passage,question,spec)}],
        tokenize=False,add_generation_prompt=True)
    return tokenizer(text,add_special_tokens=False)["input_ids"]


def token_sha(row):
    return sha256(struct.pack(f"<{len(row)}I",*row)).hexdigest()


def model_runs(spec):
    m=spec["model"]
    return [(s,m["recipe"],a) for s in m["seeds"] for a in m["arms"]]+[(0,"untouched","pretrained")]


def model_id(triple):
    return "-".join(map(str,triple))


def checked_panel(root,part,tokenizer,spec,seal):
    path=root/f"{part}-prompts.json"
    assert sha(path)==seal["panels"][part]["sha256"]
    rows=read(path)
    assert len(rows)==sum(spec["sample"][part].values())
    assert len({row["id"] for row in rows})==len(rows)
    for key,v in spec["sample"][part].items():
        assert sum(row["domain"]==key for row in rows)==v
    encoded=[]
    for row in rows:
        assert set(row)=={"id","passage","question","domain","tokens","token_sha256"}
        seq=tokens(tokenizer,row["passage"],row["question"],spec)
        assert len(seq)==row["tokens"] and token_sha(seq)==row["token_sha256"],"Prompt/tokenizer parity misses"
        assert len(seq)+spec["steps"]<=spec["context"],"Whole-passage context capacity misses"
        encoded.append(seq)
    return rows,encoded
