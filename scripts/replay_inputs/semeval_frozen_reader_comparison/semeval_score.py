"""Score frozen role decoding on a second independently qualified source."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

HERE=Path(__file__).resolve().parent
ARMS=("literal","anonymized","identity_only")
FAMILIES=("cause-effect","instrument-agency","component-whole","message-topic")

def load(p): return json.loads(p.read_bytes())
def digest(p): return sha256(p.read_bytes()).hexdigest()

def write(p,data):
    with p.open("x") as stream:
        json.dump(data,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write("\n")

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    out=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out

class Metal:
    def __init__(self,code,model):
        cls=module("sem_metal_frozen",code).Larger
        self.reader=cls(model)
        self.runtime=self.reader.runtime

    def encode(self,text):
        codec=self.reader.tokenizer
        chat=codec.apply_chat_template([{"role":"user","content":text}],tokenize=False,
                                       add_generation_prompt=True,enable_thinking=False)
        ids=codec.encode(chat,add_special_tokens=False)
        for letter, token in zip(("A","B"),self.reader.labels.tolist(),strict=True):
            assert codec.encode(chat+letter,add_special_tokens=False)==ids+[token]
        return ids

    def quartet(self,rows):
        inputs=[self.encode(row["prompt"]) for row in rows]
        return self.reader.read(inputs),[len(x) for x in inputs]

class CUDA:
    def __init__(self,code,model):
        self.reader=module("sem_cuda_frozen",code).Reader(model)
        self.runtime=self.reader.runtime

    def quartet(self,rows):
        return self.reader.forward(rows)

def shape(one):
    assert len(one)==4
    assert all(set(row)=={"prompt","alignment"} and isinstance(row["prompt"],str) for row in one)
    assert sorted(r["alignment"] for r in one)==[-1,-1,1,1]

def bind(work):
    lock=load(work/"trial-lock.json")
    assert lock["protocol_sha256"]==digest(HERE/"protocol.json")
    assert lock["code_sha256"]==digest(Path(__file__))
    assert lock["reader_sha256"]==digest(work/"private-reader.json")
    return lock

def score(work,model,implementation,loader):
    lock=bind(work)
    assert lock["backbone_loaders_sha256"][implementation]==digest(loader)
    device=(Metal if implementation=="mlx" else CUDA)(loader,model)
    blind=load(work/"private-reader.json")
    assert set(blind)==set(FAMILIES)
    rows={}
    first=perf_counter()
    for family in FAMILIES:
        assert set(blind[family])==set(ARMS)
        cell={}
        for arm in ARMS:
            raw=[]
            pairs=blind[family][arm]
            assert len(pairs)==12
            for pair in pairs:
                sources=[]
                assert len(pair)==2
                for part in pair:
                    shape(part)
                    z,w=device.quartet(part)
                    assert z.shape==(4,2) and np.isfinite(z).all()
                    signed=[(float(a)-float(b))*r["alignment"] for (a,b),r in zip(z,part,strict=True)]
                    sources.append({"signed":signed,"tokens":list(map(int,w))})
                raw.append(sources)
            cell[arm]=raw
        rows[family]=cell
        print("Scored",family,flush=True)
    p=work/"private-scores.json"
    write(p,rows)
    write(work/"score-seal.json",{"private_scores_sha256":digest(p),"trial_lock_sha256":digest(work/"trial-lock.json"),
              "elapsed_seconds":perf_counter()-first,"runtime":device.runtime,"backend":implementation,"gold_read":False})

def counts(packs,truth):
    a=np.asarray([[v["signed"] for v in one] for one in packs],dtype=np.float64)
    g=np.asarray(truth,dtype=np.int8)
    assert a.shape==(12,2,4) and g.shape==(12,2) and np.all(g.sum(axis=1)==0) and set(g.flatten())=={-1,1}
    signed=a*g[:,:,None]
    m=signed.mean(-1)
    flags=(m>0).all(axis=1)
    lengths=[x for pair in packs for source in pair for x in source["tokens"]]
    r={"n":12,"pooled_complete_pairs":int(flags.sum()),"strict_unpooled_pairs":int((signed>0).all(axis=(1,2)).sum()),
       "source_pooled_accuracy":float((m>0).mean()),"raw_choice_accuracy":float((signed>0).mean()),
       "raw_choice_nll":float(np.logaddexp(0,-signed).mean()),"mean_tokens":mean(lengths),
       "max_tokens":max(lengths),"min_tokens":min(lengths)}
    return r,flags

def grade(work):
    lock=bind(work)
    recorded=load(work/"score-seal.json")
    assert recorded["trial_lock_sha256"]==digest(work/"trial-lock.json") and not recorded["gold_read"]
    actual=work/"private-scores.json"
    assert recorded["private_scores_sha256"]==digest(actual)
    label=work/"private-gold.json"
    assert lock["gold_sha256"]==digest(label)
    source,y=load(actual),load(label)
    assert set(source)==set(y)==set(FAMILIES)
    families={}
    flags={a:[] for a in ARMS}
    for f in FAMILIES:
        result={}
        for arm in ARMS:
            result[arm],good=counts(source[f][arm],y[f])
            flags[arm].append(good.astype(np.int8))
        families[f]=result
    indices=np.random.default_rng(744617).integers(0,12,size=(8192,4,12))
    def paired(a,b):
        diff=np.asarray(flags[a])-np.asarray(flags[b])
        temp=np.take_along_axis(diff[None,:,:],indices,axis=-1).mean((1,2))
        return {"delta":float(diff.mean()),"conditional_95_pct":np.quantile(temp,(.025,.975)).tolist()}
    body=paired("literal","identity_only")
    names=paired("anonymized","literal")
    rates={a:float(np.mean(p)) for a,p in flags.items()}
    report={"score_seal_sha256":digest(work/"score-seal.json"),"runtime":recorded["runtime"],
            "backend":recorded["backend"],"cases":48,"families":families,"pooled_pair_exact_match":rates,
            "intact_context_effect":body,"anonymization_effect":names,
            "context_use_gate_passed":rates["literal"]>=.40 and body["delta"]>=.10 and body["conditional_95_pct"][0]>0,
            "anonymized_retention_gate_passed":rates["literal"]>=.40 and names["conditional_95_pct"][0]>=-.10}
    write(work/"aggregate.json",report)
    print({"pooled_pair_exact_match":rates,"intact_context_effect":body,"anonymization_effect":names},flush=True)

def fixture():
    one={"signed":[-1,2,1,3],"tokens":[5]*4}
    two={"signed":[1,-2,-1,-3],"tokens":[7]*4}
    m,_=counts([[one,two]]*12,[[1,-1]]*12)
    assert m["pooled_complete_pairs"]==12 and m["strict_unpooled_pairs"]==0
    m,_=counts([[one,two]]*12,[[-1,1]]*12)
    assert m["pooled_complete_pairs"]==0
    print("SemEval four-view guard and strict paired grading fixtures passed.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fixture","score","grade"))
    p.add_argument("--work",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--loader",type=Path)
    p.add_argument("--backend",choices=("mlx","cuda"))
    a=p.parse_args()
    if a.phase=="fixture":
        fixture()
    elif a.phase=="score":
        score(a.work,a.model,a.backend,a.loader)
    else:
        grade(a.work)
