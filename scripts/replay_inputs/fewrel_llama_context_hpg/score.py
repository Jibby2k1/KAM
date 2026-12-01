"""Run the registered offline Llama role-context comparison on HiPerGator."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

HERE=Path(__file__).resolve().parent
ARMS=("literal","anonymized","identity_only")


def read(p):
    return json.loads(p.read_bytes())


def pin(p):
    return sha256(p.read_bytes()).hexdigest()


def save(p,x):
    with p.open("x") as f:
        json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


def series(work,file,lock):
    path=work/file
    assert pin(path)==lock["files_sha256"][file]
    return read(path)


class Reader:
    def __init__(self,location):
        import torch
        from kam_adapter_preservation import LLAMA_ID,load_registered_model,model_identity

        kind,rev,_=model_identity(location)
        assert kind==LLAMA_ID and rev=="uf-hpg-2024-04-19"
        assert torch.cuda.is_available() and "RTX PRO 6000" in torch.cuda.get_device_name()
        self.torch=torch
        self.model,self.codec=load_registered_model(location)
        self.model.requires_grad_(False)
        assert self.codec.chat_template
        labels=[self.codec.encode(a,add_special_tokens=False) for a in ("A","B")]
        assert all(len(a)==1 for a in labels) and labels[0]!=labels[1]
        self.labels=[a[0] for a in labels]
        self.runtime={"model":kind,"revision":rev,"gpu":torch.cuda.get_device_name(),
                      "torch":version("torch"),"transformers":version("transformers"),
                      "tokenizers":version("tokenizers"),"registered_model_pin":pin(location/"model-sha256.txt")}

    def tokens(self,row):
        assert set(row)=={"prompt","alignment"} and row["alignment"] in (-1,1)
        text=self.codec.apply_chat_template([{"role":"user","content":row["prompt"]}],
                                            tokenize=False,add_generation_prompt=True)
        ints=self.codec.encode(text,add_special_tokens=False)
        assert 0<len(ints)<512
        for symbol, token in zip(("A","B"),self.labels,strict=True):
            assert self.codec.encode(text+symbol,add_special_tokens=False)==ints+[token]
        return ints

    def forward(self,samples,full=False):
        torch=self.torch
        ids=[self.tokens(r) for r in samples]
        width=max(map(len,ids))
        pad=self.codec.pad_token_id
        mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x in ids],dtype=torch.long,device="cuda")
        X=torch.tensor([x+[pad]*(width-len(x)) for x in ids],dtype=torch.long,device="cuda")
        ix=(torch.arange(len(ids),device="cuda"),torch.tensor([len(x)-1 for x in ids],device="cuda"))
        with torch.inference_mode():
            if full:
                Z=self.model(input_ids=X,attention_mask=mask,use_cache=False).logits[ix]
            else:
                H=self.model.model(input_ids=X,attention_mask=mask,use_cache=False).last_hidden_state[ix]
                Z=self.model.lm_head(H)
        values=Z[:,self.labels].float().cpu().numpy()
        assert values.shape==(len(samples),2) and np.isfinite(values).all()
        return values,[len(x) for x in ids]


def infer(tool,pairs,chunk=4):
    out=[]
    source_widths=[]
    for i in range(0,len(pairs),chunk):
        bundle=pairs[i:i+chunk]
        flat=[row for pair in bundle for source in pair for row in source]
        assert len(flat)==len(bundle)*8
        raw,widths=tool.forward(flat)
        for j in range(len(bundle)):
            aligned=[]
            for k in range(2):
                lo=j*8+k*4
                result=[(float(A)-float(B))*r["alignment"] for (A,B),r in zip(raw[lo:lo+4],flat[lo:lo+4],strict=True)]
                assert sorted(r["alignment"] for r in flat[lo:lo+4])==[-1,-1,1,1]
                aligned.append(result)
            out.append(aligned)
        source_widths.extend(widths)
    return {"signed_logits":out,"tokens":[min(source_widths),max(source_widths)],"mean_tokens":mean(source_widths)}


def metrics(result,labels):
    truths=np.asarray(labels)
    assert truths.ndim==2 and truths.shape[1]==2 and np.all(truths.sum(axis=1)==0)
    scores=np.asarray(result["signed_logits"])
    assert scores.shape==(*truths.shape,4)
    signed=scores*truths[:,:,None]
    averaged=signed.mean(axis=2)
    pairs=(averaged>0).all(axis=1)
    return {"pairs":len(pairs),"correct_pooled_pairs":int(pairs.sum()),
            "correct_strict_unpooled_pairs":int((signed>0).all(axis=(1,2)).sum()),
            "point_accuracy":float((signed>0).mean()),
            "source_pooled_accuracy":float((averaged>0).mean()),
            "tied_pooled_sources":int((averaged==0).sum()),
            "binary_nll":float(np.logaddexp(0,-signed).mean()),
            "tokens":result["tokens"],"mean_tokens":result["mean_tokens"]},pairs


def canary(reader,work,lock):
    panel=series(work,"generated-reader.json",lock)
    first=panel["generic"][0][0]
    standard,_=reader.forward(first,full=True)
    reduced,_=reader.forward(first)
    changed=int((np.sign(standard[:,0]-standard[:,1])!=np.sign(reduced[:,0]-reduced[:,1])).sum())
    assert changed==0
    results={a:infer(reader,v) for a,v in panel.items()}
    gold=series(work,"generated-gold.json",lock)
    table={a:metrics(v,gold)[0] for a,v in results.items()}
    pass_gate=table["role_phrase"]["correct_pooled_pairs"]>=6
    return {"capability":table,"explicit_generated_gate_passes":pass_gate,
            "full_vocab_projection_observed_bit_matches":int((standard.view(np.uint32)==reduced.view(np.uint32)).sum()),
            "full_vocab_projection_logit_values":8,"projection_choice_or_tie_changes":changed}


def grade(work,lock,raw):
    receipt=read(work / "score-seal.json")
    assert receipt["private_scores_sha256"]==pin(raw) and not receipt["test_gold_read"]
    assert receipt["generated_gate_sha256"]==pin(work / "canary.json")
    reference=series(work,"private-natural-gold.json",lock)
    predictions=read(raw)
    family_results={}
    flags={arm:[] for arm in ARMS}
    for f,pred in predictions.items():
        family_results[f]={}
        for a in ARMS:
            summary,correct=metrics(pred[a],reference[f])
            assert summary["pairs"]==24
            family_results[f][a]=summary
            flags[a].append(correct)
    rng=np.random.default_rng(37812619)
    cells=rng.integers(0,24,size=(8192,3,24))
    comparisons={}
    for a,b in (("literal","identity_only"),("anonymized","literal")):
        delta=np.asarray(flags[a],dtype=np.int8)-np.asarray(flags[b],dtype=np.int8)
        bootstrap=np.take_along_axis(delta[None,:,:],cells,axis=-1).mean(axis=(1,2))
        comparisons[f"{a}_minus_{b}"]={"point":float(delta.mean()),"paired_ci":np.quantile(bootstrap,(.025,.975)).tolist()}
    em={a:float(np.mean(flags[a])) for a in ARMS}
    main=comparisons["literal_minus_identity_only"]
    return {"families":family_results,"pooled_pair_em":em,"paired_comparisons":comparisons,
            "intact_context_transfer_gate":em["literal"]>=.40 and main["point"]>=.10 and main["paired_ci"][0]>0,
            "score_seal_sha256":pin(work / "score-seal.json"),"naturally_scored":True}


def main(work,model):
    lock=read(work / "input-seal.json")
    execution=read(work / "execution-seal.json")
    for file,sha in execution["files_sha256"].items():
        assert pin(work / file)==sha
    tool=Reader(model)
    begin=perf_counter()
    screening=canary(tool,work,lock)
    screening["runtime"]=tool.runtime
    screening["generated_elapsed_seconds"]=perf_counter()-begin
    save(work/"canary.json",screening)
    report={"input_seal_sha256":pin(work/"input-seal.json"),
            "canary_sha256":pin(work/"canary.json"),"canary":screening,"naturally_scored":False}
    print({key:r["correct_pooled_pairs"] for key,r in screening["capability"].items()},flush=True)
    if screening["explicit_generated_gate_passes"]:
        start=perf_counter()
        panel=series(work,"private-natural-reader.json",lock)
        outputs={}
        for family,view in panel.items():
            outputs[family]={a:infer(tool,view[a]) for a in ARMS}
            print("Scored",family,flush=True)
        raw=work/"private-scores.json"
        save(raw,outputs)
        save(work/"score-seal.json",{"private_scores_sha256":pin(raw),
                                   "generated_gate_sha256":pin(work/"canary.json"),
                                   "natural_wall_seconds":perf_counter()-start,"test_gold_read":False})
        report.update(grade(work,lock,raw))
    save(work/"aggregate.json",report)


def fixture():
    good={"signed_logits":[[[1.,-1.,2.,2.],[-1.,-1.,-1.,-1.]]],"tokens":[2,4],"mean_tokens":3}
    out,_=metrics(good,[[1,-1]])
    assert out["correct_pooled_pairs"]==1 and out["correct_strict_unpooled_pairs"]==0
    bad={"signed_logits":[[[1.,1.,1.,1.],[1.,1.,1.,1.]]],"tokens":[2,4],"mean_tokens":3}
    out,_=metrics(bad,[[1,-1]])
    assert out["correct_pooled_pairs"]==0
    print("Generated polarity and complete-pair fixtures passed.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fixture","infer"))
    p.add_argument("--work",type=Path)
    p.add_argument("--model",type=Path)
    a=p.parse_args()
    if a.phase=="fixture":
        fixture()
    else:
        main(a.work,a.model)
