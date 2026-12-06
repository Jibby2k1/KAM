"""Exploratory portability repair using label-free development cosine scales."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from probe import numpy_data, outcome, sha, summarize
from score_crossing import PANELS, data_for
from score_states import centered
from train_regimes import SEEDS, STEPS, effect, prediction


def run(base,r,work):
    ref=work/"crossing.json"
    d=json.loads(ref.read_text())
    f=work/"neo-fit-lock.json"
    native=json.loads(f.read_text())
    assert sha(f)==d["native_fit"]
    summary=native["geometry"]
    comparisons=("2/4","4/8","6/12")
    scales=np.asarray([summary[j]["median_within_list_sd"] for j in comparisons])
    factor=np.clip(scales[:,0]/scales[:,1],1/128,128)
    model=base/"subword-occurrence-write/model"
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    embed=load_file(model/"model.safetensors")["transformer.wte.weight"]
    origin=json.loads((r/"fit-lock.json").read_text())
    panels={s:{} for s in SEEDS}
    parity={}
    for name in PANELS:
        inp,x,_,capture=data_for(base,r,work,name,tok,embed)
        assert capture==d["captures"][name]
        record=json.loads((work/f"neo-{name}.json").read_text())
        native_cos=numpy_data(work/f"neo-{name}.npz",record["sha256"])["cosine"].astype(np.float64)
        z=inp["neo"]
        local=z["mask"]
        rescaled=centered(native_cos*factor,local)
        # Multiplying cosine by a positive constant before centering preserves order.
        assert (factor>0).all()
        alt=np.concatenate([z["x"],rescaled],axis=-1)
        ix=np.arange(len(z["row"]))
        before=[]
        for seed in SEEDS:
            old=origin["seeds"][str(seed)]["all"]
            z["matrices"]={"lexical":x["lexical"],"full":x["neo"],"short":x["neo"],"product":x["lexical"]}
            raw=prediction(z,ix,old,STEPS[-1],"full","full")
            lexical=prediction(z,ix,old,STEPS[-1],"lexical","full")
            z["matrices"]["full"]=alt
            pred=dict(fixed=outcome(np.zeros(10),x["lexical"],z,ix),raw=raw,lexical=lexical,
                      rescaled=prediction(z,ix,old,STEPS[-1],"full","full"),
                      shuffled=prediction(z,ix,old,STEPS[-1],"full","full",True))
            out=summarize(z,pred)
            original=d["panels"]["neo_neo"][str(seed)][name]["arms"]["full"]
            assert out["arms"]["raw"]==original
            before.append(raw.shape[0])
            panels[seed][name]=out
        parity[name]=before[0]
    sections={"ecb":("ecb",),"books":("dubois","keller")}
    results={k:{ref:effect(panels,roles,("rescaled",),(ref,)) for ref in ("raw","lexical","shuffled")}
             for k,roles in sections.items()}
    return dict(scope="post hoc on opened panels; scale determined using no development outcome labels",
                crossing_sha256=sha(work/"crossing.json"),scales=scales.tolist(),multiplier=factor.tolist(),
                unchanged_restore_rows=parity,contrasts=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("regimes",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.base,a.regimes,a.work),indent=2,sort_keys=True)+"\n")
