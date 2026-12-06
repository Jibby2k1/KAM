"""Capture identical-target native and coordinate-aligned frozen local scores."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPTNeoForCausalLM


VIEWS=("native128","aligned128","native512")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")


def run(work,model,kind,names,device):
    lock=read(work/"CAPTURE_LOCK.json")
    assert sha(Path(__file__))==lock["capture"] and sha(work/"sources.json")==lock["source"]
    assert all(sha(model/key)==expected for key,expected in lock["models"][kind].items())
    specs=read(work/"sources.json")["domains"]
    cls={"distil":GPT2LMHeadModel,"neo":GPTNeoForCausalLM}[kind]
    net=cls.from_pretrained(model,local_files_only=True,torch_dtype=torch.float32).to(device).eval()
    hardware=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"
    for name in names:
        paths=work/f"tape-{name}.npz"
        assert sha(paths)==specs[name]["sha256"]
        with np.load(paths,allow_pickle=False) as arr:
            x,y=arr["x"],arr["y"]
        assert x.shape==(specs[name]["targets"],512) and y.shape==(len(x),)
        responses={}
        times={}
        peak={}
        for view in VIEWS:
            length=512 if view=="native512" else 128
            offset=384 if view=="aligned128" else 0
            result=[]
            if device.type=="cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start=perf_counter()
            with torch.inference_mode():
                for i in range(0,len(x),32):
                    tokens=torch.as_tensor(x[i:i+32,-length:].astype(np.int64),device=device)
                    labels=torch.as_tensor(y[i:i+32,None].astype(np.int64),device=device)
                    pos=torch.arange(offset,offset+length,device=device)[None,:]
                    hidden=net.transformer(tokens,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
                    logp=net.lm_head(hidden).float().log_softmax(dim=1)
                    result.append(logp.gather(1,labels).squeeze(1).cpu().numpy())
            if device.type=="cuda":
                torch.cuda.synchronize(device)
                peak[view]=torch.cuda.max_memory_allocated(device)
            times[view]=perf_counter()-start
            responses[view]=np.concatenate(result)
        assert all(np.isfinite(v).all() for v in responses.values())
        dest=work/f"{kind}-{name}.npz"
        np.savez_compressed(dest,**responses)
        write(work/f"{kind}-{name}.json",dict(
            sha256=sha(dest),tape=sha(paths),lock=sha(work/"CAPTURE_LOCK.json"),
            targets=len(y),torch=str(torch.__version__),gpu=hardware,wall_seconds=times,peak_bytes=peak,
        ))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("kind",choices=("distil","neo"))
    p.add_argument("names",nargs="+")
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.work,a.model,a.kind,a.names,torch.device(a.device))
