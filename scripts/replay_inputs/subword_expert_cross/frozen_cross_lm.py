"""Evaluate pinned DistilGPT-2 on the same fixed subword windows."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from transformers import GPT2LMHeadModel

from prepare import sha, write

MODELS={
    "config.json":"4ec5947c1d59fee6212cdf3b0ec1a53eac02092554c5ff0a733488cbd2c64f3a",
    "model.safetensors":"e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b",
    "tokenizer.json":"8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
}


def evaluate(root,name,device,workers):
    data=root/f"{name}.npz"
    source=json.loads((root/"source-receipt.json").read_text())
    if sha(data)!=source["sources"][name]["sha256"] or any(sha(root/"model"/p)!=v for p,v in MODELS.items()):
        raise ValueError("model or input window differs from the receipt")
    torch.set_num_threads(workers)
    model=GPT2LMHeadModel.from_pretrained(root/"model",local_files_only=True,torch_dtype=torch.float32)
    model.eval().to(device)
    w=np.load(data)["windows"]
    rows=[]
    started=time.monotonic()
    with torch.inference_mode():
        probe=torch.from_numpy(w[:1].astype(np.int64)).to(device)
        ref=model(probe[:,:128],use_cache=False).logits[:,64:]
        cut=model.lm_head(model.transformer(probe[:,:128],use_cache=False).last_hidden_state[:,64:])
        torch.testing.assert_close(ref,cut,rtol=1e-5,atol=1e-5)
        for i in range(0,len(w),8):
            x=torch.from_numpy(w[i:i+8].astype(np.int64)).to(device)
            h=model.transformer(x[:,:128],use_cache=False).last_hidden_state[:,64:]
            logits=model.lm_head(h).float()
            correct=logits.gather(-1,x[:,65:,None]).squeeze(-1)
            logprob=correct-torch.logsumexp(logits,dim=-1)
            rows.append(logprob.cpu().numpy())
    log=np.concatenate(rows).ravel()
    path=root/f"frozen-{name}.npz"
    np.savez_compressed(path,log_probs=log)
    write(root/f"frozen-{name}.json",{"model_revision":"2290a62682d06624634c1f46a6ad5be0f47f38aa",
        "model_sha256":MODELS["model.safetensors"],"held_sha256":sha(data),"predictions_sha256":sha(path),
        "nll":float(-log.astype(np.float64).mean()),"targets":len(log),
        "device":str(device),"seconds":time.monotonic()-started,"torch":torch.__version__})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("name",choices=("fit","dev","bronte","wells","thoreau"))
    p.add_argument("--device",default="cpu")
    p.add_argument("--threads",default=4,type=int)
    a=p.parse_args()
    evaluate(a.root,a.name,a.device,a.threads)
