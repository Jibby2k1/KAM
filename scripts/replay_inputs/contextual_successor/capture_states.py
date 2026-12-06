"""Capture paired layer cosines on identical decoded landmarks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

LAYERS = (0,2,4,6)
MODEL = {"config.json":"4ec5947c1d59fee6212cdf3b0ec1a53eac02092554c5ff0a733488cbd2c64f3a",
         "model.safetensors":"e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


@torch.inference_mode()
def capture(run, model, domain, device):
    manifest=run/"landmark-receipt.json"
    rows=json.loads(manifest.read_text())
    if sha(run/"PROTOCOL.md") != rows["protocol"]:
        raise ValueError("protocol mismatch")
    path=run/f"landmarks-{domain}.npz"
    if sha(path)!=rows["domains"][domain]["sha256"] or any(sha(model/f)!=h for f,h in MODEL.items()):
        raise ValueError("capture inputs differ from pinned receipts")
    with np.load(path) as f:
        d=dict(f)
    network=GPT2LMHeadModel.from_pretrained(model,local_files_only=True,torch_dtype=torch.float32).to(device).eval()
    batch=256 if device.type=="cuda" else 32
    all_states=[]
    for i in range(0,len(d["window"]),batch):
        tokens=torch.from_numpy(d["window"][i:i+batch]).long().to(device)
        valid=tokens>=0
        assert valid[:,-1].all()
        states=network.transformer(tokens.clamp_min(0),attention_mask=valid,use_cache=False,
                                   output_hidden_states=True).hidden_states
        state=torch.stack([F.normalize(states[j][:,-1].float(),dim=-1) for j in LAYERS],dim=1)
        all_states.append(state.cpu().numpy())
    outputs=np.concatenate(all_states)
    expected=(len(d["window"]),len(LAYERS),network.config.n_embd)
    if outputs.shape != expected or not np.isfinite(outputs).all():
        raise ValueError("unexpected contextual state array")
    mask=d["candidate"]
    query=np.repeat(d["query"],mask.sum(-1))
    result={}
    for kind in ("keys","sham"):
        cosine=(outputs[query]*outputs[d[kind]]).sum(-1)
        full=np.zeros((*mask.shape,len(LAYERS)),dtype=np.float32)
        full[mask]=cosine
        result[kind]=full
    np.testing.assert_allclose(result["keys"][~d["replaced"]],result["sham"][~d["replaced"]],atol=0,rtol=0)
    np.testing.assert_allclose(result["keys"][...,0],result["sham"][...,0],atol=0,rtol=0)
    out=run/f"features-{domain}.npz"
    np.savez_compressed(out, **result, layers=np.asarray(LAYERS), row=d["row"],step=d["step"],
                        candidate=mask,replaced=d["replaced"])
    record={"domain":domain,"device":str(device),"torch":str(torch.__version__),"layer_indices":list(LAYERS),
            "code_sha256":sha(Path(__file__)),"model":MODEL,"input_sha256":sha(path),"sha256":sha(out)}
    (run/f"features-{domain}.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("model",type=Path)
    cli.add_argument("domain",choices=("dev","england","vanloon","washington"))
    cli.add_argument("--device",default="cpu")
    args=cli.parse_args()
    torch.set_num_threads(2)
    capture(args.run,args.model,args.domain,torch.device(args.device))
