"""Separate cache fidelity from BF16 and attention-backend effects."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM

from fit_stronger import read, sha, write
from nasa_anchored_feedback import paired
from nasa_block_restore import N
from score_nasa_natural import nll, substitutions
from stronger_receiver import native_states
from trace_crpt_anchored_stream import action_inputs, stream


@torch.inference_mode()
def run(root,source_dir,earlier,out):
    previous=read(earlier)
    certificate=root/"CHECKPOINT_VERIFIED.json"
    checkpoint=read(certificate)
    source=source_dir/"CRPT_SOURCE.json"
    tape=source_dir/"CRPT_HELD.npz"
    data=read(source)
    assert data["tape"]==sha(tape) and previous["source"]==sha(source)
    assert sha(certificate)==previous["checkpoint"]
    assert all(sha(root/"checkpoint"/k)==v for k,v in checkpoint["files"].items())
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    with np.load(tape,allow_pickle=False) as a:
        hosts=a["hosts"]
        text=torch.as_tensor(a["tokens"].astype(np.int64),device="cuda")
    half=np.asarray([data["records"][h]["half"] for h in hosts])
    _,assignment,_=substitutions(hosts,half)
    ids=[]
    for h in ("2026H1","2026H2"):
        report=min(name for name in hosts if data["records"][name]["half"]==h)
        ids.append(int(np.flatnonzero(hosts==report)[0]))
    dtype_results={}
    for name in ("bf16-default","bf16-math","fp32-math"):
        if name=="fp32-math":
            model.float()
        rows=[]
        for i in ids:
            x=text[i:i+1]
            gold=x[:,-N:]
            alternatives=action_inputs(x,text[assignment[i]:assignment[i]+1])
            ctx=nullcontext() if name=="bf16-default" else sdpa_kernel(SDPBackend.MATH)
            with ctx:
                dense=torch.stack([nll(model,native_states(model,action,action.size(1)-1,N),gold)
                                   for action in alternatives],dim=-1)
                expected,index,_,_=paired(dense)
                live=stream(model,alternatives,True)
            raw=dense[0].tolist()
            errors=[abs(v-raw[t][k]) for t,row in enumerate(live["observed"])
                    for k,v in row.items()]
            agree=sum(a==b for a,b in zip(index[0].tolist(),live["actions"],strict=True))
            rows.append(dict(report=str(hosts[i]),agree=agree,dense_loss=expected[0].tolist(),
                dense_actions=index[0].tolist(),cached_loss=live["loss"],
                cached_actions=live["actions"],errors=errors,position_work=live["input_positions"]))
        dtype_results[name]=rows
    write(out/"CRPT_STREAM_PRECISION.json",dict(source=sha(source),commission=sha(earlier),
          checkpoint=sha(certificate),code=sha(Path(__file__)),
          protocol=sha(out/"CRPT_STREAM_PRECISION.md"),results=dtype_results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","source","earlier","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run(a.root,a.source,a.earlier,a.out)
