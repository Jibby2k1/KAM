"""Replicate the already frozen NASA matched-feedback update on the locked CRPT tape."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_stronger import read, sha, write
from nasa_anchored_feedback import batch_result
import nasa_anchored_feedback
from score_nasa_natural import substitutions
from trace_causal_order import batches


@torch.inference_mode()
def run(root,source_dir,nasa_anchor,out):
    source=source_dir/"CRPT_SOURCE.json"
    tape=source_dir/"CRPT_HELD.npz"
    previous=source_dir/"CRPT_FEEDBACK_RESULTS.json"
    ref=read(previous)
    data=read(source)
    assert ref["source"]==sha(source) and data["tape"]==sha(tape)
    assert read(nasa_anchor)["code"]==sha(Path(nasa_anchored_feedback.__file__))
    lock=root/"CHECKPOINT_VERIFIED.json"
    cert=read(lock)
    assert ref["checkpoint"]==sha(lock)
    assert data["tokenizer"]==cert["files"]["tokenizer.json"]
    assert all(sha(root/"checkpoint"/k)==v for k,v in cert["files"].items())
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    with np.load(tape,allow_pickle=False) as a:
        text=torch.as_tensor(a["tokens"].astype(np.int64),device="cuda")
        hosts=a["hosts"]
    halves=np.asarray([data["records"][h]["half"] for h in hosts])
    _,donor,groups=substitutions(hosts,halves)
    assert groups==ref["groups"] and len(groups)==12
    report=defaultdict(lambda:defaultdict(float))
    for sl in batches(len(text)):
        fields=batch_result(model,text[sl],text[donor[sl]])
        values=torch.stack([v.sum(-1) for v in fields.values()],dim=-1).tolist()
        for host,measure in zip(hosts[sl],values,strict=True):
            report[host]["n"]+=128
            for key,value in zip(fields,measure,strict=True):
                report[host][key]+=value
    assert sum(row["n"] for row in report.values())==12288
    for host,row in report.items():
        assert max(abs(row[k]-ref["reports"][host][k])
                   for k in ("short","recent","lexical","full_feedback","one_probe"))<1e-7
    write(out/"CRPT_ANCHORED_RESULTS.json",dict(source=sha(source),baseline=sha(previous),
          anchor=sha(nasa_anchor),code=sha(Path(__file__)),protocol=sha(out/"CRPT_ANCHORED_REPLICATION.md"),
          groups=groups,reports=report))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","nasa_anchor","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    run(a.root,a.source,a.nasa_anchor,a.out)
