"""Score the untouched 1.7B checkpoint on locked classic item subsets."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from bench_eval import task_summary
from commission_stronger import read, sha

TASKS = ("lambada","hellaswag","arc_easy")
BATCH = 4


def log_probs(model, raw, left, context, targets):
    end = raw.size(1)-1
    start = end-context
    positions = torch.arange(start,end,device=raw.device)[None,:]
    mask = (positions>=left[:,None]).long()
    decoded = model.model(input_ids=raw[:,start:end],position_ids=positions,
                          attention_mask=mask,use_cache=False).last_hidden_state
    return model.lm_head(decoded[:,-targets:]).float().log_softmax(-1)


@torch.inference_mode()
def options(model, arrays, task, context):
    predictions = []
    targets = arrays["bank"].shape[1]
    for lo in range(0,len(arrays["raw"]),BATCH):
        sl = slice(lo,lo+BATCH)
        raw,left,count = (torch.as_tensor(arrays[k][sl],device="cuda",dtype=torch.long)
                          for k in ("raw","start","count"))
        truth = raw[:,-targets:]
        active = torch.arange(targets,device="cuda")[None,:]<count[:,None]
        query = torch.arange(raw.size(1)-targets-1,raw.size(1)-1,device="cuda")
        assert bool((~active | (query[None,:]>=left[:,None])).all())
        lp = log_probs(model,raw,left,context,targets)
        if lo == 0:
            padding = torch.arange(raw.size(1),device="cuda")[None,:]<left[:,None]
            edited = torch.where(padding,(raw+11)%model.config.vocab_size,raw)
            changed = log_probs(model,edited,left,context,targets)
            torch.testing.assert_close(lp[active],changed[active],rtol=0,atol=3e-5)
        token_log = lp.gather(-1,truth[...,None]).squeeze(-1)
        ll = (token_log.double()*active).sum(1).cpu().numpy()
        correct = (((lp.argmax(-1)==truth) | ~active).all(1).cpu().numpy()
                   if task=="lambada" else np.ones(len(raw),dtype=bool))
        predictions.extend(zip(ll,correct,strict=True))
    return task_summary(arrays,predictions)


def run(root, task):
    verified = read(root/"CHECKPOINT_VERIFIED.json")
    bench = root/"classic_inputs"
    check = bench/"receipt.json"
    meta = read(check)
    assert meta["model"]==sha(root/"CHECKPOINT_VERIFIED.json")
    assert meta["tokenizer"]==verified["files"]["tokenizer.json"]
    path = bench/f"{task}.npz"
    entry = meta["tasks"][task]
    assert entry["sha256"]==sha(path)
    with np.load(path,allow_pickle=False) as payload:
        keys = ("raw","bank","start","count","item","option","gold","length")
        arrays = {k:payload[k] for k in keys}
    chk = root/"checkpoint"
    assert all(sha(chk/name)==h for name,h in verified["files"].items())
    model = AutoModelForCausalLM.from_pretrained(
        chk,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation="sdpa",
    ).to("cuda").eval().requires_grad_(False)
    cases = {}
    for name, context in (("short",256),("full",1023)):
        scores = options(model,arrays,task,context)
        assert sorted(map(int,scores))==entry["retained"]
        cases[name] = dict(context=context,scores=scores)
    folder = root/"classic"
    folder.mkdir(exist_ok=True)
    out = folder/f"{task}.json"
    assert not out.exists()
    temporary = out.with_suffix(".partial")
    data = dict(task=task,source=sha(check),model=sha(root/"CHECKPOINT_VERIFIED.json"),cases=cases,
                code=sha(Path(__file__)),protocol=sha(root/"STRONGER_CLASSIC.md"),
                no_32_token_string=len(entry["no_32_token_string"]),gpu=torch.cuda.get_device_name())
    temporary.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    temporary.replace(out)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("task",choices=TASKS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root,a.task)
