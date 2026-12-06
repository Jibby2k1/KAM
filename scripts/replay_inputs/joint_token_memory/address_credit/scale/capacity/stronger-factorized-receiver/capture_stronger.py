"""Capture only the probabilities a receiver can use, without raw token or text output."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from commission_stronger import read, sha
from stronger_receiver import StrongerReceiver, native_states

SEEDS = (220517, 220531, 220549)
BATCH = 8


def compact(lp, cache, target):
    tokens = torch.cat((target[..., None], cache["new"], cache["old"]), -1)
    # The first occurrence preserves equality of duplicate IDs and maps the target to 0.
    slot = (tokens[..., None] == tokens[..., None, :]).to(torch.uint8).argmax(-1)
    result = {k:cache[k] for k in ("new_w","valid","old_w")}
    split = 1+cache["new"].shape[-1]
    result["new"] = slot[..., 1:split].to(torch.uint8)
    result["old"] = slot[..., split:].to(torch.uint8)
    return dict(lp=lp.gather(-1,tokens), **result)


@torch.inference_mode()
def run(root, prior, role):
    verified_path = root / "CHECKPOINT_VERIFIED.json"
    qual = read(root / "STRONGER_QUALIFIED.json")
    verified = read(verified_path)
    assert qual["checkpoint_receipt"] == sha(verified_path)
    assert qual["receiver"] == sha(root/"stronger_receiver.py")
    checkpoint = root/"checkpoint"
    assert all(sha(checkpoint/k)==h for k,h in verified["files"].items())
    tape, bank = prior/"tape", prior/"bank"
    tr, br = read(tape/"receipt.json"), read(bank/"receipt.json")
    assert tr["tokenizer_bytes"] == verified["files"]["tokenizer.json"]
    assert sha(tape/"receipt.json") == br["tape"]
    tape_path, bank_path = tape/f"{role}.npz", bank/f"{role}.npy"
    assert sha(tape_path) == tr["roles"][role]["sha256"]
    assert sha(bank_path) == br["roles"][role]["hash"]
    with np.load(tape_path, allow_pickle=False) as rows:
        raw = rows["tokens"]
        groups = rows["hosts"]
    addresses = np.load(bank_path, allow_pickle=False, mmap_mode="r")
    assert len(raw) == len(addresses) and len(set(groups)) == tr["roles"][role]["hosts"]
    targets = addresses.shape[1]
    whole = raw.shape[1]-1
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda").eval().requires_grad_(False)
    heads = {seed:StrongerReceiver(model.config.hidden_size,"factorized",seed,False).to("cuda").eval()
             for seed in SEEDS}
    data = {}
    for i in range(0,len(raw),BATCH):
        text = torch.as_tensor(raw[i:i+BATCH], device="cuda", dtype=torch.long)
        addr = torch.as_tensor(addresses[i:i+BATCH].astype(np.int64), device="cuda")
        y = text[:, -targets:]
        states = native_states(model,text,256,targets)
        lp = model.lm_head(states).float().log_softmax(-1)
        full = model.lm_head(native_states(model,text,whole,targets)).float().log_softmax(-1)
        data.setdefault("full", []).append(full.gather(-1,y[...,None]).squeeze(-1).cpu().numpy())
        emb = model.get_input_embeddings()(text)
        for seed, head in heads.items():
            cache = head.cache(text,addr,states,emb)
            params = compact(lp,cache,y)
            if i == 0:
                small = {k:v for k,v in params.items() if k!="lp"}
                for name in ("new","old"):
                    small[name] = small[name].long()
                small.update({k:cache[k] for k in ("old_alpha","gate")})
                direct = head.readout(lp,cache,y)[0]
                replay = head.readout(params["lp"],small,torch.zeros_like(y))[0]
                torch.testing.assert_close(replay,direct,rtol=0,atol=1e-7)
            for k,v in params.items():
                data.setdefault(f"{seed}_{k}", []).append(v.cpu().numpy())
    final = {k:np.concatenate(v,axis=0) for k,v in data.items()}
    assert all(v.shape[:2]==(len(raw),targets) for v in final.values())
    # Preserve group pairing without disclosing hosts or documents.
    _, final["group"] = np.unique(groups,return_inverse=True)
    out = root/"calibration"/f"{role}.npz"
    out.parent.mkdir(exist_ok=True)
    assert not out.exists()
    tmp = out.with_suffix(".partial.npz")
    np.savez(tmp,**final)
    os.replace(tmp,out)
    receipt = dict(role=role,tape=sha(tape_path),bank=sha(bank_path),qualified=sha(root/"STRONGER_QUALIFIED.json"),
                   code=sha(Path(__file__)),data=sha(out),shape=[len(raw),targets],groups=len(set(groups)),
                   seeds=SEEDS,gpu=torch.cuda.get_device_name())
    out.with_suffix(".json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("role",choices=("train","validation"))
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.role)
