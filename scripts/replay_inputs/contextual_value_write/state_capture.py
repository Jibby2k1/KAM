"""Capture frozen-state and matched causal donor comparisons."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from capture import BATCH, LOCAL, logits
from prepare import TARGETS, WINDOW, sha_file
from readout import read, start, weights, write


RANK = 48
MENU = 32


def source_paths(original, out, role):
    if role == "fresh":
        return out / "fresh_tape", out / "fresh_bank"
    prefix = "transfer_" if role in ("book", "fr") else ""
    return original / (prefix + "tape"), original / (prefix + "bank")


def earlier_occurrences(raw):
    prev = np.full(raw.shape, -1, dtype=np.int64)
    for row, tokens in enumerate(raw):
        seen = {}
        for pos, token in enumerate(tokens):
            prev[row, pos] = seen.get(token, -1)
            seen[token] = pos
    return torch.from_numpy(prev).cuda()


def fields(net, basis, embed, raw_np, address):
    raw = torch.from_numpy(raw_np.astype(np.int64)).cuda()
    loc, depth = torch.from_numpy(address.astype(np.int64)).cuda().unbind(-1)
    use = depth > 0
    y = raw[:, -TARGETS:]
    t = torch.arange(WINDOW-TARGETS, WINDOW, device=raw.device)[None, :, None]
    assert torch.all(~use | ((loc > 0) & (loc < t)))
    model_input = raw[:, :-1]
    cropped = logits(net, model_input[:, -(LOCAL):], WINDOW-LOCAL-1)[:, -TARGETS:]
    whole = logits(net, model_input, 0)
    short = net.lm_head(cropped).float().log_softmax(-1)
    full = net.lm_head(whole[:, -TARGETS:]).float().log_softmax(-1)
    batch = torch.arange(len(raw), device=raw.device)[:, None, None]
    value = raw[batch, loc]
    prev = earlier_occurrences(raw_np)[batch, loc]
    replace = (prev >= 0) & use
    other = torch.where(replace, prev, loc)
    assert torch.all(~replace | ((other < loc) & (raw[batch, other] == value)))

    score = start(dict(depth=depth.cpu().numpy(), age=(t-loc).cpu().numpy()))
    w = weights(dict(valid=use.cpu().numpy().reshape(-1, use.shape[-1])), score.reshape(-1, use.shape[-1]))
    w = torch.from_numpy(w.reshape(use.shape).astype("float32")).cuda()
    projected = whole.float() @ basis
    source = (projected[batch, loc] * w[..., None]).sum(-2)
    sham = (projected[batch, other] * w[..., None]).sum(-2)
    identity = (embed[value] * w[..., None]).sum(-2)

    menu = torch.cat((short.topk(MENU, sorted=True).indices, value), -1)
    menu_valid = torch.cat((torch.ones_like(menu[..., :MENU], dtype=torch.bool), use), -1)
    same = menu[..., None] == menu[..., None, :]
    just_before = torch.ones(menu.shape[-1], menu.shape[-1], device=raw.device, dtype=torch.bool).tril(-1)
    kept = menu_valid & ~(same & just_before & menu_valid[..., None, :]).any(-1)
    assert torch.all(kept.any(-1))
    vote = ((menu[..., None] == value[..., None, :]) * w[..., None, :]).sum(-1) * kept
    has = use.any(-1)
    torch.testing.assert_close(vote.sum(-1), has.float(), atol=2e-6, rtol=0)
    return dict(
        local=short.gather(-1,y[..., None]).squeeze(-1),
        full=full.gather(-1,y[..., None]).squeeze(-1),
        query=cropped.float()@basis,
        teacher=projected[:, -TARGETS:] - cropped.float()@basis,
        source=source, sham=sham, identity=identity,
        menu=menu, menu_valid=kept, menu_lp=short.gather(-1, menu),
        menu_gold=(menu == y[..., None]) & kept,
        hit=((value == y[..., None]) & use).any(-1),
        vote=vote, active=has, replaced=(replace*w).sum(-1),
        statistics=torch.stack((use.float().mean(-1), (w*(depth/8)).sum(-1),
                                (w*torch.log2((t-loc).clamp_min(1))/10).sum(-1)), -1),
    )


@torch.inference_mode()
def run(original, out, role, smoke=False):
    target = out / ("smoke" if smoke else "features")
    target.mkdir(exist_ok=True)
    tape, bank = source_paths(original, out, role)
    tape_rc, bank_rc = read(tape/"receipt.json"), read(bank/"receipt.json")
    ds_path, bank_path = tape/f"{role}.npz", bank/f"{role}.npy"
    assert sha_file(ds_path) == tape_rc["roles"][role]["sha256"]
    assert sha_file(bank_path) == bank_rc["roles"][role]["hash"]
    assert sha_file(tape/"receipt.json") == bank_rc["tape"]
    lock = read(original/"CHECKPOINT_LOCK.json")
    assert sha_file(original/"checkpoint"/"model.safetensors") == lock["files"]["model.safetensors"]["sha256"]
    net = AutoModelForCausalLM.from_pretrained(original/"checkpoint", local_files_only=True,
           dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
    width = net.get_input_embeddings().weight.shape[1]
    rng = np.random.default_rng(389017)
    basis = np.linalg.qr(rng.standard_normal((width,RANK)))[0].astype("float32")
    basis = torch.from_numpy(basis).cuda()
    embed = net.get_input_embeddings().weight.float()@basis
    decoder = net.get_output_embeddings().weight.float()@basis
    with np.load(ds_path, allow_pickle=False) as ds:
        raw, groups = ds["tokens"], ds["hosts"]
    bank_data = np.load(bank_path, allow_pickle=False)
    if smoke:
        raw, groups, bank_data = raw[:16], groups[:16], bank_data[:16]
    if role == "train" or smoke:
        np.save(target/"decoder.npy", decoder.cpu().numpy(), allow_pickle=False)
    fields_out = {}
    for i in range(0,len(raw),BATCH):
        x, address = raw[i:i+BATCH], bank_data[i:i+BATCH]
        data = fields(net,basis,embed,x,address)
        if smoke:
            edit = x.copy()
            edit[:, -16:] = (edit[:, -16:].astype(np.int64)+7) % net.config.vocab_size
            other = fields(net,basis,embed,edit,address)
            for name in ("local","full","query","teacher","source","sham","identity","menu","menu_lp","vote"):
                torch.testing.assert_close(data[name][:,:-16], other[name][:,:-16],rtol=0,atol=1e-6)
        for k,v in data.items():
            a = v.cpu().numpy()
            assert np.isfinite(a).all()
            if k in ("menu_lp","query","source","identity","sham","teacher","vote","statistics","replaced"):
                a = a.astype("float16")
            if k == "menu":
                a = a.astype("uint16")
            fields_out.setdefault(k, []).append(a.reshape(-1,*a.shape[2:]))
    path = target/f"{role}.npz"
    np.savez(path,group=np.repeat(groups,TARGETS),**{k:np.concatenate(v) for k,v in fields_out.items()})
    if not smoke and role != "fresh":
        old = np.load(original/"features"/f"{role}.npz",allow_pickle=False)
        np.testing.assert_array_equal(np.concatenate(fields_out["hit"]), old["gold"].any(1))
        np.testing.assert_allclose(np.concatenate(fields_out["local"]), old["local"], atol=1e-6,rtol=0)
        np.testing.assert_allclose(np.concatenate(fields_out["full"]), old["full"], atol=1e-6,rtol=0)
    write(target/f"{role}.json", dict(sha256=sha_file(path),groups=len(set(groups)),targets=len(raw)*TARGETS,
          tape=sha_file(tape/"receipt.json"),bank=sha_file(bank/"receipt.json"),
          basis=__import__("hashlib").sha256(basis.cpu().numpy().tobytes()).hexdigest(),
          checkpoint=lock["files"]["model.safetensors"]["sha256"], gpu=torch.cuda.get_device_name(),
          decoder=sha_file(target/"decoder.npy") if role=="train" or smoke else None))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("original",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("role",choices=("train","validation","test","book","fr","fresh"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.original,a.out,a.role,a.smoke)
