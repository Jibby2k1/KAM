"""Qualify the pinned stronger receiver on archived development, with no held examples."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from stronger_receiver import StrongerReceiver, native_states, score


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def run(root, prior):
    checksum = root / "CHECKPOINT_VERIFIED.json"
    locked = read(root / "CHECKPOINT_LOCK.json")
    verified = read(checksum)
    assert verified["checkpoint"] == locked["name"] and verified["revision"] == locked["revision"]
    checkpoint = root / "checkpoint"
    assert all(sha(checkpoint / name) == digest for name, digest in verified["files"].items())
    tape, bank = prior / "tape", prior / "bank"
    tr, br = read(tape / "receipt.json"), read(bank / "receipt.json")
    assert tr["tokenizer_bytes"] == verified["files"]["tokenizer.json"]
    assert br["tape"] == sha(tape / "receipt.json")
    text, memory = tape / "validation.npz", bank / "validation.npy"
    assert sha(text) == tr["roles"]["validation"]["sha256"]
    assert sha(memory) == br["roles"]["validation"]["hash"]
    raw = np.load(text, allow_pickle=False)
    tokens = raw["tokens"]
    addresses = np.load(memory, allow_pickle=False)
    take = np.random.default_rng(631633).permutation(len(tokens))[:16]
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda").eval().requires_grad_(False)
    width = model.config.hidden_size
    targets = addresses.shape[1]
    local = 256
    whole = tokens.shape[1]-1
    count = 0
    totals = dict(local=0., full=0., neutral_cache=0., lexical=0., shortlist_hits=0)
    heads = {m: StrongerReceiver(width, m, 220517, True).to("cuda")
             for m in ("factorized", "mixture")}
    params = {m: sum(p.numel() for p in h.parameters() if p.requires_grad) for m,h in heads.items()}
    assert len(set(params.values())) == 1
    for i in range(0, len(take), 2):
        at = take[i:i+2]
        x = torch.as_tensor(tokens[at], device="cuda", dtype=torch.long)
        b = torch.as_tensor(addresses[at], device="cuda", dtype=torch.long)
        y = x[:, -targets:]
        with torch.no_grad():
            a, orig, lp, cache = score(model, heads["factorized"], x, b, local, targets)
            m, _, _, _ = score(model, heads["mixture"], x, b, local, targets)
            torch.testing.assert_close(a, m, atol=3e-6, rtol=0)
            torch.testing.assert_close(a, orig, atol=3e-6, rtol=0)
            zero, _, _, _ = score(model, heads["factorized"], x, b, local, targets,
                                  lexical_dose=0., global_dose=0.)
            local_p = lp.gather(-1,y[...,None]).squeeze(-1).exp()
            torch.testing.assert_close(zero, local_p, atol=3e-6, rtol=0)
            full = model.lm_head(native_states(model, x, whole, targets)).float().log_softmax(-1)
            full_y = full.gather(-1, y[..., None]).squeeze(-1)
            lexical_hit = ((cache["old"] == y[..., None])*cache["old_w"]).sum(-1)
            lexical = (1-cache["old_alpha"])*local_p + cache["old_alpha"]*lexical_hit
            for name,val in dict(local=-local_p.double().log(), full=-full_y.double(),
                                 neutral_cache=-a.double().log(), lexical=-lexical.double().log(),
                                 shortlist_hits=(cache["new"]==y[...,None]).any(-1)).items():
                totals[name] += float(val.sum())
            count += y.numel()
            if i == 0:
                edited = x.clone()
                edited[:, -7:] = (edited[:, -7:]+1)%model.config.vocab_size
                changed, _, _, edited_cache = score(model, heads["factorized"], edited, b, local, targets)
                torch.testing.assert_close(a[:, :-7], changed[:, :-7], atol=0, rtol=0)
                torch.testing.assert_close(cache["location"][:, :-7],
                                           edited_cache["location"][:, :-7], atol=0, rtol=0)
                start = x.size(1)-local-1
                positions = torch.arange(start, x.size(1)-1, device="cuda")[None, :]
                direct = model(input_ids=x[:, start:-1], position_ids=positions, use_cache=False).logits
                torch.testing.assert_close(lp, direct[:, -targets:].float().log_softmax(-1),
                                           atol=3e-5, rtol=0)
        if i == 0:
            for head in heads.values():
                pred, *_ = score(model, head, x, b, local, targets)
                (-pred.float().log().mean()).backward()
                parts = (head.query.weight, head.key.weight, head.up.weight,
                         head.readout.set_correction.weight, head.readout.token_correction.weight)
                assert all(bool(torch.isfinite(p.grad).all() and p.grad.norm()>0) for p in parts)
                assert all(p.grad is None for p in model.parameters())
    assert count == len(take)*targets
    result = dict(revision=verified["revision"], checkpoint_receipt=sha(checksum),
                  tokenizer=verified["files"]["tokenizer.json"], tape=sha(text), bank=sha(memory),
                  code=sha(Path(__file__)), receiver=sha(root / "stronger_receiver.py"),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  backbone_params=sum(p.numel() for p in model.parameters()),
                  target_count=count, contexts=[local,whole], warmup_trainable=params,
                  outcomes={name:val/count for name,val in totals.items()})
    out = root / "STRONGER_QUALIFIED.json"
    assert not out.exists()
    temporary = out.with_suffix(".partial")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    temporary.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root, a.prior)
