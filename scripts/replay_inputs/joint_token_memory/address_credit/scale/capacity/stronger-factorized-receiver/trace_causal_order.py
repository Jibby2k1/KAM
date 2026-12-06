"""Distinguish lost within-block order from failure to predict an oracle residual."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_joint_stronger import archived
from fit_stronger import read, sha, write
from predict_causal_state import BATCH, BLOCKS, D, DEV, DOSES, RANK, TRAIN, features, infer, ridge
from replay_stronger_teacher_span import derangement
from replay_teacher_compression import metric_factor
from stronger_receiver import native_states

LAYOUTS = ("pooled", "pooled-pos", "ordered", "token", "token-bag")
CONTROLS = ("uniform", "local")


def block_layouts(tokens):
    blocks = tokens.tensor_split(BLOCKS, dim=1)
    length, width = tokens.shape[1:]
    pos = torch.arange(length, device=tokens.device, dtype=tokens.dtype)[:, None]/length
    frequency = torch.arange(1, width//2+1, device=tokens.device, dtype=tokens.dtype)
    angle = 2*torch.pi*pos*frequency
    tags = torch.cat((angle.sin(), angle.cos()), dim=-1)
    amplitude = tokens.square().mean((1,2), keepdim=True).sqrt()
    tagged = tokens + amplitude*tags
    tagged_blocks = tagged.tensor_split(BLOCKS, dim=1)
    return {
        "pooled": torch.stack([block.mean(1) for block in blocks], dim=1),
        "pooled-pos": torch.stack([block.mean(1) for block in tagged_blocks], dim=1),
        "ordered": torch.stack(
            [slot.mean(1) for block in tagged_blocks for slot in block.tensor_split(4, dim=1)],
            dim=1,
        ),
        "token": tagged,
        "token-bag": tokens,
        "uniform": tokens.mean(1, keepdim=True),
    }


def reverse_earlier_tokens(text):
    prefix, suffix = text[:, :-257], text[:, -257:]
    flipped = [block.flip((1,)) for block in prefix.tensor_split(BLOCKS, dim=1)]
    return torch.cat((*flipped, suffix), dim=1)


def fixture():
    text = torch.arange(401)[None, :]
    reverse = reverse_earlier_tokens(text)
    assert torch.equal(reverse[:, -257:], text[:, -257:])
    assert torch.equal(reverse_earlier_tokens(reverse), text)
    forward, backward = (block_layouts(x[:, :-257, None].float().expand(-1,-1,4)) for x in (text, reverse))
    assert torch.equal(forward["pooled"], backward["pooled"])
    assert torch.equal(forward["uniform"], backward["uniform"])
    torch.testing.assert_close(forward["pooled-pos"], backward["pooled-pos"], rtol=2e-6, atol=2e-6)
    assert not torch.equal(forward["ordered"], backward["ordered"])
    query = torch.tensor([[[1., 1.]]])
    values = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]])
    torch.testing.assert_close(features(query, values, "query"), features(query, values.flip((1,)), "query"))


def batches(length):
    for start in range(0, length, BATCH):
        yield slice(start, start+BATCH)


def collect(model, text, projection, n, *, fit_distribution=False):
    saved = {}
    mass = torch.zeros(model.config.vocab_size, device=text.device, dtype=torch.float64)
    for sl in batches(len(text)):
        x = text[sl]
        short = native_states(model, x, 256, n)
        full = native_states(model, x, x.size(1)-1, n)
        emb = model.get_input_embeddings()(x[:, :-257]).float() @ projection
        row = dict(short=short, full=full, query=short.float()@projection, **block_layouts(emb))
        for key, value in row.items():
            saved.setdefault(key, []).append(value)
        if fit_distribution:
            mass += model.lm_head(short).float().softmax(-1).sum((0,1), dtype=torch.float64)
    return {k: torch.cat(v) for k,v in saved.items()}, mass


def order_changes(model, text, rows, projection, n, encode, fitted, threshold):
    output = {}
    max_error = 0.0
    for sl in batches(len(text)):
        changed, _ = collect(model, reverse_earlier_tokens(text[sl]), projection, n)
        torch.testing.assert_close(changed["short"], rows["short"][sl], rtol=0, atol=0)
        torch.testing.assert_close(changed["pooled"], rows["pooled"][sl], rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(changed["pooled-pos"], rows["pooled-pos"][sl], rtol=2e-6, atol=2e-6)
        max_error = max(max_error, (changed["pooled"] - rows["pooled"][sl]).abs().max().item())
        full_change = changed["full"].float() - rows["full"][sl].float()
        teacher = full_change @ encode
        amp = torch.linalg.vector_norm(teacher, dim=-1)
        output.setdefault("teacher_l2", []).extend(full_change.square().sum(-1).sqrt().mean(-1).tolist())
        output.setdefault("teacher_weighted_l2", []).extend(amp.mean(-1).tolist())
        response = amp > threshold
        output.setdefault("responsive_count", []).extend(response.sum(-1).tolist())
        for layout in LAYOUTS:
            predicted = infer(features(changed["query"], changed[layout], "query"), fitted[layout])
            original = infer(features(rows["query"][sl], rows[layout][sl], "query"), fitted[layout])
            estimate = predicted-original
            length = torch.linalg.vector_norm(estimate, dim=-1)
            dot = (estimate*teacher).sum(-1)
            cosine = dot/(length*amp).clamp_min(1e-12)
            for key, value in (
                ("length", length.mean(-1)),
                ("cosine", cosine.mean(-1)),
                ("responsive_cosine_sum", (cosine*response).sum(-1)),
                ("responsive_length_sum", (length*response).sum(-1)),
            ):
                output.setdefault(f"{layout}/{key}", []).extend(value.tolist())
    return output, max_error


def score(model, text, rows, n, encode, decode, fitted, replacement):
    results = {}
    reduced = (rows["full"].float()-rows["short"].float())@encode
    for arm in ("short", "full", *LAYOUTS, *CONTROLS, *(f"{k}-shuffle" for k in LAYOUTS), "oracle"):
        modes = (0.,) if arm in ("short", "full") else DOSES
        estimate = None
        if arm == "oracle":
            estimate = reduced
        elif arm not in ("short", "full"):
            layout = arm.removesuffix("-shuffle")
            source = rows.get(layout, rows["uniform"])
            if arm.endswith("-shuffle"):
                source = source[replacement]
            kind = layout if layout in CONTROLS else "query"
            estimate = infer(features(rows["query"], source, kind), fitted[layout])
        if estimate is not None:
            shift = estimate@decode
            error = ((estimate-reduced).double().square().sum()/reduced.double().square().sum()).item()
        for dose in modes:
            totals = []
            for sl in batches(len(text)):
                states = rows[arm][sl] if estimate is None else (
                    rows["short"][sl].float()+dose*shift[sl]
                ).to(rows["short"].dtype)
                logits = model.lm_head(states).float().log_softmax(-1)
                expected = text[sl, -n:, None]
                totals.extend(-logits.gather(-1, expected).squeeze(-1).double().sum(-1).cpu().numpy())
            row = dict(nll=sum(totals)/(len(text)*n), totals=list(map(float, totals)))
            if estimate is not None:
                row["weighted_relative_squared_error"] = error
            results[f"{arm}/{dose}"] = row
    return results


@torch.inference_mode()
def run(root, prior, out):
    pin = root/"CHECKPOINT_VERIFIED.json"
    cert = read(pin)
    assert all(sha(root/"checkpoint"/k)==v for k,v in cert["files"].items())
    model = AutoModelForCausalLM.from_pretrained(
        root/"checkpoint", local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).cuda().eval().requires_grad_(False)
    train, train_bank, train_hash = archived(root, prior, "train", cert)
    dev, dev_bank, dev_hash = archived(root, prior, "validation", cert)
    train_ids = np.random.default_rng(912363).permutation(len(train))[:TRAIN]
    dev_ids = np.random.default_rng(631633).permutation(len(dev))[:DEV]
    train, dev = train[train_ids], dev[dev_ids]
    n = train_bank.shape[1]
    assert n == dev_bank.shape[1] == 128 and train.size(1)-257 >= BLOCKS*4
    with np.load(prior/"tape"/"validation.npz", allow_pickle=False) as source:
        hosts = source["hosts"][dev_ids]
        replacement = derangement(hosts)
        _, host_groups = np.unique(hosts, return_inverse=True)
    q = np.linalg.qr(np.random.default_rng(839676).standard_normal((model.config.hidden_size,D)),
                    mode="reduced")[0]
    projection = torch.as_tensor(q, device="cuda", dtype=torch.float32)
    train_rows, mass = collect(model, train, projection, n, fit_distribution=True)
    delta = train_rows["full"].float()-train_rows["short"].float()
    flat = delta.flatten(0,1)
    cov = (flat.T@flat)/len(flat)
    factor,_ = metric_factor(model.lm_head.weight.detach().float(), (mass/mass.sum()).float())
    transformed = factor.T@cov@factor
    basis = torch.linalg.eigh((transformed+transformed.T)*.5).eigenvectors[:, -RANK:]
    encode = factor@basis
    decode = torch.linalg.solve_triangular(factor.T,basis,upper=True).T
    reduced = delta@encode
    fitted = {}
    for layout in (*LAYOUTS, *CONTROLS):
        kind = layout if layout in CONTROLS else "query"
        source = train_rows.get(layout, train_rows["uniform"])
        fitted[layout] = ridge(features(train_rows["query"], source, kind), reduced)
    altered = reverse_earlier_tokens(train[:32])
    changed = torch.cat([native_states(model, altered[sl], altered.size(1)-1, n)
                         for sl in batches(len(altered))])
    threshold = (changed.float()-train_rows["full"][:32].float())@encode
    threshold = torch.linalg.vector_norm(threshold, dim=-1).median().item()
    del train_rows, delta, flat, reduced, altered, changed
    rows, _ = collect(model, dev, projection, n)
    scores = score(model, dev, rows, n, encode, decode, fitted, replacement)
    intervention, invariance = order_changes(model, dev, rows, projection, n, encode, fitted, threshold)
    write(out/"CAUSAL_ORDER.json", dict(
        source="archival-validation", targets=len(dev)*n, training=len(train)*n, rank=RANK,
        train=train_hash, validation=dev_hash, group=host_groups.tolist(),
        code=sha(Path(__file__)), protocol=sha(out/"CAUSAL_MEMORY_IDENTIFIABILITY.md"),
        checkpoint=sha(pin), responsive_threshold=threshold, invariance_max_error=invariance,
        scores=scores, intervention=intervention,
    ))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("paths", type=Path, nargs="*")
    args = p.parse_args()
    fixture()
    if not args.fixture:
        if len(args.paths) != 3:
            p.error("checkpoint root, archival tape root and output directory are required")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(*args.paths)
