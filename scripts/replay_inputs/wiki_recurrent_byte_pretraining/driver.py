"""Checkpointed WikiText byte fits and article-paired evaluation."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch
from torch.nn import functional as F

from byte_model import AGES, ARCH, BATCH, FRONTS, SEEDS, WIDTH, build, fixture, initial_sha
from raw_base import amp, atomic_json, parameter_count

VALIDATION_N = 768


def file_sha(path):
    h = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_tape(root, roles, smoke=False):
    receipt = root / "tape.safe.json"
    data = receipt.read_bytes()
    lock = json.loads(data)
    if not smoke:
        assert lock["train"]["windows"] == 131072
    result = {}
    for role in roles:
        meta = lock[role]
        x, g = root / f"{role}-bytes.npy", root / f"{role}-groups.npy"
        assert file_sha(x) == meta["byte_array_sha256"] and file_sha(g) == meta["article_array_sha256"]
        rows, groups = np.load(x, allow_pickle=False), np.load(g, allow_pickle=False)
        assert rows.shape == (meta["windows"], WIDTH + 1) and rows.dtype == np.uint8
        assert groups.shape == (len(rows),) and groups.dtype == np.int32
        assert len(np.unique(groups)) == meta["article_ids"] and len(rows) * WIDTH == meta["targets"]
        result[role] = rows, groups
    return result, sha256(data).hexdigest()


def fixture_tape(path):
    rng = np.random.default_rng(809071)
    lock = {}
    for role, n in (("train", 96), ("validation", 64), ("test", 65)):
        rows = rng.integers(0, 256, (n, WIDTH+1), dtype=np.uint8)
        groups = np.arange(n, dtype=np.int32) // 3
        a,b = path / f"{role}-bytes.npy", path / f"{role}-groups.npy"
        np.save(a, rows)
        np.save(b, groups)
        lock[role] = {"windows": n, "targets": n*WIDTH, "article_ids": len(np.unique(groups)),
                      "byte_array_sha256": file_sha(a), "article_array_sha256": file_sha(b)}
    atomic_json(path / "tape.safe.json", lock)


def token_losses(logits, targets):
    return F.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1), reduction="none").reshape_as(targets)


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    return perf_counter()


@torch.inference_mode()
def score(net, rows, device, *, geometry=False):
    net.eval()
    stats = []
    features = []
    def collect(_, __, state):
        features.append(state[:, 15::16].float().cpu())
    hook = net.final_norm.register_forward_hook(collect) if geometry else None
    try:
        for batch in rows.split(BATCH):
            example = batch.long()
            with amp(device):
                logits = net(example[:, :-1])
            nll = token_losses(logits, example[:, 1:])
            stats.append(nll.double().sum(1).cpu())
    finally:
        if hook:
            hook.remove()
    result = torch.cat(stats).numpy()
    if not geometry:
        return result, None
    z = torch.cat(features).flatten(0, 1).double()
    z -= z.mean(0)
    gram = z.T @ z
    spectrum = torch.linalg.eigvalsh(gram)
    return result, {"participation_ratio": (spectrum.sum().square() / spectrum.square().sum()).item(),
                    "variance_share_first_four": (spectrum[-4:].sum() / spectrum.sum()).item()}


def fit(tape, root, seed, front, device, smoke):
    roles, digest = read_tape(tape, ("train", "validation"), smoke)
    train, _ = roles["train"]
    valid, _ = roles["validation"]
    order = np.random.default_rng(seed).permutation(len(train))
    order_pin = sha256(order.astype("<u4").tobytes()).hexdigest()
    training = torch.from_numpy(train[order]).to(device)
    valid_order = np.random.default_rng(283291).permutation(len(valid))[:VALIDATION_N if not smoke else 32]
    validation = torch.from_numpy(valid[valid_order]).to(device)
    validation_pin = sha256(validation.cpu().numpy().tobytes()).hexdigest()
    ages = (0, 1, 3) if smoke else AGES
    assert len(training) == ages[-1] * BATCH
    out = root / str(seed) / front
    out.mkdir(parents=True, exist_ok=False)
    result = {}
    for arm in ARCH:
        net = build(seed, arm, front).to(device)
        initial = initial_sha(net)
        adapter = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, fused=device.type=="cuda")
        records = {}
        losses = []
        elapsed = 0.
        start = clock(device)
        for step in range(ages[-1]+1):
            if step in ages:
                elapsed += clock(device) - start
                loss, geometry = score(net, validation, device, geometry=True)
                records[step] = {"validation_nll": float(loss.mean()/WIDTH), "optimizer_seconds": elapsed,
                                 "geometry": geometry}
                ck = out / f"{arm}-{step}.pt"
                temp = ck.with_suffix(".pending")
                torch.save({"weights": net.state_dict(), "stamp": (seed, front, arm, step, digest, order_pin)}, temp)
                temp.replace(ck)
                start = clock(device)
            if step == ages[-1]:
                break
            net.train()
            batch = training[step*BATCH:(step+1)*BATCH].long()
            adapter.zero_grad(set_to_none=True)
            with amp(device):
                logits = net(batch[:, :-1])
            total = F.cross_entropy(logits.float().flatten(0,1), batch[:, 1:].reshape(-1))
            total.backward()
            adapter.step()
            losses.append(total.detach())
        assert torch.isfinite(torch.stack(losses)).all()
        result[arm] = {"initial_sha256": initial, "trainable_parameters": parameter_count(net), "ages": records}
        print(seed, front, arm, records[ages[-1]], flush=True)
    assert result["kam"]["initial_sha256"] == result["live_qk"]["initial_sha256"]
    atomic_json(out / "fit.safe.json", {"tape_sha256": digest, "order_sha256": order_pin, "validation_sha256": validation_pin,
                                      "targets": len(training)*WIDTH, "arms": result})


def load_model(root, seed, front, arm, age, fit_receipt, device):
    net = build(seed, arm, front).to(device).eval()
    state = torch.load(root / f"{arm}-{age}.pt", weights_only=True, map_location="cpu")
    assert state["stamp"] == (seed, front, arm, age, fit_receipt["tape_sha256"], fit_receipt["order_sha256"])
    net.load_state_dict(state["weights"])
    return net


def held(tape, root, seed, front, device, smoke):
    roles, digest = read_tape(tape, ("test",), smoke)
    rows, groups = roles["test"]
    windows = torch.from_numpy(rows).to(device)
    ids, inverse = np.unique(groups, return_inverse=True)
    targets = np.bincount(inverse) * WIDTH
    out = root / str(seed) / front
    fit_receipt = json.loads((out / "fit.safe.json").read_text())
    assert fit_receipt["tape_sha256"] == digest
    report = {}
    for arm in ARCH:
        report[arm] = {}
        for age in (0, 1, 3) if smoke else AGES:
            net = load_model(out, seed, front, arm, age, fit_receipt, device)
            row_loss, _ = score(net, windows, device)
            sums = np.bincount(inverse, weights=row_loss)
            report[arm][age] = {"loss_per_article": sums.tolist(), "nll": float(row_loss.mean()/WIDTH)}
    atomic_json(out / "held.safe.json", {"tape_sha256": digest, "targets_per_article": targets.tolist(), "articles": len(ids),
                                       "arms": report})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("fixture", "fixture_cuda", "fit", "held"))
    p.add_argument("tape", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("front", choices=FRONTS)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    short = a.role.startswith("fixture")
    device = torch.device("cpu" if a.role == "fixture" else "cuda")
    backend = torch.nn.attention.SDPBackend
    with torch.nn.attention.sdpa_kernel(backend.MATH if device.type=="cpu" else backend.FLASH_ATTENTION):
        if a.role == "fixture":
            fixture()
        if short:
            a.tape.mkdir(parents=True,exist_ok=False)
            fixture_tape(a.tape)
        if short or a.role == "fit":
            fit(a.tape, a.root, a.seed, a.front, device, short)
        if short or a.role == "held":
            held(a.tape, a.root, a.seed, a.front, device, short)
