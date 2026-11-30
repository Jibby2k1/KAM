#!/usr/bin/env python3
"""Fit a paired Q/K activation factorial and score the frozen evidence-binding panels."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_kam_natural_data import digest, stable
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_binding import PROTOCOL, WIDTH, tokens

ARMS = {"affine": (False, False), "nonlinear-q": (True, False), "nonlinear-k": (False, True), "nonlinear-qk": (True, True)}
SEEDS = (731201, 731211, 731221, 731231, 731241)
RATES = (3e-4, 1e-3)
SAVES = (10, 20, 30)
HIDDEN = 32
DIM = 384
BATCH = 32
GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
DEVELOPMENT = ("train", "validation")
CONTROLLED = ("test", "hotpot-unseen-train", "twowiki-controlled")


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_in = nn.Linear(DIM, HIDDEN, bias=False)
        self.k_in = nn.Linear(DIM, HIDDEN, bias=False)
        self.q_out = nn.Linear(HIDDEN, DIM, bias=False)
        self.k_out = nn.Linear(HIDDEN, DIM, bias=False)
        nn.init.zeros_(self.q_out.weight)
        nn.init.zeros_(self.k_out.weight)
        self.temperature = nn.Parameter(torch.tensor(math.log(20.)))
        assert sum(p.numel() for p in self.parameters()) == 49_153

    @staticmethod
    def map(value, enter, exit, nonlinear):
        low = enter(value)
        return value + exit(F.silu(low) if nonlinear else low)

    def vectors(self, query, key, activation):
        q = self.map(query, self.q_in, self.q_out, activation[0])
        k = self.map(key, self.k_in, self.k_out, activation[1])
        return q, F.normalize(k, dim=-1)

    def forward(self, query, key, activation):
        q, k = self.vectors(query, key, activation)
        scale = self.temperature.clamp(0., math.log(100.)).exp()
        return scale * F.normalize(q, dim=-1) @ k.transpose(1, 2)


def read(path):
    return json.loads(path.read_bytes())


def fixture(work, manifest, panel):
    path = work / "frozen" / f"{panel}.json"
    assert digest(path) == manifest["panel_sha256"][panel]
    rows = read(path)
    assert [x["id"] for x in rows] == manifest["panels"][panel]["group_ids"]
    return rows


def encode(work, assets):
    from tokenizers import Tokenizer
    from run_kam_natural_feasibility import Encoder

    assert torch.cuda.get_device_name() == GPU
    manifest_path = work / "frozen" / "binding-manifest.json"
    manifest = read(manifest_path)
    assert manifest["protocol"] == PROTOCOL
    assert manifest["controlled_passes_size"] or any(manifest["supplement"]["passes_size"].values())
    env = manifest["encoder"]
    assert read(assets / "revisions.json")["intfloat/e5-small-v2"] == env["revision"]
    root = assets / "encoder"
    assert {name: digest(root / name) for name in env["files"]} == env["files"]
    codec = Tokenizer.from_file(str(root / "tokenizer.json"))
    model = Encoder(root, batch=64)
    path = work / "features"
    path.mkdir(parents=True, exist_ok=True)
    raw = {}
    for panel in (*DEVELOPMENT, *sorted(set(manifest["panels"]) - set(DEVELOPMENT))):
        rows = fixture(work, manifest, panel)
        if not rows:
            continue
        choices = [r["passages"] if "passages" in r else [key["passage"] for key in r["keys"]] for r in rows]
        queries = [r["views"] for r in rows]
        for expected, prompt, passage in zip(manifest["panels"][panel]["group_token_sha256"], queries, choices, strict=True):
            ids = [tokens(codec, "query", p["query"]) for p in prompt] + [tokens(codec, "passage", x) for x in passage]
            assert all(len(x) <= WIDTH for x in ids) and stable(json.dumps(ids, separators=(",", ":"))) == expected
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        cols = len(queries[0])
        features = {field: model([v[field] for group in queries for v in group], "query", max_length=WIDTH)
                    .reshape(len(rows), cols, DIM).float().cpu().numpy() for field in ("query", "request", "note")}
        features["keys"] = model([x for group in choices for x in group], "passage", max_length=WIDTH
                                 ).reshape(len(rows), 2, DIM).float().cpu().numpy()
        torch.cuda.synchronize()
        if panel in DEVELOPMENT:
            features["labels"] = np.asarray([[v["gold"] for v in group] for group in queries], dtype=np.int64)
        if cols == 4:
            assert np.array_equal(features["request"][:, 0], features["request"][:, 1])
            assert np.array_equal(features["request"][:, 2], features["request"][:, 3])
            assert np.array_equal(features["note"][:, 0], features["note"][:, 2])
            assert np.array_equal(features["note"][:, 1], features["note"][:, 3])
        assert all(np.isfinite(x).all() for x in features.values())
        target = path / f"{panel}.npz"
        np.savez_compressed(target, **features)
        raw[panel] = {"feature_sha256": digest(target), "seconds": perf_counter() - start,
                      "peak_cuda_bytes": torch.cuda.max_memory_allocated(), "groups": len(rows)}
    write_json(work / "encoded.json", {"protocol": PROTOCOL, "binding_manifest_sha256": digest(manifest_path),
        "encoder_revision": env["revision"], "device": GPU, "inputs": raw})


def features(work, panel, receipt):
    p = work / "features" / f"{panel}.npz"
    assert digest(p) == receipt["inputs"][panel]["feature_sha256"]
    with np.load(p, allow_pickle=False) as data:
        return {k: torch.from_numpy(data[k]).cuda() for k in data.files}


def margins(logits, labels):
    return (logits[..., 0] - logits[..., 1]) * (1 - 2 * labels)


@torch.inference_mode()
def evaluation(logits, labels):
    signed = margins(logits, labels)
    correct = signed > 0
    return {"whole": float(correct.all(dim=1).float().mean()), "point": float(correct.float().mean()),
            "nll": float(F.cross_entropy(logits.flatten(end_dim=1), labels.flatten()))}


def fit(work, seed):
    assert torch.cuda.get_device_name() == GPU
    encoded = work / "encoded.json"
    receipt = read(encoded)
    master = work / "frozen" / "binding-manifest.json"
    assert receipt["binding_manifest_sha256"] == digest(master)
    train, val = (features(work, split, receipt) for split in ("train", "validation"))
    assert set(train) == {"query", "request", "note", "keys", "labels"} and train["query"].shape[1:] == (4, DIM)
    path = work / "fits" / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    settings, starting = [], set()
    for arm, activation in ARMS.items():
        for rate_index, rate in enumerate(RATES):
            torch.manual_seed(seed)
            model = Readout().cuda()
            starting.add(sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest())
            generator = torch.Generator(device="cpu").manual_seed(seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.01)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = perf_counter()
            for epoch in range(1, SAVES[-1] + 1):
                order = torch.randperm(len(train["query"]), generator=generator).to(device="cuda")
                for batch in order.split(BATCH):
                    output = model(train["query"][batch], train["keys"][batch], activation)
                    loss = F.cross_entropy(output.flatten(end_dim=1), train["labels"][batch].flatten())
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                if epoch in SAVES:
                    with torch.inference_mode():
                        report = evaluation(model(val["query"], val["keys"], activation), val["labels"])
                        train_report = evaluation(model(train["query"], train["keys"], activation), train["labels"])
                    checkpoint = path / f"{arm}-{rate_index}-{epoch}.pt"
                    torch.save(model.state_dict(), checkpoint)
                    settings.append({"arm": arm, "rate": rate, "rate_index": rate_index, "epoch": epoch,
                        "checkpoint": checkpoint.name, "checkpoint_sha256": digest(checkpoint), "validation": report,
                        "train": train_report, "elapsed_seconds": perf_counter() - started,
                        "peak_cuda_bytes": torch.cuda.max_memory_allocated()})
    assert len(starting) == 1
    write_json(work / f"fit-{seed}.json", {"protocol": PROTOCOL, "seed": seed, "gpu": GPU, "initial_weights_sha256": starting.pop(),
        "encoded_sha256": digest(encoded), "source_sha256": digest(Path(__file__)), "settings": settings})


def lock(work):
    encoded = work / "encoded.json"
    fitted = [work / f"fit-{seed}.json" for seed in SEEDS]
    records = {}
    for seed, path in zip(SEEDS, fitted, strict=True):
        row = read(path)
        assert (row["protocol"], row["seed"], row["gpu"]) == (PROTOCOL, seed, GPU)
        assert row["encoded_sha256"] == digest(encoded) and row["source_sha256"] == digest(Path(__file__))
        records[seed] = {(x["arm"], x["rate_index"], x["epoch"]): x for x in row["settings"]}
        assert len(records[seed]) == len(ARMS) * len(RATES) * len(SAVES)
    selected = {}
    for arm in ARMS:
        modes = []
        for rate_index, rate in enumerate(RATES):
            for epoch in SAVES:
                candidates = [records[seed][arm, rate_index, epoch] for seed in SEEDS]
                modes.append((-mean(x["validation"]["whole"] for x in candidates),
                              mean(x["validation"]["nll"] for x in candidates), rate, epoch, rate_index))
        negative, nll, rate, epoch, rate_index = min(modes)
        chosen = {str(seed): records[seed][arm, rate_index, epoch] for seed in SEEDS}
        for seed, x in chosen.items():
            assert digest(work / "fits" / seed / x["checkpoint"]) == x["checkpoint_sha256"]
        selected[arm] = {"rate": rate, "epoch": epoch, "validation_whole": -negative, "validation_nll": nll, "by_seed": chosen}
    assert not list(work.glob("sealed-score-*.json"))
    write_json(work / "chosen.json", {"protocol": PROTOCOL, "fit_sha256": {p.stem: digest(p) for p in fitted},
                                     "encoded_sha256": digest(encoded), "selected": selected})


def score_and_time(action):
    for _ in range(3):
        action()
    times = []
    for _ in range(12):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = action()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return result, float(np.median(times))


@torch.inference_mode()
def score(work, seed):
    from probe_kam_binding_geometry import segment_distance

    assert torch.cuda.get_device_name() == GPU
    manifest = read(work / "frozen" / "binding-manifest.json")
    encoded_path, selected_path = work / "encoded.json", work / "chosen.json"
    encoded, selection = read(encoded_path), read(selected_path)
    assert selection["encoded_sha256"] == digest(encoded_path)
    assert encoded["binding_manifest_sha256"] == digest(work / "frozen" / "binding-manifest.json")
    assert selection["fit_sha256"][f"fit-{seed}"] == digest(work / f"fit-{seed}.json")
    states = {}
    for arm, plan in selection["selected"].items():
        chosen = plan["by_seed"][str(seed)]
        path = work / "fits" / str(seed) / chosen["checkpoint"]
        assert digest(path) == chosen["checkpoint_sha256"]
        model = Readout().cuda().eval()
        model.load_state_dict(torch.load(path, weights_only=True))
        states[arm] = model

    def rank(arm, q, k, activation=None):
        if arm == "frozen":
            return 20. * q @ k.transpose(1, 2)
        return states[arm](q, k, ARMS[arm] if activation is None else activation)

    def oriented(raw, gold):
        return margins(raw, gold).cpu().tolist()

    validation = features(work, "validation", encoded)
    v_margin = margins(rank("affine", validation["query"], validation["keys"]), validation["labels"]).min(dim=1).values
    quartile = torch.quantile(v_margin, torch.tensor([.25, .5, .75], device="cuda")).tolist()
    metrics = {}
    for panel in sorted(set(encoded["inputs"]) - set(DEVELOPMENT)):
        records = fixture(work, manifest, panel)
        rows = features(work, panel, encoded)
        assert "labels" not in rows
        gold = torch.tensor([[v["gold"] for v in x["views"]] for x in records], device="cuda")
        q, k = rows["query"], rows["keys"]
        commitments = {"ids": [r["id"] for r in records], "families": [r["family"] for r in records], "arms": {}}
        for arm in ("frozen", *ARMS):
            torch.cuda.reset_peak_memory_stats()
            scores, elapsed = score_and_time(lambda: rank(arm, q, k))
            peak = torch.cuda.max_memory_allocated()
            reverse = rank(arm, q, k.flip(1)).flip(2)
            torch.testing.assert_close(scores, reverse, rtol=1e-5, atol=5e-6)
            assert torch.equal(margins(scores, gold).sign(), margins(reverse, gold).sign())
            info = {"label_metrics": evaluation(scores, gold), "signed_margins": oriented(scores, gold),
                    "rank_panel_ms": elapsed, "peak_cuda_bytes": peak, "candidate_order_parity": True}
            if panel in CONTROLLED:
                r, n = rows["request"], rows["note"]
                for name, input_ in (("only-request", r), ("only-note", n), ("additive", F.normalize((r+n)/2, dim=-1))):
                    outputs = rank(arm, input_, k)
                    check = evaluation(outputs, gold)
                    if name != "additive" or arm in {"affine", "nonlinear-k", "frozen"}:
                        assert check["whole"] == 0., (arm, name, check)
                    info[name] = oriented(outputs, gold)
            if arm == "nonlinear-qk":
                info["trained_head_interventions"] = {tag: oriented(rank(arm, q, k, setting), gold)
                    for tag, setting in (("disable-query", (False, True)), ("disable-key", (True, False)),
                                         ("disable-both", (False, False)))}
            if arm == "affine" and panel in CONTROLLED:
                projected, normalized_keys = states[arm].vectors(q, k, ARMS[arm])
                contrast = projected[:, 0] + projected[:, 3] - projected[:, 1] - projected[:, 2]
                key_delta = normalized_keys[:, 0] - normalized_keys[:, 1]
                info["unscaled_affine_contrast"] = (contrast * key_delta).sum(dim=-1).tolist()
            commitments["arms"][arm] = info
        if panel in CONTROLLED:
            contrast = q[:, 0] + q[:, 3] - q[:, 1] - q[:, 2]
            commitments["encoder_interaction_norm"] = contrast.norm(dim=-1).tolist()
            commitments["affine_margin_bands_from_validation"] = quartile
            corners = q.double().cpu().numpy()
            local = np.array([segment_distance(a, d, b, c) / 2 for a, b, c, d in corners])
            assert np.all(local <= np.linalg.norm(corners[:, 0]+corners[:, 3]-corners[:, 1]-corners[:, 2], axis=1)/4 + 1e-10)
            commitments["best_local_unit_affine_margin"] = local.tolist()
        metrics[panel] = commitments
    write_json(work / f"sealed-score-{seed}.json", {"protocol": PROTOCOL, "seed": seed, "gpu": GPU,
        "chosen_sha256": digest(selected_path), "source_sha256": digest(Path(__file__)), "panels": metrics})


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode", required=True)
    for mode in ("encode", "fit", "lock", "score", "score-all"):
        sub = commands.add_parser(mode)
        sub.add_argument("work", type=Path)
        if mode == "encode":
            sub.add_argument("assets", type=Path)
        if mode in {"fit", "score"}:
            sub.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    if args.mode == "encode":
        encode(args.work, args.assets)
    elif args.mode == "fit":
        fit(args.work, args.seed)
    elif args.mode == "lock":
        lock(args.work)
    elif args.mode == "score":
        score(args.work, args.seed)
    else:
        for seed in SEEDS:
            score(args.work, seed)
