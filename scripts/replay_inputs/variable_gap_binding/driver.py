"""Fit paired variable-gap learners and score fixed held checkpoint tests."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import gap_model
from gap_model import FRONTS, build
from gap_panel import SHIFTS, assemble, fixtures
from panel import A
from raw_base import atomic_json, parameter_count
from raw_labels import AGES, ARCH, GROUPS, OBJECTIVES, SEEDS, init_sha, metric, model_call, tensors, timer


def fit(base, seed, front, device, short):
    ages = (0, 2, 4) if short else AGES
    source = assemble(ages[-1] * GROUPS, seed, "train", all_queries=False, iid=True, shifts=("short",))["short"]
    dev = assemble(16 if short else 256, 293831, "dev", shifts=("short",))["short"]
    keys = {"train": source.digest(), "dev": dev.digest()}
    xt, yt, gold, _, _ = tensors(source.view, device)
    words, _, _, _, slots = source.view
    values = np.take_along_axis(words[:, 0, 0], slots[:, 0], -1) - A
    codes = (values * (2 ** np.arange(4))).sum(-1)
    support = np.bincount(codes, minlength=16).tolist()
    assert support == [len(words) // 16] * 16
    xd = tensors(dev.view, device)
    out = base / str(seed) / front
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    for arm in ARCH:
        by_loss = {}
        for obj in OBJECTIVES:
            net = build(seed, arm, front)
            initial = init_sha(net)
            net = net.to(device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01, fused=device.type=="cuda")
            start = timer(device)
            training = 0.
            scores = {}
            losses = []
            for step in range(ages[-1]+1):
                if step in ages:
                    training += timer(device) - start
                    scores[step] = metric(net, xd, device)
                    ck = out / f"{arm}-{obj}-{step}.pt"
                    tmp = ck.with_suffix(".pending")
                    torch.save({"stamp": (seed, front, arm, obj, step, keys["train"]),
                                "model": net.state_dict()}, tmp)
                    tmp.replace(ck)
                    start = timer(device)
                if step == ages[-1]:
                    break
                net.train()
                sl = slice(step * GROUPS * 2, (step + 1) * GROUPS * 2)
                logits, ptr, _ = model_call(net, xt[sl], device)
                loss = F.cross_entropy(logits, yt[sl]) + (0.5 if obj == "pointer" else 0.0) * F.nll_loss(ptr, gold[sl])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            assert torch.isfinite(torch.stack(losses)).all()
            by_loss[obj] = {"init_sha256": initial, "parameters": parameter_count(net),
                            "optimizer_seconds": training, "dev": scores}
            print(seed, front, arm, obj, scores[ages[-1]], flush=True)
        assert by_loss["answer"]["init_sha256"] == by_loss["pointer"]["init_sha256"]
        report[arm] = by_loss
    assert report["kam"]["answer"]["init_sha256"] == report["live_qk"]["answer"]["init_sha256"]
    atomic_json(out / "fit.safe.json", {"seals": keys, "targets": len(yt), "steps": ages[-1], "train_assignment_counts": support, "arms": report})


@torch.inference_mode()
def geometry(net, panel, device):
    data = tensors(panel.view, device)
    lag = torch.from_numpy(np.broadcast_to(panel.record_lags[:, None, :], panel.view[4].shape).copy().reshape(-1, 4))
    lag = lag.repeat_interleave(2, dim=0).to(device)
    statistics = {}
    for x, y, g, s, slots, delays in zip(*(a.split(256) for a in (*data, lag)), strict=True):
        logits, attention, by_head = model_call(net, x, device)
        at = torch.arange(len(y), device=device)
        slot_gold = slots == g[:, None]
        v = attention[at[:, None], slots].double()
        z = v.logsumexp(-1)
        pg = attention[at, g].double()
        exact = attention.argmax(-1) == g
        delays = delays[slot_gold]
        mixed_gap = pg - v.masked_fill(slot_gold, float("-inf")).logsumexp(-1) + np.log(3.)
        head_slots = by_head.gather(-1, slots[:, None, :].expand(-1, by_head.shape[1], -1)).double()
        per_head = (head_slots.masked_fill(~slot_gold[:, None, :], float("-inf")).logsumexp(-1)
                    - head_slots.masked_fill(slot_gold[:, None, :], float("-inf")).logsumexp(-1) + np.log(3.))
        for name, result in (("find_type_nll", -z), ("within_type_nll", z - pg), ("address_nll", -pg), ("mixed_gap", mixed_gap),
                             ("head_gap", per_head), ("exact", exact), ("delay", delays)):
            statistics.setdefault(name, []).append(result.cpu())
    measures = {name: torch.cat(rows) for name, rows in statistics.items()}
    age_bands = {}
    for delay in measures["delay"].unique().tolist():
        mask = measures["delay"] == delay
        age_bands[delay] = {"inputs": int(mask.sum()), "exact": float(measures["exact"][mask].double().mean())}
    report = {k: measures[k].mean(dim=0).tolist() for k in ("find_type_nll", "within_type_nll", "address_nll", "mixed_gap", "head_gap")}
    assert abs(report["find_type_nll"] + report["within_type_nll"] - report["address_nll"]) < 1e-8
    return {**report, "by_delay": age_bands}


@torch.inference_mode()
def mechanisms(net, panel, device, n):
    assert panel.view[0].shape[1:3] == (4, 2)
    rec_view = tuple(v[:n] for v in panel.view)
    x, y, gold, sham, _ = tensors(rec_view, device)
    table = torch.arange(len(x), device=device) // 8
    old_query = torch.from_numpy(panel.query_old[:n]).to(device)[table]
    at = torch.arange(len(x), device=device)
    first_is_older = x[at, old_query] < 24
    donor_row = at ^ torch.where(first_is_older, 4, 2)
    donor = x[donor_row]
    assert torch.equal((x != donor).sum(-1), torch.ones_like(y))
    assert (x[at, old_query] != donor[at, old_query]).all()
    assert torch.equal(y[donor_row], 1-y)
    assert (gold[donor_row] != gold).all()
    bank = {}
    for xi, yi, target, other, di, dy, new_target in zip(*(part.split(128) for part in (
        x, y, gold, sham, donor, y[donor_row], gold[donor_row])), strict=True):
        front = net.token_embedding
        b = len(xi)
        cursor = torch.arange(b, device=device)
        query = torch.full((b,), xi.shape[-1] - 1, dtype=torch.long, device=device)
        filler = torch.full_like(query, xi.shape[-1] - 13)
        try:
            front.capture = True
            native_donor = model_call(net, di, device)
            contribution = front.contribution[cursor, query].clone()
            front.capture = False
            native = model_call(net, xi, device)
            cases = {"native": native, "donor": native_donor}
            for label, pos, content in (("query_patch", query, contribution), ("filler_patch", filler, contribution),
                                        ("query_delete", query, torch.zeros_like(contribution)),
                                        ("filler_delete", filler, torch.zeros_like(contribution)),
                                        ("target_delete", target, torch.zeros_like(contribution)),
                                        ("wrong_delete", other, torch.zeros_like(contribution))):
                front.patch = (pos, content)
                cases[label] = model_call(net, xi, device)
                front.patch = None
        finally:
            front.patch = None
            front.capture = False
            front.contribution = None
        for label, (p, addr, _) in cases.items():
            answer = p.argmax(-1)
            chosen = addr.argmax(-1)
            donor_margin = (p[:, 1] - p[:, 0]) * (2.0 * dy - 1.0)
            bank.setdefault(label, []).append(torch.stack((
                (answer == yi).reshape(-1, 2).all(-1), (answer == dy).reshape(-1, 2).all(-1),
                (chosen == target).reshape(-1, 2).all(-1), (chosen == new_target).reshape(-1, 2).all(-1),
                (addr[cursor, new_target] - addr[cursor, target]).reshape(-1, 2).mean(-1),
                donor_margin.reshape(-1, 2).mean(-1),
            ), dim=-1).double().cpu())
    keys = ("recipient_both", "donor_both", "recipient_pointer_both", "donor_pointer_both", "donor_log_mass_advantage",
            "donor_logit_margin")
    return {label: dict(zip(keys, torch.cat(rows).mean(0).tolist(), strict=True)) for label, rows in bank.items()}


def held(base, seed, front, device, short):
    def single(role, rng, n, *, iid=False, all_queries=True):
        return assemble(n, rng, role, shifts=("short",), iid=iid, all_queries=all_queries)["short"]
    sizes = 13 if short else 384
    ages = (0, 2, 4) if short else AGES
    for s, f in ([(seed, front)] if short else [(s, f) for s in SEEDS for f in FRONTS]):
        assert (base / str(s) / f / "fit.safe.json").is_file()
    panels = assemble(sizes, 983311, "test")
    panels["fresh_fit_role"] = single("train", 662113, sizes)
    panels["iid"] = single("test", 619003, 128 if short else 1024, iid=True, all_queries=False)
    vectors = {r: tensors(p.view, device) for r, p in panels.items()}
    source = base / str(seed) / front
    receipt = json.loads((source / "fit.safe.json").read_text())
    summaries = {}
    for arm in ARCH:
        by_objective = {}
        for obj in OBJECTIVES:
            net = build(seed, arm, front).to(device).eval()
            trace = {}
            for step in ages:
                ck = torch.load(source / f"{arm}-{obj}-{step}.pt", weights_only=True, map_location="cpu")
                assert ck["stamp"] == (seed, front, arm, obj, step, receipt["seals"]["train"])
                net.load_state_dict(ck["model"])
                row = {k: metric(net, d, device, causal=step==ages[-1] and k in SHIFTS) for k, d in vectors.items()}
                row["geometry"] = {k: geometry(net, panels[k], device) for k in SHIFTS}
                if step in (0, 256, 1024, ages[-1]):
                    row["mechanism"] = {k: mechanisms(net, panels[k], device, 9 if short else 128)
                                        for k in ("short", "record_long", "both_long")}
                trace[step] = row
            by_objective[obj] = trace
        summaries[arm] = by_objective
    atomic_json(source / "held.safe.json", {"panel_hashes": {k: p.digest() for k, p in panels.items()},
                                          "pairs": {k: p.view[1].size // 2 for k, p in panels.items()},
                                          "arms": summaries})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("fixture", "fixture_cuda", "fit", "held"))
    cli.add_argument("output", type=Path)
    cli.add_argument("seed", type=int, choices=SEEDS)
    cli.add_argument("front", choices=FRONTS)
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    short = args.role.startswith("fixture")
    device = torch.device("cpu" if args.role == "fixture" else "cuda")
    sdpa = torch.nn.attention.SDPBackend
    with torch.nn.attention.sdpa_kernel(sdpa.MATH if device.type == "cpu" else sdpa.FLASH_ATTENTION):
        if args.role == "fixture":
            fixtures()
            gap_model.fixtures()
        if short or args.role == "fit":
            fit(args.output, args.seed, args.front, device, short)
        if short or args.role == "held":
            held(args.output, args.seed, args.front, device, short)
