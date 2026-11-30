#!/usr/bin/env python3
"""Measure frozen answerability under target relocation in matched contexts."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_squad_answerability_transfer import SCORES, article_ci, weights
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, DECODE_CAP, SEEDS, keyed, read
from prepare_kam_squad_context_depth import POSITIONS, PROTOCOL, WIDTHS


READERS = ("tail-32", "flash")


def run(work, root, source, checkpoints, seed, width):
    import torch

    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens
    from eval_kam_qasper_sufficiency import audit_prompt, projection, state, unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest_path = work/"context-depth-manifest.json"
    spec = read(manifest_path)
    assert spec["protocol"] == PROTOCOL and spec["widths"] == list(WIDTHS)
    assert torch.cuda.get_device_name() == GPU
    qasper, paired, blend = weights(work)
    locks = {name: digest(work/name) for name in ("qasper-choice.json","objective-choice.json","blend-choice.json")}
    with torch.inference_mode():
        _, model, stack, _, receipt = load_trained(root, source, checkpoints, RUNS.index((seed, "answer_and_abstention")))
        assert receipt["adapter_sha256"] == qasper["adapter_sha256"][str(seed)]
        attention = RaggedAttention(model)
        stack.context(None, False)
        tokenizer, token_file = load_locked_tokenizer(root)
        assert digest(token_file) == spec["data_sha256"]["tokenizer"]
        marker = tokenizer.encode("INSUFFICIENT", add_special_tokens=False)[0]
        transform = projection(model.config.hidden_size)
        weight = torch.tensor([qasper["weights"], paired["weights"]], device="cuda", dtype=torch.float32).T
        bias = torch.tensor([qasper["bias"], paired["bias"]], device="cuda", dtype=torch.float32)

        telemetry, records = {}, {}
        layout_sequence = POSITIONS if SEEDS.index(seed) % 2 == 0 else POSITIONS[::-1]
        with attention.installed():
            for position in layout_sequence:
                key = f"{width}-{position}"
                inputs = work/f"{key}.json"
                assert digest(inputs) == spec["files_sha256"][key]
                groups = read(inputs)
                assert [[r["id"] for r in group] for group in groups] == [r["qids"] for r in spec["qids"]]
                for a,b in groups:
                    assert a["target_token_span"] == b["target_token_span"]
                    assert len(a["ids"]) == len(b["ids"]) == width-DECODE_CAP
                    assert all(keyed(r["ids"]) == r["input_sha256"] for r in (a,b))
                ordered = [r for group in groups for r in group]
                records[position] = {mode: [] for mode in READERS}
                telemetry[position] = {"causal_audit": {}, "first_seconds": {mode: [] for mode in READERS}}
                for i in range(0, len(ordered), BATCH):
                    current = ordered[i:i+BATCH]
                    data, indices, cursor, lengths = batch_tokens(attention, current)
                    assert data.shape == (BATCH,width)
                    rotate = (i//BATCH+SEEDS.index(seed)) % len(READERS)
                    for mode in READERS[rotate:] + READERS[:rotate]:
                        attention.mode = mode
                        if i == 0:
                            telemetry[position]["causal_audit"][mode] = audit_prompt(model, data, indices, cursor, lengths, transform)
                        torch.cuda.synchronize()
                        start = perf_counter()
                        hidden = state(model, data, indices, cursor-1)
                        logits = unembed(model, hidden)
                        projected = (hidden.float() @ transform) @ weight + bias
                        margin = canonical_margin(logits, marker)
                        values = torch.stack((margin, projected[:,0], projected[:,1], margin+blend["probe_weight"]*projected[:,0]), dim=1)
                        torch.cuda.synchronize()
                        telemetry[position]["first_seconds"][mode].append(perf_counter()-start)
                        records[position][mode].extend({"id": row["id"], **dict(zip(SCORES, record, strict=True))}
                                                       for row,record in zip(current, values.tolist(), strict=True))
    write_json(work/f"depth-{width}-{seed}.json", {"protocol": PROTOCOL, "width": width, "seed": seed, "gpu": GPU,
              "manifest_sha256": digest(manifest_path), "adapter_sha256": receipt["adapter_sha256"],
              "source_sha256": digest(Path(__file__)), "lock_sha256": locks, "telemetry": telemetry, "records": records})


def summary(work):
    manifest_path = work/"context-depth-manifest.json"
    spec = read(manifest_path)
    expected_ids = [qid for row in spec["qids"] for qid in row["qids"]]
    titles = np.array([r["title_sha256"] for r in spec["qids"]])
    hashes, packets = {}, {}
    qasper, _, _ = weights(work)
    for width, seed in product(WIDTHS, SEEDS):
        path = work/f"depth-{width}-{seed}.json"
        packet = read(path)
        assert (packet["protocol"], packet["seed"], packet["width"]) == (PROTOCOL,seed,width)
        assert packet["manifest_sha256"] == digest(manifest_path)
        assert packet["adapter_sha256"] == qasper["adapter_sha256"][str(seed)]
        for name, wanted in packet["lock_sha256"].items():
            assert digest(work/name) == wanted
        for position, mode in product(POSITIONS, READERS):
            assert [r["id"] for r in packet["records"][position][mode]] == expected_ids
            audit = packet["telemetry"][position]["causal_audit"][mode]
            assert audit == {"hidden": BATCH*4096, "logits": BATCH*128256}
        hashes[path.stem] = digest(path)
        packets[width,seed] = packet

    decisions, report = {}, {}
    for width, position, mode in product(WIDTHS, POSITIONS, READERS):
        directions = {}
        for head in SCORES:
            score = np.array([[r[head] for r in packets[width,seed]["records"][position][mode]] for seed in SEEDS])
            assert np.isfinite(score).all()
            delta = score[:,1::2]-score[:,::2]
            direction = (delta>0).astype(float) + .5*(delta==0)
            decisions[width,position,mode,head] = direction
            directions[head] = article_ci(direction,titles)
        seconds = [value for seed in SEEDS for value in packets[width,seed]["telemetry"][position]["first_seconds"][mode]]
        assert len(seconds)*BATCH == len(SEEDS)*len(expected_ids) and min(seconds)>0
        p50, p95 = np.quantile(seconds, (.5, .95))
        report[f"{width}-{position}-{mode}"] = {"directions": directions,
            "first_seconds_p50": float(p50), "first_seconds_p95": float(p95)}

    comparisons = {}
    for mode, head in product(READERS, SCORES):
        comparisons[f"last_minus_first_at_8k-{mode}-{head}"] = article_ci(
            decisions[8192,"last",mode,head]-decisions[8192,"first",mode,head],titles)
    for position, head in product(POSITIONS, SCORES):
        comparisons[f"tail32_minus_flash_at_8k-{position}-{head}"] = article_ci(
            decisions[8192,position,"tail-32",head]-decisions[8192,position,"flash",head], titles)
    diagnostics = {}
    for head in SCORES:
        shift_by_mode = {mode: decisions[8192,"last",mode,head] - decisions[8192,"first",mode,head] for mode in READERS}
        diagnostics[head] = article_ci(shift_by_mode["tail-32"] - shift_by_mode["flash"], titles)
    return {"protocol": PROTOCOL,"raw_sha256":hashes,"pairs":len(titles),"articles":len(set(titles)),
            "conditions":report,"paired_contrasts":comparisons,"exploratory_relocation_interaction_at_8k":diagnostics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    for name, fields in (("run",("work","root","source","checkpoints")),("summary",("work","output"))):
        command = commands.add_parser(name)
        for field in fields:
            command.add_argument(field,type=Path)
        if name == "run":
            command.add_argument("seed",type=int,choices=SEEDS)
            command.add_argument("width",type=int,choices=WIDTHS)
    args = parser.parse_args()
    if args.action == "run":
        run(args.work,args.root,args.source,args.checkpoints,args.seed,args.width)
    else:
        write_json(args.output,summary(args.work))
