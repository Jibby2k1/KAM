#!/usr/bin/env python3
"""Test dense processing of the question suffix against a matched adjacent span."""

import argparse
from itertools import product
from pathlib import Path
from types import ModuleType

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_nq_native_blind_relocation import LABELS
from eval_kam_squad_answerability_transfer import GRADER_SHA, article_ci, reader_metrics
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, DECODE_CAP, SEEDS, keyed, read

PROTOCOL = "kam-nq-dense-question-window-v1"
ARMS = ("tail-32", "question-window", "body-window", "tail-96")
SHARDS = 8
TIME_FIELDS = ("first_seconds", "generation_seconds", "first_peak_bytes", "generation_peak_bytes")


def windows(row):
    body_left, body_end = row["body"]
    small_tail_start = row["input_tokens"] + DECODE_CAP - 32
    rows = small_tail_start - body_end
    assert rows > 0 and body_end-rows >= body_left
    return {"question-window": (body_end, small_tail_start), "body-window": (body_end-rows, body_end)}


def freeze(native, material, output):
    spec, rows = read(native), read(material)
    assert spec["protocol"] == "kam-nq-native-blind-relocation-v1"
    assert spec["fixture_sha256"] == digest(material) and len(spec["pairs"]) == len(rows) == 64
    frozen = []
    for raw, pair in zip(rows, spec["pairs"], strict=True):
        locked = {}
        for label in LABELS:
            record = raw[label]
            assert pair[label] == {k: record[k] for k in pair[label]}
            assert keyed(record["ids"]) == record["input_sha256"]
            locked[label] = pair[label] | {"windows": windows(record)}
        frozen.append(locked)
    report = [r[label] for r in frozen for label in LABELS]
    extras = [r["windows"]["question-window"][1]-r["windows"]["question-window"][0] for r in report]
    write_json(output, {"protocol": PROTOCOL, "seeds": SEEDS, "arms": ARMS, "batch": BATCH, "shards": SHARDS,
        "native_manifest_sha256": digest(native), "fixture_source_sha256": digest(material),
        "tokenizer_sha256": spec["tokenizer_sha256"], "pairs": frozen,
        "extra_rows_min_max": (min(extras), max(extras)),
        "aggregate_question_minus_body_causal_pairs": sum(w*w for w in extras)})


def run(work, native, root, source, checkpoints, seed, shard):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention.bias import causal_lower_right
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, generate, packed, packing
    from eval_kam_qasper_sufficiency import audit_prompt, projection
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    class QuestionAttention(RaggedAttention):
        def read(self, q, k, v, scale=None):
            out = super().read(q, k, v, scale)
            if self.extra is not None:
                (qi, qc, qm), (ki, kc, km) = self.extra
                values = torch.ops.aten._flash_attention_forward.default(
                    packed(q, qi), packed(k, ki), packed(v, ki), qc, kc, qm, km, 0., True, False, scale=scale)[0]
                out.flatten(0, 1).index_copy_(0, qi, values)
            return out

    def set_arm(attention, mode, width, rows):
        attention.mode = "tail-96" if mode == "tail-96" else "tail-32"
        attention.extra = None
        if mode == "tail-96":
            ends = attention.plan.ends
            starts = [end-96 for end in ends]
            attention.plan.queries[mode] = packing(width, starts, ends)
            attention.plan.bounds[mode] = torch.tensor(list(zip(starts, ends, strict=True)), dtype=torch.int32,
                                                       device="cuda")
        elif mode in ARMS[1:3]:
            low, high = (list(x) for x in zip(*(r["windows"][mode] for r in rows), strict=True))
            attention.extra = packing(width, low, high), packing(width, [0]*len(high), high)

    def kernel_parity(attention, width, rows):
        q, k, v = (torch.randn((BATCH, width, h, 128), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                   for h in (32, 8, 8))
        set_arm(attention, "tail-32", width, rows)
        base = attention.read(q, k, v)
        errors = {}
        for mode in ARMS[1:3]:
            set_arm(attention, mode, width, rows)
            actual = attention.read(q, k, v)
            changed = torch.zeros((BATCH, width), device="cuda", dtype=torch.bool)
            maximum = 0.
            for i, row in enumerate(rows):
                start, stop = row["windows"][mode]
                expected = F.scaled_dot_product_attention(q[i:i+1,:,start:stop], k[i:i+1,:,:stop], v[i:i+1,:,:stop],
                    attn_mask=causal_lower_right(stop-start, stop), enable_gqa=True)[0].transpose(0, 1)
                torch.testing.assert_close(actual[i,start:stop], expected, atol=.012, rtol=.04)
                changed[i,start:stop] = True
                maximum = max(maximum, float((expected-actual[i,start:stop]).abs().max()))
            assert torch.equal(actual[~changed], base[~changed])
            errors[mode] = maximum
        return errors

    manifest = work/"nq-question-window-manifest.json"
    fixture = native/"nq-native-layout-cases.json"
    spec = read(manifest)
    assert spec["protocol"] == PROTOCOL and torch.cuda.get_device_name() == GPU
    assert spec["fixture_source_sha256"] == digest(fixture)
    assert spec["native_manifest_sha256"] == digest(native/"nq-native-layout-manifest.json")
    assert 0 <= shard < SHARDS
    cases, material = spec["pairs"], read(fixture)
    n = len(cases)//SHARDS
    first, stop = n*shard, n*(shard+1)
    selected = []
    for pair, raw in zip(cases[first:stop], material[first:stop], strict=True):
        for label in LABELS:
            fixed, row = pair[label], raw[label]
            assert all(row[k] == v for k,v in fixed.items() if k != "windows")
            assert {k: tuple(v) for k, v in fixed["windows"].items()} == windows(row)
            assert keyed(row["ids"]) == fixed["input_sha256"]
            selected.append(row | {"windows": fixed["windows"], "label": label})
    grader = native/"evaluate-v2.0.py"
    assert digest(grader) == GRADER_SHA
    official = ModuleType("publisher_squad_v2")
    exec(compile(grader.read_bytes(), grader.name, "exec"), official.__dict__)
    tokenizer, tok = load_locked_tokenizer(root)
    assert spec["tokenizer_sha256"] == digest(tok)
    records, telemetry, prompt_checks = {m: [] for m in ARMS}, {m: [] for m in ARMS}, {}
    parity = None
    with torch.inference_mode():
        _, model, stack, _, receipt = load_trained(root, source, checkpoints, RUNS.index((seed, "answer_and_abstention")))
        assert receipt["adapter_sha256"] == read(native/"qasper-choice.json")["adapter_sha256"][str(seed)]
        stack.context(None, False)
        attention = QuestionAttention(model)
        transform = projection(model.config.hidden_size)
        eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1, -1)
        with attention.installed():
            for at in range(0,len(selected),BATCH):
                rows = selected[at:at+BATCH]
                data, indices, cursor, lengths = batch_tokens(attention, rows)
                width = data.size(1)
                if parity is None:
                    torch.manual_seed(731263)
                    parity = kernel_parity(attention, width, rows)
                rotate = ((first*2+at)//BATCH + SEEDS.index(seed)) % len(ARMS)
                for arm in ARMS[rotate:]+ARMS[:rotate]:
                    set_arm(attention, arm, width, rows)
                    shape = f"{arm}-{width}"
                    if shape not in prompt_checks:
                        prompt_checks[shape] = audit_prompt(model, data, indices, cursor, lengths, transform)
                    ids, counts, _, stats = generate(model, data, indices, cursor, eos)
                    telemetry[arm].append(stats)
                    for row, tokens, count in zip(rows, ids, counts, strict=True):
                        text = tokenizer.decode(tokens[:count], skip_special_tokens=True)
                        records[arm].append({"id": row["id"], "label": row["label"],
                                             **reader_metrics(official, text, row["answers"])})
    write_json(work/f"nq-question-window-{seed}-{shard}.json", {"protocol": PROTOCOL, "seed": seed, "shard": shard,
        "device": GPU, "source_sha256": digest(Path(__file__)), "manifest_sha256": digest(manifest),
        "grader_sha256": digest(grader), "adapter_sha256": receipt["adapter_sha256"],
        "kernel_parity": parity, "prompt_checks": prompt_checks, "records": records, "times": telemetry})


def summarize(work):
    manifest = work/"nq-question-window-manifest.json"
    spec, lock = read(manifest), read(work/"qasper-choice.json")
    assert spec["protocol"] == PROTOCOL and tuple(spec["arms"]) == ARMS
    pairs = spec["pairs"]
    n = len(pairs)//SHARDS
    packets, hashes = {}, {}
    for seed, shard in product(SEEDS, range(SHARDS)):
        source = work/f"nq-question-window-{seed}-{shard}.json"
        raw = read(source)
        assert (raw["protocol"],raw["seed"],raw["shard"]) == (PROTOCOL, seed, shard)
        assert raw["manifest_sha256"] == digest(manifest) and raw["grader_sha256"] == GRADER_SHA
        assert raw["adapter_sha256"] == lock["adapter_sha256"][str(seed)] and raw["kernel_parity"]
        expected = [p[label]["id"] for p in pairs[shard*n:(shard+1)*n] for label in LABELS]
        for arm in ARMS:
            assert [r["id"] for r in raw["records"][arm]] == expected
            assert len(raw["times"][arm])*BATCH == len(expected)
        packets[seed,shard] = raw
        hashes[source.stem] = digest(source)
    fields = {"supported_f1": ("f1", "supported"), "supported_em": ("em", "supported"),
              "false_abstention": ("abstained", "supported"), "native_abstention": ("abstained", "unanswerable")}
    clusters = np.array([p["supported"]["title_sha256"] for p in pairs])
    all_cells, data = {}, {}
    for arm in ARMS:
        data[arm] = {}
        by_seed = [[r for shard in range(SHARDS) for r in packets[seed,shard]["records"][arm]] for seed in SEEDS]
        timing = [b for row in packets.values() for b in row["times"][arm]]
        for field, (metric, label) in fields.items():
            data[arm][field] = np.array([[r[metric] for r in rows if r["label"] == label] for rows in by_seed],dtype=float)
        all_cells[arm] = {field: article_ci(x, clusters) for field,x in data[arm].items()}
        all_cells[arm]["latency_and_memory"] = {
            field: np.quantile([r[field] for r in timing], (.5,.95)).tolist() for field in TIME_FIELDS}
    contrast_arms = (("question-window", "body-window"), ("question-window", "tail-32"), ("tail-96","tail-32"))
    contrasts = {(arm+"-minus-"+control): {k:article_ci(v-data[control][k], clusters) for k,v in data[arm].items()}
                 for arm,control in contrast_arms}
    effect = contrasts["question-window-minus-body-window"]["supported_f1"]
    native = contrasts["question-window-minus-tail-32"]["native_abstention"]
    return {"protocol": PROTOCOL, "raw_sha256": hashes, "manifest_sha256": digest(manifest), "pairs": len(pairs),
        "source_hashes": sorted({p["source_sha256"] for p in packets.values()}), "arms": all_cells,
        "contrasts": contrasts, "extra_rows_min_max": spec["extra_rows_min_max"],
        "aggregate_question_minus_body_causal_pairs": spec["aggregate_question_minus_body_causal_pairs"],
        "primary_gate": effect["article_mean"] >= .05 and effect["article_bootstrap95_given_seeds"][0] > 0,
        "passes_native_guardrail": native["article_mean"] >= -.02 and native["article_bootstrap95_given_seeds"][0] >= -.05}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    commands = (("freeze", ("native_manifest", "material","output")),
                ("run", ("work","native","root","source","checkpoints")),
                ("summary", ("work","output")))
    for action, names in commands:
        command = sub.add_parser(action)
        for name in names:
            command.add_argument(name, type=Path)
        if action == "run":
            command.add_argument("--seed", type=int, choices=SEEDS, required=True)
            command.add_argument("--shard", type=int, required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.native_manifest,args.material,args.output)
    elif args.action == "run":
        run(args.work,args.native,args.root,args.source,args.checkpoints,args.seed,args.shard)
    else:
        write_json(args.output,summarize(args.work))
