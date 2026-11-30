#!/usr/bin/env python3
"""Test position-preserving dense read windows against exactly matched causal work."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from types import ModuleType

import numpy as np

from audit_kam_natural_data import digest
from audit_kam_qasper_open_answer import normalize, span_in
from eval_kam_squad_answerability_transfer import GRADER_SHA, article_ci, reader_metrics
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, keyed, read

PROTOCOL = "kam-nq-position-anchors-v1"
ARMS = ("tail-32", "tail-96", "witness-anchor", "placebo-anchors")
CHUNK = 32
SHARDS = 4


def restore_original(row):
    front = row["views"]["first"]
    body_start, body_end = row["body_range"]
    start, end = row["witness_original"]
    size = end - start
    end_of_remaining_prefix = start + size
    original = (front[:body_start] + front[body_start+size:end_of_remaining_prefix]
                + front[body_start:body_start+size] + front[end_of_remaining_prefix:])
    assert len(original) == row["input_tokens"] and keyed(original) == row["original_sha256"]
    assert row["views"]["last"] == (original[:start] + original[end:body_end] + original[start:end]
                                     + original[body_end:])
    return original


def causal_pairs(starts):
    return sum(CHUNK * start + CHUNK * (CHUNK + 1) // 2 for start in starts)


def fixed_anchors(row, tokens, tokenizer):
    left, right = row["body_range"]
    witness_left, witness_right = row["witness_original"]
    width = 2 * CHUNK
    matches = []
    for start in range(max(left, witness_left-width+1), min(right-width, witness_right-1)+1):
        reach = min(start+width, witness_right) - max(start, witness_left)
        original_aliases = normalize(tokenizer.decode(tokens[max(start, witness_left):min(start+width, witness_right)]))
        count = sum(span_in(alias, original_aliases) for alias in row["answers"])
        if count == 0:
            continue
        min_delta = max(CHUNK, start+CHUNK-witness_left, witness_right-start-CHUNK)
        max_delta = min(start-left, right-start-width)
        if min_delta <= max_delta:
            matches.append((-count, min_delta, -reach, start, max_delta))
    for neg_count, lower, _, start, upper in sorted(matches):
        for delta in range(lower, upper+1):
            placebo = (start-delta, start+CHUNK+delta)
            placebo_text = (normalize(tokenizer.decode(tokens[p:p+CHUNK])) for p in placebo)
            if any(span_in(alias, part) for part in placebo_text for alias in row["answers"]):
                continue
            oracle = (start, start+CHUNK)
            assert left <= placebo[0] < placebo[0]+CHUNK <= witness_left
            assert witness_right <= placebo[1] < placebo[1]+CHUNK <= right
            assert placebo[0]+CHUNK <= oracle[0] and oracle[1]+CHUNK <= placebo[1]
            assert causal_pairs(oracle) == causal_pairs(placebo)
            return {"witness-anchor": oracle, "placebo-anchors": placebo,
                    "witness_aliases": -neg_count, "offset": delta}
    return None


def freeze(work, model):
    from prepare_kam_long_sparse import load_locked_tokenizer

    source, original = (work/name for name in ("nq-witness-relocation-manifest.json", "nq-witness-relocation-cases.json"))
    spec = read(source)
    assert spec["protocol"] == "kam-nq-disjoint-witness-relocation-v1" and spec["file_sha256"] == digest(original)
    tokenizer, token_path = load_locked_tokenizer(model)
    assert spec["tokenizer_sha256"] == digest(token_path)
    cases, exclusions = [], []
    for row in read(original):
        tokens = restore_original(row)
        anchors = fixed_anchors(row, tokens, tokenizer)
        if anchors is None:
            exclusions.append(row["id"])
            continue
        cases.append({k: row[k] for k in ("id", "title_sha256", "input_tokens", "original_sha256", "answers")}
                     | {"tokens": tokens, "anchors": anchors})
    excess = len(cases) % BATCH
    if excess:
        exclusions.extend(row["id"] for row in cases[-excess:])
        cases = cases[:-excess]
    assert len(cases) >= 32
    shard_batches = [len(cases)//BATCH//SHARDS + (index < len(cases)//BATCH%SHARDS) for index in range(SHARDS)]
    fixture = work/"nq-position-anchor-cases.json"
    write_json(fixture, cases)
    write_json(work/"nq-position-anchor-manifest.json", {"protocol": PROTOCOL, "arms": ARMS,
        "chunk": CHUNK, "batch": BATCH, "seeds": SEEDS, "source_sha256": digest(source),
        "fixture_sha256": digest(fixture), "tokenizer_sha256": digest(token_path), "excluded": exclusions,
        "shard_batches": shard_batches,
        "cases": [{k: v for k, v in row.items() if k not in {"tokens", "answers"}} for row in cases]})
    print(len(cases), "articles across", shard_batches, "batches; excluded IDs:", len(exclusions))


def run(work, root, source, checkpoints, seed, shard):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention.bias import causal_lower_right

    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, generate, packed, packing
    from eval_kam_qasper_sufficiency import audit_prompt, projection
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    class AnchorAttention(RaggedAttention):
        def read(self, q, k, v, scale=None):
            out = super().read(q, k, v, scale)
            if self.anchor is not None:
                (qi, qc, qm), (ki, kc, km) = self.anchor
                values = torch.ops.aten._flash_attention_forward.default(
                    packed(q, qi), packed(k, ki), packed(v, ki), qc, kc, qm, km, 0., True, False, scale=scale)[0]
                out.flatten(0, 1).index_copy_(0, qi, values)
            return out

    def extra_packing(width, starts):
        # List the first window of every document, followed by the second, so packing can
        # still calculate the correct batch offset for multiple segments from the same row.
        def combine(packs, maxima):
            indices = torch.cat(tuple(p[0] for p in packs))
            lengths = torch.cat(tuple(torch.diff(p[1]) for p in packs))
            offsets = torch.cat((lengths.new_zeros(1), torch.cumsum(lengths, 0, dtype=torch.int32)))
            return indices, offsets, max(maxima)

        per_segment = list(zip(*starts, strict=True))
        stops = [[s+CHUNK for s in segment] for segment in per_segment]
        q = [packing(width, a, b) for a, b in zip(per_segment, stops, strict=True)]
        k = [packing(width, [0]*len(stop), stop) for stop in stops]
        return combine(q, [CHUNK]*len(q)), combine(k, [max(stop) for stop in stops])

    def install_arm(attention, arm, width, rows):
        attention.mode = "tail-96" if arm == "tail-96" else "tail-32"
        attention.anchor = None
        if arm == "tail-96":
            ends = attention.plan.ends
            starts = [end-96 for end in ends]
            attention.plan.queries[arm] = packing(width, starts, ends)
            attention.plan.bounds[arm] = torch.tensor(list(zip(starts, ends, strict=True)),
                                                      device="cuda", dtype=torch.int32)
        elif arm in ARMS[2:]:
            extra = [row["anchors"][arm] for row in rows]
            assert all(starts[-1]+CHUNK <= end-32 for starts, end in zip(extra, attention.plan.ends, strict=True))
            attention.anchor = extra_packing(width, extra)

    def parity(attention, width, rows):
        data = [torch.randn((BATCH, width, h, 128), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                for h in (32, 8, 8)]
        install_arm(attention, "tail-32", width, rows)
        reference = attention.read(*data)
        output = {}
        q, k, v = data
        for arm in ARMS[2:]:
            install_arm(attention, arm, width, rows)
            observed = attention.read(*data)
            changed = torch.zeros((BATCH, width), device="cuda", dtype=torch.bool)
            max_abs = 0.
            for index, row in enumerate(rows):
                for start in row["anchors"][arm]:
                    end = start+CHUNK
                    expected = F.scaled_dot_product_attention(
                        q[index:index+1, :, start:end], k[index:index+1, :, :end], v[index:index+1, :, :end],
                        attn_mask=causal_lower_right(CHUNK, end), enable_gqa=True).transpose(1, 2)[0]
                    torch.testing.assert_close(observed[index, start:end], expected, atol=.012, rtol=.04)
                    changed[index, start:end] = True
                    max_abs = max(max_abs, float((observed[index, start:end] - expected).abs().max()))
            assert torch.equal(observed[~changed], reference[~changed])
            output[arm] = max_abs
        return output

    manifest, fixture = (work/name for name in ("nq-position-anchor-manifest.json", "nq-position-anchor-cases.json"))
    spec, rows = read(manifest), read(fixture)
    assert spec["protocol"] == PROTOCOL and spec["fixture_sha256"] == digest(fixture)
    assert torch.cuda.get_device_name() == GPU and 0 <= shard < SHARDS
    first = BATCH * sum(spec["shard_batches"][:shard])
    stop = first + BATCH * spec["shard_batches"][shard]
    selected = rows[first:stop]
    for row, locked in zip(selected, spec["cases"][first:stop], strict=True):
        assert locked == {k: row[k] for k in locked} and keyed(row["tokens"]) == row["original_sha256"]
    tokenizer, token_path = load_locked_tokenizer(root)
    assert spec["tokenizer_sha256"] == digest(token_path)
    grader = work/"evaluate-v2.0.py"
    assert digest(grader) == GRADER_SHA
    scoring = ModuleType("publisher_squad_v2")
    exec(compile(grader.read_bytes(), grader.name, "exec"), scoring.__dict__)
    checks, audit = {}, None
    records, times = {arm: [] for arm in ARMS}, {arm: [] for arm in ARMS}
    with torch.inference_mode():
        _, model, stack, _, receipt = load_trained(root, source, checkpoints,
                                                  RUNS.index((seed, "answer_and_abstention")))
        assert receipt["adapter_sha256"] == read(work/"qasper-choice.json")["adapter_sha256"][str(seed)]
        stack.context(None, False)
        attention = AnchorAttention(model)
        transform = projection(model.config.hidden_size)
        eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1, -1)
        with attention.installed():
            for at in range(0, len(selected), BATCH):
                batch = selected[at:at+BATCH]
                data, indices, cursor, lengths = batch_tokens(attention, [{"ids": row["tokens"]} for row in batch])
                width = data.size(1)
                if audit is None:
                    torch.manual_seed(731263)
                    audit = parity(attention, width, batch)
                offset = (first//BATCH + at//BATCH + SEEDS.index(seed)) % len(ARMS)
                for arm in ARMS[offset:]+ARMS[:offset]:
                    install_arm(attention, arm, width, batch)
                    shape = f"{arm}-{width}"
                    if shape not in checks:
                        checks[shape] = audit_prompt(model, data, indices, cursor, lengths, transform)
                    out, counts, _, telemetry = generate(model, data, indices, cursor, eos)
                    times[arm].append(telemetry)
                    for row, ids, count in zip(batch, out, counts, strict=True):
                        answer = tokenizer.decode(ids[:count], skip_special_tokens=True)
                        records[arm].append({"id": row["id"], **reader_metrics(scoring, answer, row["answers"])})
    write_json(work/f"nq-position-anchor-{seed}-{shard}.json", {"protocol": PROTOCOL, "seed": seed, "shard": shard,
        "gpu": GPU, "manifest_sha256": digest(manifest), "source_sha256": digest(Path(__file__)),
        "grader_sha256": digest(grader), "adapter_sha256": receipt["adapter_sha256"],
        "kernel_audit": audit, "causal_audit": checks, "records": records, "times": times})


def summarize(work):
    manifest = work/"nq-position-anchor-manifest.json"
    spec, locked = read(manifest), read(work/"qasper-choice.json")
    assert spec["protocol"] == PROTOCOL and tuple(spec["arms"]) == ARMS and spec["batch"] == BATCH
    cases, papers = spec["cases"], np.array([row["title_sha256"] for row in spec["cases"]])
    assert len(set(papers)) == len(cases)
    documents = [row["id"] for row in cases]
    shards = {}
    hashes = {}
    for seed, shard in product(SEEDS, range(SHARDS)):
        path = work/f"nq-position-anchor-{seed}-{shard}.json"
        row = read(path)
        assert (row["protocol"], row["seed"], row["shard"]) == (PROTOCOL, seed, shard)
        assert row["manifest_sha256"] == digest(manifest) and row["grader_sha256"] == GRADER_SHA
        assert row["adapter_sha256"] == locked["adapter_sha256"][str(seed)] and row["kernel_audit"]
        assert all(v == {"hidden": BATCH*4096, "logits": BATCH*128256} for v in row["causal_audit"].values())
        for arm in ARMS:
            offset = BATCH * sum(spec["shard_batches"][:shard])
            size = BATCH * spec["shard_batches"][shard]
            assert [r["id"] for r in row["records"][arm]] == documents[offset:offset+size]
            assert len(row["times"][arm]) * BATCH == size
        shards[seed, shard] = row
        hashes[path.stem] = digest(path)
    choices = ("f1", "em", "abstained")
    values, metrics = {}, {}
    for arm in ARMS:
        by_seed = [[record for shard in range(SHARDS) for record in shards[seed,shard]["records"][arm]]
                   for seed in SEEDS]
        values[arm] = {key: np.array([[row[key] for row in records] for records in by_seed]) for key in choices}
        times = [time for shard in shards.values() for time in shard["times"][arm]]
        metrics[arm] = {key: article_ci(values[arm][key], papers) for key in choices}
        for key in ("first_seconds", "generation_seconds", "first_peak_bytes", "generation_peak_bytes"):
            metrics[arm][key] = dict(zip(("p50", "p95"), np.quantile([t[key] for t in times], (.5,.95)).tolist(), strict=True))
    contrasts = {(arm+"-minus-"+other): {key: article_ci(values[arm][key].astype(float)-values[other][key], papers)
                  for key in choices} for arm, other in (("witness-anchor", "placebo-anchors"),
                    ("witness-anchor", "tail-32"), ("witness-anchor", "tail-96"), ("tail-96", "tail-32"))}
    primary = contrasts["witness-anchor-minus-placebo-anchors"]["f1"]
    return {"protocol": PROTOCOL, "n_articles": len(cases), "excluded": len(spec["excluded"]),
        "manifest_sha256": digest(manifest), "raw_sha256": hashes, "metrics": metrics, "contrasts": contrasts,
        "source_hashes": sorted({row["source_sha256"] for row in shards.values()}),
        "offset_summary": dict(Counter(t for t in (row["anchors"]["offset"] for row in cases))),
        "matched_qk_pairs_per_head_per_layer": sum(causal_pairs(row["anchors"]["witness-anchor"]) for row in cases),
        "primary_f1_gate": primary["article_mean"] >= .05 and primary["article_bootstrap95_given_seeds"][0] > 0}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for mode, fields in (("freeze", ("work", "model")), ("run", ("work", "root", "source", "checkpoints")),
                         ("summary", ("work", "output"))):
        sub = commands.add_parser(mode)
        for name in fields:
            sub.add_argument(name, type=Path)
        if mode == "run":
            sub.add_argument("--seed", type=int, required=True)
            sub.add_argument("--shard", type=int, required=True)
    args = cli.parse_args()
    if args.action == "freeze":
        freeze(args.work, args.model)
    elif args.action == "run":
        run(args.work, args.root, args.source, args.checkpoints, args.seed, args.shard)
    else:
        write_json(args.output, summarize(args.work))
