#!/usr/bin/env python3
"""Swap answer-facing states between paired evidence edits at fixed Llama layers."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_multilayer_evidence_probe import POLICIES, VIEWS, read_cases
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, read

PROTOCOL = "kam-evidence-state-swaps-v1"
CORPORA = ("qasper", "natural-questions")
BOUNDARIES = (7, 15, 23, 31)
PATCH_WIDTHS = (1, 8)
READOUTS = ("original-margin", "full-width")


def experiment_cases(work, qasper, natural, corpus):
    manifest = work / "multilayer-evidence-manifest.json"
    spec = read(manifest)
    assert spec["protocol"] == "kam-multilayer-evidence-probe-v1"
    if corpus == "qasper":
        path = qasper / "manifest.json"
        assert digest(path) == spec["qasper_sha256"]
        rows = read_cases(qasper / "test.json", read(path)["cases"]["test"], spec["qasper_tokens_sha256"]["test"], corpus)
        chosen = [row for row in rows if "views" in row]
        assert [r["title_sha256"] for r in chosen] == spec["cohorts"]["test"]
        return chosen
    path = natural / "witness-edit-manifest.json"
    assert digest(path) == spec["nq_sha256"]
    rows = read_cases(natural / "witness-edit-fixture.json", read(path)["cases"], spec["nq_tokens_sha256"], corpus)
    assert [r["title_sha256"] for r in rows] == spec["natural_titles"]
    return rows


def run(work, qasper, natural, model_root, source, checkpoints, corpus, seed):
    import torch

    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision
    from prepare_kam_long_sparse import load_locked_tokenizer

    def forward(model, data, rows, positions, *, capture=False, patch=None):
        saves = {}
        handles = []

        def save(layer):
            def hook(_module, _inputs, result):
                saves[layer] = result[rows[:, None], positions].clone()
            return hook

        try:
            if capture:
                handles = [model.model.layers[layer].register_forward_hook(save(layer)) for layer in BOUNDARIES]
            if patch is not None:
                layer, width, replacement = patch

                def change(_module, _inputs, result):
                    result[rows[:, None], positions[:, -width:]] = replacement[:, -width:]
                    return result

                handles.append(model.model.layers[layer].register_forward_hook(change))
            with mixed_precision():
                output = model.model(input_ids=data, use_cache=False).last_hidden_state
                final = output[rows, positions[:, -1]]
            logits = unembed(model, final)
        finally:
            for hook in handles:
                hook.remove()
        assert torch.isfinite(logits).all() and torch.isfinite(final).all()
        return logits, final, saves

    cases = experiment_cases(work, qasper, natural, corpus)
    fit = read(qasper / "choice.json")
    lock = natural / "qasper-full-width-lock.json"
    chosen = read(lock)
    assert chosen["checkpoint_sha256"] == fit["adapter_sha256"] and chosen["qasper_manifest_sha256"] == digest(qasper / "manifest.json")
    assert torch.cuda.get_device_name() == GPU
    results = {mode: [] for mode in POLICIES}
    negative_control_exact, final_swap_exact = 0, 0
    with torch.inference_mode():
        _, model, stack, _, receipt = load_trained(model_root, source, checkpoints, RUNS.index((seed, "answer_and_abstention")))
        assert receipt["adapter_sha256"] == fit["adapter_sha256"][str(seed)]
        stack.context(None, False)
        attention = RaggedAttention(model)
        tokenizer, tokens_path = load_locked_tokenizer(model_root)
        assert digest(tokens_path) == read(qasper / "manifest.json")["source_inputs"]["tokenizer_sha256"]
        marker = tokenizer.encode("INSUFFICIENT", add_special_tokens=False)[0]
        wide = torch.tensor(chosen["weights"], device="cuda", dtype=torch.float32)

        def scores(evaluation):
            logits, state, _ = evaluation
            return torch.stack((canonical_margin(logits, marker), state.float() @ wide), dim=-1).tolist()

        with attention.installed():
            for start in range(0, len(cases), BATCH):
                rows = cases[start:start + BATCH]
                assert len(rows) == BATCH
                removed, sham = ([item["views"][view] for item in rows] for view in VIEWS)
                assert all(len(a) == len(b) and a[-8:] == b[-8:] and a != b for a, b in zip(removed, sham, strict=True))
                payloads = {name: [{"ids": ids} for ids in view] for name, view in zip(VIEWS, (removed, sham), strict=True)}
                for mode in POLICIES:
                    attention.mode = mode
                    host_data = {}
                    first = {}
                    for view, payload in payloads.items():
                        data, indices, cursor, _ = batch_tokens(attention, payload)
                        locations = cursor[:, None] + torch.arange(-max(PATCH_WIDTHS), 0, device=data.device)
                        host_data[view] = (data, indices, locations)
                        first[view] = forward(model, *host_data[view], capture=True)
                    assert torch.equal(host_data[VIEWS[0]][2], host_data[VIEWS[1]][2])
                    panel = {"ids": [item["title_sha256"] for item in rows],
                             "original": {view: scores(base) for view, base in first.items()}, "crossed": {}}
                    for layer in BOUNDARIES:
                        for width in PATCH_WIDTHS:
                            readings = {}
                            for host, donor in (VIEWS, VIEWS[::-1]):
                                new = forward(model, *host_data[host], patch=(layer, width, first[donor][2][layer]))
                                if layer == BOUNDARIES[-1]:
                                    assert torch.equal(new[0], first[donor][0]) and torch.equal(new[1], first[donor][1])
                                    final_swap_exact += BATCH
                                if start == 0:
                                    same = forward(model, *host_data[host], patch=(layer, width, first[host][2][layer]))
                                    assert torch.equal(same[0], first[host][0]) and torch.equal(same[1], first[host][1])
                                    negative_control_exact += BATCH
                                readings[host] = scores(new)
                            panel["crossed"][f"{layer+1}:{width}"] = readings
                    results[mode].append(panel)
    filename = work / f"state-swaps-{corpus}-{seed}.json"
    write_json(filename, {"protocol": PROTOCOL, "corpus": corpus, "seed": seed, "device": GPU,
        "fixture_manifest_sha256": digest(work / "multilayer-evidence-manifest.json"), "wide_probe_sha256": digest(lock),
        "adapter_sha256": receipt["adapter_sha256"], "source_sha256": digest(Path(__file__)),
        "self_patch_bitwise_rows": negative_control_exact, "final_patch_bitwise_rows": final_swap_exact, "results": results})


def summarize(work):
    manifest = work / "multilayer-evidence-manifest.json"
    spec = read(manifest)
    lock = work / "qasper-full-width-lock.json"
    wide = read(lock)
    receipts, datasets = {}, {}
    for corpus in CORPORA:
        keys = spec["cohorts"]["test"] if corpus == CORPORA[0] else spec["natural_titles"]
        papers = np.array(keys)
        assert len(papers) % BATCH == 0
        shards = []
        for seed in SEEDS:
            path = work / f"state-swaps-{corpus}-{seed}.json"
            packet = read(path)
            assert (packet["protocol"], packet["corpus"], packet["seed"]) == (PROTOCOL, corpus, seed)
            assert packet["fixture_manifest_sha256"] == digest(manifest) and packet["wide_probe_sha256"] == digest(lock)
            assert packet["adapter_sha256"] == wide["checkpoint_sha256"][str(seed)]
            assert packet["self_patch_bitwise_rows"] == len(POLICIES) * len(BOUNDARIES) * len(PATCH_WIDTHS) * len(VIEWS) * BATCH
            assert packet["final_patch_bitwise_rows"] == len(POLICIES) * len(PATCH_WIDTHS) * len(VIEWS) * len(papers)
            for policy in POLICIES:
                assert [code for row in packet["results"][policy] for code in row["ids"]] == keys
            receipts[path.stem] = digest(path)
            shards.append(packet["results"])

        def readout_series(policy, variant, idx):
            values = [[pair for row in x[policy] for pair in (
                row["original"] if variant == "original" else row["crossed"][variant])[VIEWS[idx]]] for x in shards]
            out = np.array(values)
            assert out.shape == (len(SEEDS), len(papers), len(READOUTS)) and np.isfinite(out).all()
            return out

        panels = {}
        for policy in POLICIES:
            delta = readout_series(policy, "original", 0) - readout_series(policy, "original", 1)
            patched = {}
            variants = [f"{layer+1}:{width}" for layer in BOUNDARIES for width in PATCH_WIDTHS]
            for variant in variants:
                crossed = readout_series(policy, variant, 0) - readout_series(policy, variant, 1)
                transport = (delta - crossed) / 2
                residual = (delta + crossed) / 2
                assert np.allclose(transport + residual, delta, atol=1e-12)
                if variant.startswith("32:"):
                    assert np.array_equal(transport, delta) and not residual.any()
                patched[variant] = {label: {
                    "transported_margin": article_ci(transport[..., i], papers),
                    "nonpatched_margin": article_ci(residual[..., i], papers),
                    "crossed_edit_direction": article_ci((crossed[..., i] > 0) + .5 * (crossed[..., i] == 0), papers)}
                    for i, label in enumerate(READOUTS)}
            panels[policy] = {"ordinary_edit_margin": {label: article_ci(delta[..., i], papers) for i, label in enumerate(READOUTS)},
                              "ordinary_edit_direction": {label: article_ci((delta[..., i] > 0) + .5 * (delta[..., i] == 0), papers)
                                                          for i, label in enumerate(READOUTS)},
                              "patches": patched}
        datasets[corpus] = panels
    return {"protocol": PROTOCOL, "fixture_manifest_sha256": digest(manifest), "wide_probe_sha256": digest(lock),
            "raw_sha256": receipts, "datasets": datasets}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    infer = sub.add_parser("run")
    for name in ("work", "qasper", "natural", "model_root", "source", "checkpoints"):
        infer.add_argument(name, type=Path)
    infer.add_argument("corpus", choices=CORPORA)
    infer.add_argument("seed", type=int, choices=SEEDS)
    aggregate = sub.add_parser("summary")
    aggregate.add_argument("work", type=Path)
    aggregate.add_argument("output", type=Path)
    args = p.parse_args()
    if args.action == "run":
        run(args.work, args.qasper, args.natural, args.model_root, args.source, args.checkpoints, args.corpus, args.seed)
    else:
        write_json(args.output, summarize(args.work))
