#!/usr/bin/env python3
"""Compare dense query windows at matched work across Llama layer bands."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_evidence_state_swaps import CORPORA, experiment_cases
from eval_kam_multilayer_evidence_probe import VIEWS
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, read

PROTOCOL = "kam-matched-layer-windows-v1"
BANDS = {
    "early": frozenset(range(16)),
    "middle": frozenset(range(8, 24)),
    "late": frozenset(range(16, 32)),
    "alternating": frozenset(range(0, 32, 2)),
}
ARMS = ("protected", "last-eight-all", *BANDS, "flash")
READOUTS = ("original-margin", "full-width")
N_LAYERS = 32


def dense_pairs(length, arm):
    if arm == "protected":
        return 0
    if arm == "flash":
        return N_LAYERS * length * (length + 1) // 2
    rows, layers = (8, N_LAYERS) if arm == "last-eight-all" else (16, len(BANDS[arm]))
    return layers * (rows * length - rows * (rows - 1) // 2)


def run(work, qasper, natural, root, source, checkpoints, corpus, seed):
    import torch

    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_open_answer import BatchAttention, RaggedAttention, batch_tokens, packing
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision
    from prepare_kam_long_sparse import load_locked_tokenizer

    class LayerAttention(RaggedAttention):
        arm = "protected"

        def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
            arm = self.arm
            if arm == "flash":
                self.mode = "flash"
            elif arm == "last-eight-all":
                self.mode = "last-eight"
            elif module.layer_idx in BANDS.get(arm, ()):
                self.mode = "last-sixteen"
            else:
                self.mode = "protected"
            return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)

    def batch_plan(lengths, width, arm):
        keys = packing(width, [0] * BATCH, lengths)
        modes = {"protected": 0}
        if arm == "last-eight-all":
            modes["last-eight"] = 8
        elif arm in BANDS:
            modes["last-sixteen"] = 16
        starts = {name: [n - count for n in lengths] for name, count in modes.items()}
        bounds = {name: torch.tensor(list(zip(st, lengths, strict=True)), dtype=torch.int32, device="cuda")
                  for name, st in starts.items()}
        queries = {name: packing(width, st, lengths) for name, st in starts.items() if modes[name]}
        return BatchAttention(tuple(lengths), width, keys, queries, bounds)

    lock = natural / "qasper-full-width-lock.json"
    parent = read(lock)
    chosen = read(qasper / "choice.json")
    assert parent["checkpoint_sha256"] == chosen["adapter_sha256"]
    assert parent["qasper_manifest_sha256"] == digest(qasper / "manifest.json")
    cases = experiment_cases(work, qasper, natural, corpus)
    device = torch.cuda.get_device_name()
    assert device == GPU
    with torch.inference_mode():
        _, model, stack, _, receipt = load_trained(root, source, checkpoints, RUNS.index((seed, "answer_and_abstention")))
        assert receipt["adapter_sha256"] == chosen["adapter_sha256"][str(seed)]
        stack.context(None, False)
        fixed = torch.tensor(parent["weights"], dtype=torch.float32, device="cuda")
        token, tokenizer_path = load_locked_tokenizer(root)
        assert digest(tokenizer_path) == read(qasper / "manifest.json")["source_inputs"]["tokenizer_sha256"]
        marker = token.encode("INSUFFICIENT", add_special_tokens=False)[0]
        prior, reader = RaggedAttention(model), LayerAttention(model)
        prior.mode = "tail-32"

        def query(data, indices, where):
            with mixed_precision():
                hidden = model.model(input_ids=data, use_cache=False).last_hidden_state[indices, where]
            logits = unembed(model, hidden)
            return logits, torch.stack((canonical_margin(logits, marker), hidden.float() @ fixed), dim=1)

        records, first_check = [], []
        for start in range(0, len(cases), BATCH):
            sample = cases[start:start+BATCH]
            assert len(sample) == BATCH
            variants = {}
            for i_view, view in enumerate(VIEWS):
                tokens = [{"ids": r["views"][view]} for r in sample]
                data, indices, cursor, lengths = batch_tokens(prior, tokens)
                where = cursor - 1
                if start == 0:
                    with prior.installed():
                        reference, _ = query(data, indices, where)
                    reader.arm = "last-eight-all"
                    reader.plan = batch_plan(lengths, data.size(1), reader.arm)
                    with reader.installed():
                        physical, _ = query(data, indices, where)
                    first_check.append({"view": view, "equal_vocabulary_logits": int((physical == reference).sum()),
                        "vocabulary_logits": physical.numel(), "same_top_tokens": int((reference.argmax(-1) == physical.argmax(-1)).sum()),
                        "max_abs_logit_difference": float((physical-reference).abs().max())})
                cut = (start//BATCH + i_view + SEEDS.index(seed)) % len(ARMS)
                stage = {}
                with reader.installed():
                    for arm in ARMS[cut:] + ARMS[:cut]:
                        reader.arm = arm
                        reader.plan = batch_plan(lengths, data.size(1), arm)
                        if start == 0:
                            query(data, indices, where)
                        torch.cuda.synchronize()
                        reference_memory = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        begin = perf_counter()
                        reader.plan = batch_plan(lengths, data.size(1), arm)
                        logits, scores = query(data, indices, where)
                        torch.cuda.synchronize()
                        elapsed = perf_counter()-begin
                        assert torch.isfinite(logits).all() and torch.isfinite(scores).all()
                        stage[arm] = {"scores": scores.tolist(), "first_decision_seconds": elapsed,
                                      "peak_extra_bytes": max(0, torch.cuda.max_memory_allocated()-reference_memory)}
                variants[view] = stage
                if i_view == 0:
                    works = {arm: [dense_pairs(v, arm) for v in lengths] for arm in ARMS}
                    assert all(works[arm] == works["middle"] for arm in BANDS)
                    assert all(a-b == 1024 for a,b in zip(works["last-eight-all"],works["middle"],strict=True))
                else:
                    assert [dense_pairs(v, "middle") for v in lengths] == works["middle"]
            records.append({"titles": [r["title_sha256"] for r in sample], "variants": variants, "dense_pairs_per_head": works})
    out = work / f"layer-windows-{corpus}-{seed}.json"
    write_json(out, {"protocol": PROTOCOL, "corpus": corpus, "seed": seed, "device": device,
        "manifest_sha256": digest(work/"multilayer-evidence-manifest.json"), "full_width_readout_sha256": digest(lock),
        "parent_adapter_sha256": receipt["adapter_sha256"], "source_sha256": digest(Path(__file__)),
        "audit_active_window": first_check, "batches": records})


def summarize(work):
    manifest = work/"multilayer-evidence-manifest.json"
    inputs = read(manifest)
    locked = work/"qasper-full-width-lock.json"
    status = read(locked)
    results, receipts = {}, {}
    for corpus in CORPORA:
        paper = np.array(inputs["cohorts"]["test"] if corpus == "qasper" else inputs["natural_titles"])
        blocks, audits = [], []
        for seed in SEEDS:
            path = work/f"layer-windows-{corpus}-{seed}.json"
            raw = read(path)
            assert (raw["protocol"],raw["corpus"],raw["seed"]) == (PROTOCOL,corpus,seed)
            assert raw["manifest_sha256"] == digest(manifest) and raw["full_width_readout_sha256"] == digest(locked)
            assert raw["parent_adapter_sha256"] == status["checkpoint_sha256"][str(seed)]
            assert [x for b in raw["batches"] for x in b["titles"]] == paper.tolist()
            receipts[path.stem] = digest(path)
            blocks.append(raw["batches"])
            audits.extend(raw["audit_active_window"])
        metrics, traits, periods = {}, {}, {}
        for arm in ARMS:
            scale = np.array([[[score for b in rows for score in b["variants"][view][arm]["scores"]]
                              for rows in blocks] for view in VIEWS])
            assert scale.shape == (2,len(SEEDS),len(paper),len(READOUTS))
            delta = scale[0] - scale[1]
            correct = (delta > 0) + .5 * (delta == 0)
            traits[arm] = correct
            metrics[arm] = {name: {"direction": article_ci(correct[..., i],paper), "margin": article_ci(delta[..., i],paper)}
                            for i,name in enumerate(READOUTS)}
            timings = [b["variants"][view][arm]["first_decision_seconds"] for rows in blocks for b in rows for view in VIEWS]
            memory = [b["variants"][view][arm]["peak_extra_bytes"] for rows in blocks for b in rows for view in VIEWS]
            periods[arm] = {"seconds_p50_p95": np.quantile(timings,(.5,.95)).tolist(),
                            "peak_extra_bytes_p50_p95": np.quantile(memory,(.5,.95)).tolist()}
        pair = {arm: {label: article_ci(traits["middle"][..., i]-traits[arm][..., i],paper) for i,label in enumerate(READOUTS)}
                for arm in ARMS if arm != "middle"}
        primary = pair["alternating"]["original-margin"]
        results[corpus] = {"metrics": metrics, "middle_minus": pair, "latency": periods, "legacy_shape_audit": audits,
                           "passes_5pp_vs_alternating": primary["article_mean"]>=.05 and primary["article_bootstrap95_given_seeds"][0]>0}
    return {"protocol": PROTOCOL, "raw_sha256": receipts, "manifest_sha256": digest(manifest),
            "full_width_readout_sha256": digest(locked), "corpora": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    infer = sub.add_parser("run")
    for key in ("work","qasper","natural","root","source","checkpoints"):
        infer.add_argument(key,type=Path)
    infer.add_argument("corpus",choices=CORPORA)
    infer.add_argument("seed",type=int,choices=SEEDS)
    aggregate = sub.add_parser("summary")
    aggregate.add_argument("work",type=Path)
    aggregate.add_argument("output",type=Path)
    args = p.parse_args()
    if args.mode == "run":
        run(args.work,args.qasper,args.natural,args.root,args.source,args.checkpoints,args.corpus,args.seed)
    else:
        write_json(args.output,summarize(args.work))
