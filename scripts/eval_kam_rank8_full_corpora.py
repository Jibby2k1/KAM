#!/usr/bin/env python3
"""Score a fixed rank-eight SVD on the two frozen 8K perplexity benchmarks."""

import argparse
from itertools import product
from pathlib import Path
from types import MethodType

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_linear_full_corpora import CORPORA, linear_files
from eval_kam_local_mixer_transfer import DEVICE, STRIDES, corpus_baseline, corpus_files, target_windows
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld13-rank8-full-corpora-v1"
WIDTH = 8192
RANK = 8
MAX_NLL = .01


def freeze(work, original):
    parent = original / "linear-full-corpora-manifest.json"
    raw = {parent.stem: digest(parent)}
    for corpus, seed in product(CORPORA, SEEDS):
        path = original / f"linear-full-{corpus}-{seed}.json"
        assert read(path)["manifest_sha256"] == digest(parent)
        raw[path.stem] = digest(path)
    write_json(work / "rank8-full-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "original_sha256": raw,
        "rank": RANK, "context": WIDTH, "noninferiority_nats": MAX_NLL,
    })


def run(work, original, owner, root, datasets, seed):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from audit_kam_linear_rank_truncation import factors
    from audit_kam_llama_local_rank import RankStack
    from kam_adapter_preservation import layers_for, load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    mark = work / "rank8-full-manifest.json"
    lock = read(mark)
    parent = original / "linear-full-corpora-manifest.json"
    ref = read(parent)
    assert lock["source_sha256"] == digest(Path(__file__))
    assert lock["original_sha256"][parent.stem] == digest(parent)
    pin, weights = linear_files(owner, seed)
    assert ref["weights"][str(seed)] == {"receipt": digest(pin), "adapter": digest(weights)}
    assert torch.cuda.get_device_name() == DEVICE
    model, _ = load_registered_model(root)
    stack = RankStack(model, "linear", seed=seed, layers=layers_for(model))
    stack.modules.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["adapter"])
    stack.modules.eval()
    compact_weights = 0
    with torch.no_grad():
        for mod in stack.modules:
            joined = mod.out.weight.double() @ mod.in_projection.weight.double() @ mod.down.weight.double()
            upper, lower = (x.float() for x in factors(mod.up.weight.double(), joined, (RANK,))[RANK])
            compact_weights += upper.numel() + lower.numel()

            def forward(_module, hidden, up=upper, down=lower):
                normalized = F.rms_norm(hidden, (hidden.shape[-1],))
                return hidden + F.linear(F.linear(normalized, down), up).to(hidden.dtype)

            mod.forward = MethodType(forward, mod)
    try:
        for corpus, folder in zip(CORPORA, datasets, strict=True):
            manifest, tokens = corpus_files(folder, corpus)
            pinned = ref["corpora"][corpus]
            assert (digest(manifest), digest(tokens)) == (pinned["manifest_sha256"], pinned["inputs_sha256"])
            spec = read(manifest)
            assert spec["model"] == list(model_identity(root)[:2])
            assert spec["tokenizer_sha256"] == digest(root / "model" / "tokenizer.json")
            assert spec["stride"] == STRIDES[corpus]
            if corpus == "wiki":
                tape = read(tokens)
                sources = [(torch.tensor(tape["tokens"], device="cuda"), np.asarray(tape["articles"]))]
                counts = np.asarray(spec["article_score_counts"])
            else:
                tape = torch.tensor(np.fromfile(tokens, dtype="<u4").astype(np.int64), device="cuda")
                sources = [(tape[r["start"]:r["start"] + r["tokens"]], None) for r in spec["reports"]]
                counts = np.asarray([r["tokens"] - 1 for r in spec["reports"]])
            totals = np.zeros(len(counts))
            observed = np.zeros(len(counts), dtype=np.int64)
            with torch.inference_mode(), mixed_precision(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                for i, (data, groups) in enumerate(sources):
                    sections = []
                    for left, start, stop in target_windows(len(data), WIDTH, spec["stride"]):
                        assert left <= start - 1 and stop - left - 1 <= WIDTH
                        hidden = model.model(input_ids=data[left:stop - 1][None], use_cache=False).last_hidden_state
                        loss = [F.cross_entropy(model.lm_head(h).float(), y, reduction="none" if groups is not None else "sum")
                                for h, y in zip(hidden[0, -(stop - start):].split(256),
                                                data[start:stop].split(256), strict=True)]
                        if groups is None:
                            observed[i] += stop - start
                            sections.append(torch.stack(loss).double().sum())
                        else:
                            group = groups[start:stop]
                            totals += np.bincount(group, weights=torch.cat(loss).tolist(), minlength=len(counts))
                            observed += np.bincount(group, minlength=len(counts))
                    if groups is None:
                        totals[i] = float(torch.stack(sections).sum())
            assert np.array_equal(counts, observed) and np.isfinite(totals).all()
            write_json(work / f"rank8-full-{corpus}-{seed}.json", {
                "manifest_sha256": digest(mark), "checkpoint_sha256": digest(weights), "seed": seed,
                "gpu": DEVICE, "stored_compact_weights": compact_weights,
                "targets": counts.tolist(), "source_nll": totals.tolist(),
            })
    finally:
        stack.close()


def summary(work, original, datasets, output):
    mark = work / "rank8-full-manifest.json"
    lock = read(mark)
    assert lock["source_sha256"] == digest(Path(__file__))
    parent = original / "linear-full-corpora-manifest.json"
    assert lock["original_sha256"][parent.stem] == digest(parent)
    original_manifest = read(parent)
    raw = {mark.stem: digest(mark), parent.stem: digest(parent)}
    result = {}
    for corpus, folder in zip(CORPORA, datasets, strict=True):
        counts, rows = None, []
        for seed in SEEDS:
            rt = original / f"linear-full-{corpus}-{seed}.json"
            nc = work / f"rank8-full-{corpus}-{seed}.json"
            dot = corpus_baseline(folder, corpus, seed, "dot")
            assert digest(rt) == lock["original_sha256"][rt.stem]
            assert digest(dot) == original_manifest["corpora"][corpus]["baseline"][dot.stem]
            ref, rank8 = read(rt)["results"][str(WIDTH)], read(nc)
            assert rank8["manifest_sha256"] == digest(mark) and rank8["seed"] == seed
            assert rank8["checkpoint_sha256"] == original_manifest["weights"][str(seed)]["adapter"]
            assert rank8["stored_compact_weights"] == 262144
            assert ref["targets"] == rank8["targets"]
            if counts is None:
                counts = ref["targets"]
            assert ref["targets"] == counts
            field = "article_nll_sums" if corpus == "wiki" else "nll_by_report"
            rows.append([ref["source_nll"], rank8["source_nll"], read(dot)["results"][str(WIDTH)][field]])
            raw.update({p.stem: digest(p) for p in (rt, nc, dot)})
        matrix = np.asarray(rows, dtype=float).mean(axis=0)
        counts = np.asarray(counts)
        assert matrix.shape == (3, len(counts)) and np.isfinite(matrix).all()
        draws = np.random.default_rng(581653).integers(len(counts), size=(10000, len(counts)))
        delta = matrix[1] - matrix[0]
        interval = np.quantile(delta[draws].sum(axis=1) / counts[draws].sum(axis=1), (.025, .975))
        result[corpus] = {
            "targets": int(counts.sum()), "ppl": dict(zip(("linear", "rank8", "dot"),
                np.exp(matrix.sum(axis=1) / counts.sum()).tolist(), strict=True)),
            "rank8_minus_linear_nats": float(delta.sum() / counts.sum()),
            "delta_paired95": interval.tolist(), "noninferiority_gate": bool(interval[1] <= MAX_NLL),
        }
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": raw, "results": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "summary"))
    parser.add_argument("work", type=Path)
    for arg in ("original", "owner", "model", "wiki", "govreport", "output"):
        parser.add_argument(f"--{arg}", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    corpora = (args.wiki, args.govreport)
    if args.phase == "freeze":
        freeze(args.work, args.original)
    elif args.phase == "run":
        run(args.work, args.original, args.owner, args.model, corpora, args.seed)
    else:
        summary(args.work, args.original, corpora, args.output)
