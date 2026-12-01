#!/usr/bin/env python3
"""Test the matched linear adapter on complete WikiText-103 and GovReport."""

import argparse
from itertools import product
from math import exp
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_local_mixer_transfer import DEVICE, STRIDES, WIDTHS, corpus_baseline, corpus_files, target_windows
from kam_adapter_preservation import LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld13-linear-full-corpora-v1"
CORPORA = ("wiki", "govreport")
MIN_GAIN = .005


def linear_files(owner, seed):
    digest_name = key(seed, LOW_RATE_KL_RECIPE, "linear")
    return (owner / f"llama-local-rank-{seed}-linear.json",
            owner / f"{seed}-linear" / f"adapter-{digest_name}.pt")


def freeze(work, owner, mixer_work, datasets):
    parent = owner / "llama-local-rank-manifest.json"
    existing = mixer_work / "local-mixer-transfer-manifest.json"
    lock = read(existing)
    pinned = {}
    for seed in SEEDS:
        r, weights = linear_files(owner, seed)
        row = read(r)
        assert row["manifest_sha256"] == digest(parent) and row["checkpoint_sha256"] == digest(weights)
        pinned[str(seed)] = {"receipt": digest(r), "adapter": digest(weights)}
    for corpus, folder in zip(CORPORA, datasets, strict=True):
        a, b = corpus_files(folder, corpus)
        spec = lock["corpora"][corpus]
        assert digest(a) == spec["manifest_sha256"] and digest(b) == spec["inputs_sha256"]
    write_json(work / "linear-full-corpora-manifest.json", {"protocol": PROTOCOL,
        "source_sha256": digest(Path(__file__)), "rank_source_sha256": digest(parent),
        "transfer_manifest_sha256": digest(existing), "corpora": lock["corpora"], "weights": pinned,
        "primary_width": 8192, "relative_gain_minimum": MIN_GAIN, "scores_seeds": SEEDS})


def run(work, owner, root, datasets, seed):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from audit_kam_llama_local_rank import RankStack
    from kam_adapter_preservation import layers_for, load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    file = work / "linear-full-corpora-manifest.json"
    s = read(file)
    assert s["source_sha256"] == digest(Path(__file__)) and s["protocol"] == PROTOCOL
    assert digest(owner / "llama-local-rank-manifest.json") == s["rank_source_sha256"]
    pin, weights = linear_files(owner, seed)
    assert s["weights"][str(seed)] == {"receipt": digest(pin), "adapter": digest(weights)}
    assert torch.cuda.get_device_name() == DEVICE
    model, _ = load_registered_model(root)
    stack = RankStack(model, "linear", seed=seed, layers=layers_for(model))
    artifact = torch.load(weights, map_location="cpu", weights_only=True)
    assert artifact["identity"]["arm"] == "linear" and artifact["identity"]["seed"] == seed
    stack.modules.load_state_dict(artifact["adapter"])
    stack.modules.eval()
    stack.reset()
    for corpus, folder in zip(CORPORA, datasets, strict=True):
        mark, tokens = corpus_files(folder, corpus)
        q = s["corpora"][corpus]
        assert digest(mark) == q["manifest_sha256"] and digest(tokens) == q["inputs_sha256"]
        source = read(mark)
        assert source["model"] == list(model_identity(root)[:2])
        assert source["tokenizer_sha256"] == digest(root / "model" / "tokenizer.json")
        stride = STRIDES[corpus]
        assert source["stride"] == stride
        if corpus == "wiki":
            figure = read(tokens)
            stream = torch.tensor(figure["tokens"], device="cuda")
            sources = ((stream, np.asarray(figure["articles"])),)
            counts = np.asarray(source["article_score_counts"])
        else:
            tape = torch.tensor(np.fromfile(tokens, dtype="<u4").astype(np.int64), device="cuda")
            sources = [(tape[r["start"]:r["start"] + r["tokens"]], None) for r in source["reports"]]
            counts = np.asarray([r["tokens"] - 1 for r in source["reports"]])
        measures = {}
        with torch.inference_mode(), mixed_precision(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for context in WIDTHS:
                total = np.zeros(len(counts))
                observed = np.zeros(len(counts), dtype=np.int64)
                for i, (data, documents) in enumerate(sources):
                    sections = []
                    for left, start, stop in target_windows(len(data), context, stride):
                        assert left <= start - 1 and stop - left - 1 <= context
                        trace = model.model(input_ids=data[left:stop - 1][None], use_cache=False).last_hidden_state
                        reduction = "none" if documents is not None else "sum"
                        query = trace[0, -(stop - start):].split(256)
                        labels = data[start:stop].split(256)
                        losses = [F.cross_entropy(model.lm_head(h).float(), y, reduction=reduction)
                                  for h, y in zip(query, labels, strict=True)]
                        if documents is None:
                            observed[i] += stop - start
                            sections.append(torch.stack(losses).double().sum())
                        else:
                            group = documents[start:stop]
                            total += np.bincount(group, weights=torch.cat(losses).tolist(), minlength=len(counts))
                            observed += np.bincount(group, minlength=len(counts))
                    if documents is None:
                        total[i] = float(torch.stack(sections).sum())
                assert np.array_equal(counts, observed) and np.isfinite(total).all()
                measures[str(context)] = {"source_nll": total.tolist(), "targets": observed.tolist()}
                print(seed, corpus, context, round(exp(total.sum() / observed.sum()), 5), flush=True)
        write_json(work / f"linear-full-{corpus}-{seed}.json", {"protocol": PROTOCOL,
                   "manifest_sha256": digest(file), "checkpoint_sha256": digest(weights),
                   "seed": seed, "results": measures, "gpu": DEVICE})
    stack.close()


def summary(work, mixer, original, output, corpus):
    mark = work / "linear-full-corpora-manifest.json"
    lock = read(mark)
    assert lock["protocol"] == PROTOCOL and lock["source_sha256"] == digest(Path(__file__))
    parent = mixer / "local-mixer-transfer-manifest.json"
    assert digest(parent) == lock["transfer_manifest_sha256"]
    raw = {mark.stem: digest(mark), parent.stem: digest(parent)}
    rows = {}
    for seed, arm in product(SEEDS, ("kam", "dot", "mlp", "linear")):
        if arm in ("dot", "kam"):
            p = corpus_baseline(original, corpus, seed, arm)
            assert digest(p) == lock["corpora"][corpus]["baseline"][p.stem]
        elif arm == "mlp":
            p = mixer / f"mixer-{corpus}-{seed}-mlp.json"
            r = read(p)
            assert r["manifest_sha256"] == digest(parent)
            assert r["checkpoint_sha256"] == read(parent)["fit"][f"{seed}-mlp"]["checkpoint_sha256"]
        else:
            p = work / f"linear-full-{corpus}-{seed}.json"
            r = read(p)
            assert r["manifest_sha256"] == digest(mark) and r["checkpoint_sha256"] == lock["weights"][str(seed)]["adapter"]
        raw[p.stem] = digest(p)
        rows[seed, arm] = read(p)["results"]
    fields = {"linear": "source_nll", "mlp": "nll_by_group", "dot": "article_nll_sums" if corpus == "wiki" else "nll_by_report"}
    fields["kam"] = fields["dot"]
    result = {}
    for w in map(str, WIDTHS):
        target = np.asarray(rows[SEEDS[0], "linear"][w]["targets"])
        draws = np.random.default_rng(579499).integers(len(target), size=(10000, len(target)))
        val = {arm: np.asarray([rows[s, arm][w][field] for s in SEEDS]) for arm, field in fields.items()}
        table = {}
        for a, v in val.items():
            assert v.shape == (len(SEEDS), len(target)) and np.isfinite(v).all()
            comp = {}
            for other in ("dot", "mlp"):
                diff = (v - val[other]).mean(axis=0)
                dist = np.expm1(diff[draws].sum(axis=-1) / target[draws].sum(axis=-1))
                comp[other] = {"mean": float(np.expm1(diff.sum() / target.sum())),
                               "paired95": np.quantile(dist, (.025, .975)).tolist()}
            table[a] = {"ppl": float(np.exp(v.mean(axis=0).sum() / target.sum())), "relative": comp}
        result[w] = {"targets": int(target.sum()), "groups": len(target), "arms": table}
    d = result["8192"]["arms"]["linear"]["relative"]["dot"]
    write_json(output, {"protocol": PROTOCOL, "corpus": corpus, "raw_sha256": raw, "results": result,
                        "primary_gate": d["mean"] <= -MIN_GAIN and d["paired95"][1] < 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "summary"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--owner", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--mixer", type=Path)
    parser.add_argument("--wiki", type=Path)
    parser.add_argument("--govreport", type=Path)
    parser.add_argument("--corpus", choices=CORPORA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    a = parser.parse_args()
    if a.phase == "freeze":
        freeze(a.work, a.owner, a.mixer, (a.wiki, a.govreport))
    elif a.phase == "run":
        run(a.work, a.owner, a.model, (a.wiki, a.govreport), a.seed)
    else:
        summary(a.work, a.mixer, a.wiki if a.corpus == "wiki" else a.govreport, a.output, a.corpus)
