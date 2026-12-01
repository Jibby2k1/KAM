#!/usr/bin/env python3
"""Score the matched local adapters with the registered full language-model graders."""

import argparse
from itertools import product
from math import exp
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_kam_llama_local_mixers import ARMS, ResearchStack
from audit_kam_natural_data import digest
from eval_kam_wikitext_full import DEVICE, target_windows
from kam_adapter_preservation import LLAMA_ID, LLAMA_REVISION, LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld13-local-mixer-standard-transfer-v1"
WIDTHS = (4096, 8192)
STRIDES = {"wiki": 1024, "govreport": 2048}
TASKS = {"humaneval": 164, "mbpp": 500, "gpqa": 198, "mmlu": 14042, "gsm8k": 1319}
CODE = ("humaneval", "mbpp")
SCORES = ("wiki", "govreport", "classic")
REFERENCE = ("kam", "dot")


class CacheIndependentMLP(ResearchStack):
    def context(self, mask, use_cache):
        # The adapter operates on each current token. The backbone cache is unchanged.
        super().context(mask, False)


def classic_file(folder, task, seed, arm):
    label = key(seed, LOW_RATE_KL_RECIPE, arm) if seed else key(0, "untouched", "pretrained")
    suffix = "-graded" if task in CODE else ""
    return folder / f"{task}-{label}{suffix}.json"


def corpus_files(root, corpus):
    if corpus == "wiki":
        return root / "wikitext-manifest.json", root / "wikitext-tokens.json"
    return root / "govreport-ppl-manifest.json", root / "govreport-tokens.u32"


def corpus_baseline(root, corpus, seed, arm):
    return root / (f"wikitext-ppl-{seed}-{arm}.json" if corpus == "wiki" else f"govreport-ppl-{seed}-{arm}.json")


def read_local(owner, seed, arm):
    path = owner / f"llama-local-mixer-{seed}-{arm}.json"
    r = read(path)
    folder = owner / f"{seed}-{arm}"
    checkpoint = folder / f"adapter-{key(seed, LOW_RATE_KL_RECIPE, arm)}.pt"
    assert r["fit"]["adapter_sha256"] == digest(checkpoint)
    return path, r, checkpoint


def freeze(work, owner, root, wiki, govreport):
    manifest = owner / "llama-local-mixer-manifest.json"
    lock = read(manifest)
    choices = {}
    for seed, arm in product(SEEDS, ARMS):
        path, r, checkpoint = read_local(owner, seed, arm)
        assert r["manifest_sha256"] == digest(manifest)
        assert all(r["fit"][k] == v for k, v in lock["baseline"][str(seed)]["fit_identity"].items())
        choices[f"{seed}-{arm}"] = {"receipt_sha256": digest(path), "checkpoint_sha256": digest(checkpoint)}
    detailed = {}
    for corpus, parent in (("wiki", wiki), ("govreport", govreport)):
        mark, tokens = corpus_files(parent, corpus)
        s = read(mark)
        assert list(s["contexts"]) == list(WIDTHS) and s["stride"] == STRIDES[corpus]
        assert s["model"] == [LLAMA_ID, LLAMA_REVISION]
        field = "input_sha256" if corpus == "wiki" else "inputs_sha256"
        assert s[field] == digest(tokens)
        pinned = {}
        for seed, arm in product(SEEDS, REFERENCE):
            f = corpus_baseline(parent, corpus, seed, arm)
            r = read(f)
            assert (r["seed"], r["arm"]) == (seed, arm)
            assert r.get("manifest_sha256", r.get("identity", {}).get("manifest_sha256")) == digest(mark)
            pinned[f.stem] = digest(f)
        detailed[corpus] = {"manifest_sha256": digest(mark), "inputs_sha256": digest(tokens), "baseline": pinned}

    from eval_kam_pretrained import load_cases

    standard = {}
    image = digest(root / "python.sif")
    for task in TASKS:
        data, cases = load_cases(root / "data", task)
        assert len(cases) == TASKS[task]
        data_pin = digest(data)
        metadata = {}
        for s, a in ((0, "pretrained"), *product(SEEDS, REFERENCE)):
            f = classic_file(root, task, s, a)
            old = read(f)["metadata"]
            assert old["source_sha256"] == data_pin and old["model"] == LLAMA_ID
            if task in CODE:
                assert old["sandbox_sha256"] == image
            metadata[f.stem] = digest(f)
        standard[task] = {"inputs_sha256": data_pin, "baselines": metadata}
    write_json(work / "local-mixer-transfer-manifest.json", {
        "protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "training_manifest_sha256": digest(manifest),
        "fit": choices, "corpora": detailed, "classic": standard, "sandbox_image_sha256": image,
        "contexts": WIDTHS, "min_relative_ppl_improvement": .005, "classic_noninferiority": -.02,
    })


def read_lock(work):
    manifest = work / "local-mixer-transfer-manifest.json"
    s = read(manifest)
    assert s["protocol"] == PROTOCOL and s["source_sha256"] == digest(Path(__file__))
    return manifest, s


def fitted_model(work, owner, root, seed, arm, cache=False):
    from kam_adapter_preservation import layers_for, load_registered_model, model_identity

    f, lock = read_lock(work)
    assert digest(owner / "llama-local-mixer-manifest.json") == lock["training_manifest_sha256"]
    assert list(model_identity(root)[:2]) == [LLAMA_ID, LLAMA_REVISION]
    assert torch.cuda.get_device_name() == DEVICE
    receipt, identity, artifact = read_local(owner, seed, arm)
    assert {"receipt_sha256": digest(receipt), "checkpoint_sha256": digest(artifact)} == lock["fit"][f"{seed}-{arm}"]
    assert identity["manifest_sha256"] == lock["training_manifest_sha256"]
    p = torch.load(artifact, map_location="cpu", weights_only=True)
    assert (p["identity"]["seed"], p["identity"]["arm"]) == (seed, arm)
    model, tokenizer = load_registered_model(root)
    cls = CacheIndependentMLP if cache else ResearchStack
    stack = cls(model, arm, seed=seed, layers=layers_for(model))
    stack.modules.load_state_dict(p["adapter"])
    stack.modules.eval()
    return model, tokenizer, stack, p["identity"], digest(artifact), digest(f)


def corpus_score(work, owner, root, dataset, corpus, seed, arm):
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from kam_pretrained_adapters import mixed_precision

    _, lock = read_lock(work)
    a, b = corpus_files(dataset, corpus)
    p = lock["corpora"][corpus]
    assert digest(a) == p["manifest_sha256"] and digest(b) == p["inputs_sha256"]
    spec = read(a)
    stride = STRIDES[corpus]
    assert spec["stride"] == stride
    assert digest(root / "model" / "tokenizer.json") == spec["tokenizer_sha256"]
    model, _, stack, _, checkpoint, manifest = fitted_model(work, owner, root, seed, arm)
    stack.reset()
    if corpus == "wiki":
        raw = read(b)
        seq = torch.tensor(raw["tokens"], dtype=torch.int64, device="cuda")
        group = np.asarray(raw["articles"])
        marks = np.asarray(spec["article_score_counts"])
        docs = ((seq, group),)
    else:
        start = np.fromfile(b, dtype="<u4").astype(np.int64)
        block = torch.from_numpy(start).cuda()
        docs = [(block[d["start"]:d["start"] + d["tokens"]], None) for d in spec["reports"]]
        marks = np.asarray([d["tokens"] - 1 for d in spec["reports"]])

    def token_loss(ids, begin, end, limit):
        tokens = ids[begin:end]
        hidden = model.model(input_ids=ids[limit:end - 1][None], use_cache=False).last_hidden_state[0, -len(tokens):]
        scores = [F.cross_entropy(model.lm_head(h).float(), y, reduction="none" if corpus == "wiki" else "sum")
                  for h, y in zip(hidden.split(256), tokens.split(256), strict=True)]
        return torch.cat(scores) if corpus == "wiki" else torch.stack(scores).double().sum()

    reports = {}
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION), mixed_precision():
        for width in WIDTHS:
            allocation, clocks = [], []
            by_source = np.zeros(len(marks))
            observed = np.zeros(len(marks), dtype=np.int64)
            if corpus == "wiki":
                # Use the same first-window warmup as the parent scoring job.
                token_loss(seq, 1, min(1 + stride, len(seq)), 0)
            for i, (ids, groups) in enumerate(docs):
                doc_loss = []
                torch.cuda.synchronize()
                elapsed_start = perf_counter()
                for left, begin, end in target_windows(len(ids), width, stride):
                    assert left <= begin - 1 and end - 1 - left <= width
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    wall = perf_counter()
                    loss = token_loss(ids, begin, end, left)
                    if corpus == "wiki":
                        target = groups[begin:end]
                        by_source += np.bincount(target, weights=loss.tolist(), minlength=len(marks))
                        observed += np.bincount(target, minlength=len(marks))
                        clocks.append(perf_counter() - wall)
                    else:
                        doc_loss.append(loss)
                        observed[i] += end - begin
                    allocation.append(torch.cuda.max_memory_allocated() - base)
                if corpus == "govreport":
                    by_source[i] = float(torch.stack(doc_loss).sum())
                    clocks.append(perf_counter() - elapsed_start)
            assert np.array_equal(marks, observed) and np.isfinite(by_source).all()
            reports[str(width)] = {"nll_by_group": by_source.tolist(), "targets_by_group": observed.tolist(),
                                   "clock_seconds": clocks, "peak_additional_bytes": max(allocation)}
            print(corpus, seed, arm, width, int(observed.sum()), exp(by_source.sum() / observed.sum()), flush=True)
    stack.close()
    write_json(work / f"mixer-{corpus}-{seed}-{arm}.json", {
        "protocol": PROTOCOL, "manifest_sha256": manifest, "seed": seed, "arm": arm, "device": DEVICE,
        "torch": str(torch.__version__), "checkpoint_sha256": checkpoint, "results": reports})


def classic_run(work, owner, root, seed):
    from eval_kam_pretrained import load_cases, score_task

    folder, lock = read_lock(work)
    model, tokenizer, stack, identity, artifact, manifest = fitted_model(work, owner, root, seed, "mlp", cache=True)
    assert manifest == digest(folder)
    for task, size in TASKS.items():
        p, cases = load_cases(root / "data", task)
        assert len(cases) == size and digest(p) == lock["classic"][task]["inputs_sha256"]
        target = work / f"{task}-{key(seed, LOW_RATE_KL_RECIPE, 'mlp')}.json"
        if target.exists():
            current = read(target)
            assert current["metadata"]["manifest_sha256"] == manifest
            continue
        score_task(root / "data", target, task, 64, model, tokenizer, stack, {
            "task": task, "protocol": PROTOCOL, "manifest_sha256": manifest,
            "model": LLAMA_ID, "revision": LLAMA_REVISION, "training": identity, "seed": seed,
            "arm": "mlp", "recipe": LOW_RATE_KL_RECIPE, "adapter_sha256": artifact,
            "model_fingerprints": identity["model_fingerprints"],
            "new_trainable_parameters": sum(p.numel() for p in stack.modules.parameters()),
        })
    stack.close()


def classic_summary(work, reference, output):
    from summarize_kam_adapter_preservation import difference

    manifest, lock = read_lock(work)
    raw = {manifest.stem: digest(manifest)}
    findings = {}
    for task, count in TASKS.items():
        choices = {}
        lengths = None
        for arm in ("pretrained", "kam", "dot", "mlp"):
            flags = []
            for seed in ((0,) if arm == "pretrained" else SEEDS):
                f = classic_file(work if arm == "mlp" else reference, task, seed, arm)
                record = read(f)
                meta, rows = record["metadata"], record["records"]
                if arm == "mlp":
                    assert meta["manifest_sha256"] == digest(manifest)
                    assert meta["adapter_sha256"] == lock["fit"][f"{seed}-mlp"]["checkpoint_sha256"]
                else:
                    assert lock["classic"][task]["baselines"][f.stem] == digest(f)
                assert meta["source_sha256"] == lock["classic"][task]["inputs_sha256"] and meta["gpu"] == DEVICE
                if task in CODE:
                    assert meta["sandbox_sha256"] == lock["sandbox_image_sha256"]
                assert [r["index"] for r in rows] == list(range(count))
                new_lengths = [r["prompt_tokens"] for r in rows]
                if lengths is None:
                    lengths = new_lengths
                assert new_lengths == lengths
                flags.append([bool(r["correct"]) for r in rows])
                raw[f.stem] = digest(f)
            choices[arm] = np.asarray(flags)
        findings[task] = {"n": count, "arms": {a: {"score": float(x.mean()), "correct_by_seed": x.sum(axis=1).tolist()}
                                               for a, x in choices.items()},
                          "mlp_minus_dot": difference(choices["mlp"], choices["dot"]),
                          "mlp_minus_kam": difference(choices["mlp"], choices["kam"])}
    passed = all(s["mlp_minus_dot"]["paired_item_bootstrap95_given_seeds"][0] >= lock["classic_noninferiority"]
                 for s in findings.values())
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": raw, "matched_noninferiority_gate": passed, "tasks": findings})


def corpus_summary(work, reference, output, corpus):
    f, lock = read_lock(work)
    p = lock["corpora"][corpus]
    pins = {f.stem: digest(f)}
    files = {}
    for seed, arm in product(SEEDS, (*REFERENCE, *ARMS)):
        q = corpus_baseline(reference, corpus, seed, arm) if arm in REFERENCE else work / f"mixer-{corpus}-{seed}-{arm}.json"
        r = read(q)
        if arm in REFERENCE:
            assert digest(q) == p["baseline"][q.stem]
        else:
            assert r["manifest_sha256"] == digest(f)
            assert r["checkpoint_sha256"] == lock["fit"][f"{seed}-{arm}"]["checkpoint_sha256"]
        assert (r["seed"], r["arm"]) == (seed, arm)
        files[seed, arm] = r["results"]
        pins[q.stem] = digest(q)
    report = {}
    for width in map(str, WIDTHS):
        source = files[SEEDS[0], "mlp"][width]
        sizes = np.asarray(source["targets_by_group"], dtype=np.float64)
        n = len(sizes)
        pick = np.random.default_rng(576707).integers(n, size=(10000, n))
        denominators = sizes[pick].sum(axis=1)
        readouts = {}
        for arm in (*REFERENCE, *ARMS):
            series = []
            for s in SEEDS:
                r = files[s, arm][width]
                if arm in REFERENCE:
                    loss = r["article_nll_sums"] if corpus == "wiki" else r["nll_by_report"]
                else:
                    loss = r["nll_by_group"]
                    assert r["targets_by_group"] == sizes.tolist()
                series.append(loss)
            series = np.asarray(series)
            assert series.shape == (len(SEEDS), n)
            readouts[arm] = series
        output_by_arm = {}
        for arm, series in readouts.items():
            output_by_arm[arm] = {"ppl": exp(float(series.mean(axis=0).sum() / sizes.sum())),
                                  "seed_ppl": np.exp(series.sum(axis=1) / sizes.sum()).tolist()}
            for baseline in REFERENCE:
                differences = series - readouts[baseline]
                total = np.expm1(differences.mean(axis=0).sum() / sizes.sum())
                ci = np.expm1(differences.mean(axis=0)[pick].sum(axis=1) / denominators)
                output_by_arm[arm][f"relative_to_{baseline}"] = {
                    "mean": float(total), "paired95": np.quantile(ci, (.025, .975)).tolist(),
                    "seed": np.expm1(differences.sum(axis=1) / sizes.sum()).tolist()}
        report[width] = {"targets": int(sizes.sum()), "groups": n, "arms": output_by_arm}
    passes = {}
    for arm in ARMS:
        measured = report["8192"]["arms"][arm]["relative_to_dot"]
        passes[arm] = measured["mean"] <= -lock["min_relative_ppl_improvement"] and measured["paired95"][1] < 0
    write_json(output, {"protocol": PROTOCOL, "corpus": corpus, "raw_sha256": pins,
                        "primary_natural_perplexity_gates": passes, "results": report})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "classic", "corpus", "classic-summary", "corpus-summary"))
    p.add_argument("work", type=Path)
    p.add_argument("--original", type=Path)
    p.add_argument("--mixer", type=Path)
    p.add_argument("--wiki", type=Path)
    p.add_argument("--govreport", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--corpus", choices=SCORES[:2])
    a = p.parse_args()
    if a.phase == "freeze":
        freeze(a.work, a.mixer, a.original, a.wiki, a.govreport)
    elif a.phase == "classic":
        classic_run(a.work, a.mixer, a.original, a.seed)
    elif a.phase == "corpus":
        corpus_score(a.work, a.mixer, a.original, a.reference, a.corpus, a.seed, a.arm)
    elif a.phase == "classic-summary":
        classic_summary(a.work, a.reference, a.output)
    else:
        corpus_summary(a.work, a.reference, a.output, a.corpus)
