#!/usr/bin/env python3
"""Fit frozen low-cost endpoint controls with and without early evidence."""
import argparse
import math
from pathlib import Path

import numpy as np

from audit_kam_natural_data import words
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer

PROTOCOL = "kam-endpoint-lexical-v1"
L2 = .1
MODES = {"shape": 4, "question": 9, "earlier": 14}


def sections(prompt):
    text = prompt.split("\n\nQuestion: ", 1)[1]
    question, text = text.split("\n\nEarlier passage:\n", 1)
    earlier, text = text.split("\n\nOther passages:\n", 1)
    text = text.rsplit("\n\nPassage A:\n", 1)[1]
    left, text = text.split("\n\nPassage B:\n", 1)
    right, _ = text.rsplit("\n\nChoice:", 1)
    assert min(map(len, (question, earlier, left, right))) > 0
    return question, earlier, left, right


def overlaps(reference, tokens, title):
    a, b = set(reference), set(tokens)
    shared = a & b
    pairs, refs = set(zip(tokens, tokens[1:])), set(zip(reference, reference[1:]))
    title_set = set(title)
    title_width = len(title)
    return (len(shared) / max(1, len(a)), len(shared) / len(a | b), len(pairs & refs) / max(1, len(refs)),
            len(title_set & a) / max(1, len(title_set)),
            float(title_width > 0 and any(reference[i:i+title_width] == title
                                          for i in range(len(reference)-title_width+1))))


def features(question, earlier, passage):
    name = passage.split(". ", 1)[0]
    title, tokens = words(name), words(passage)
    assert tokens
    return np.asarray((math.log1p(len(tokens)), len(set(tokens)) / len(tokens),
                       sum(c.isdigit() for c in passage) / len(passage),
                       sum(c.isupper() for c in passage) / len(passage))
                      + overlaps(question, tokens, title) + overlaps(earlier, tokens, title))


def panel(tokenizer, records, cases):
    assert len(records) == 2 * len(cases)
    values, raw = [], []
    for i, case in enumerate(cases):
        a, b = records[2*i:2*i+2]
        assert a["id"] == b["id"] == case["id"] and (a["expected"], b["expected"]) == (0, 1)
        q, early, left, right = sections(tokenizer.decode(a["ids"]))
        qb, eb, lb, rb = sections(tokenizer.decode(b["ids"]))
        assert (qb, eb, lb, rb) == (q, early, right, left)
        raw.append((q, early, left, right))
        values.append(features(words(q), words(early), left) - features(words(q), words(early), right))
    return np.stack(values), raw


def fit(data):
    scale = np.maximum(1e-10, np.sqrt((data ** 2).mean(axis=0)))
    x = data / scale
    beta = np.zeros(x.shape[-1])
    identity = np.eye(len(beta))
    for _ in range(24):
        margin = x @ beta
        p = np.exp(-np.logaddexp(0., margin))
        grad = L2 * beta - (p @ x) / len(x)
        cov = (x.T * (p * (1-p))) @ x / len(x) + L2 * identity
        beta -= np.linalg.solve(cov, grad)
    assert np.isfinite(beta).all() and np.max(np.abs(grad)) < 1e-8
    return beta / scale


def load_inputs(path, sha, data_key=None):
    assert digest(path) == sha
    data = read(path)
    return data[data_key] if data_key else data


def fitted(root, work):
    tokenizer, tokenizer_path = load_locked_tokenizer(root)
    train_path = work / "evidence-manifest.json"
    train = read(train_path)
    assert train["tokenizer_sha256"] == digest(tokenizer_path)
    x, _ = panel(tokenizer, load_inputs(work / "evidence-inputs.json", train["input_sha256"]), train["questions"])
    assert x.shape == (128, MODES["earlier"])
    weights = {name: fit(x[:, :columns]) for name, columns in MODES.items()}
    return tokenizer, tokenizer_path, train_path, train, weights


def run(root, work):
    tokenizer, tokenizer_path, train_path, train, weights = fitted(root, work)
    results, hashes = {}, {}
    training = {r["id"] for r in train["questions"]}
    for corpus, prefix in (("musique", "transfer"), ("hotpot", "hotpot"), ("fresh_hotpot", "replication")):
        manifest_path = work / f"{prefix}-manifest.json"
        hashes[corpus] = digest(manifest_path)
        manifest = read(manifest_path)
        assert manifest["tokenizer_sha256"] == digest(tokenizer_path)
        widths = {}
        for width in ((8192,) if corpus == "fresh_hotpot" else (4096, 8192)):
            if corpus == "fresh_hotpot":
                inputs = load_inputs(work / "replication-inputs.json", manifest["input_sha256"])
                cases = manifest["questions"]
            else:
                fixture = manifest["fixture"][str(width)]
                inputs = load_inputs(work / f"{prefix}-{width}.json", fixture["sha256"],
                                     "retrieval" if corpus == "musique" else None)
                cases = fixture["questions"]
            ids = [r["id"] for r in cases]
            assert len(ids) == len(set(ids)) and training.isdisjoint(ids)
            values, text = panel(tokenizer, inputs, cases)
            if width == 4096:
                short = list(zip(ids, text, strict=True))
            elif corpus != "fresh_hotpot":
                assert list(zip(ids, text, strict=True)) == short
            numbers = {name: values[:, :MODES[name]] @ coef for name, coef in weights.items()}
            widths[str(width)] = [{"id": ident, "family": case["family"], "linked": case["anchored_foil"],
                "margins": {name: float(s[i]) for name, s in numbers.items()}}
                for i, (ident, case) in enumerate(zip(ids, cases, strict=True))]
        results[corpus] = widths
    assert list(hashes.values()) == train["eval_manifest_sha256"]
    write_json(work / "endpoint-lexical.json", {"protocol": PROTOCOL, "fit_sha256": digest(train_path),
        "fixtures": hashes, "l2": L2, "weights": {k: v.tolist() for k,v in weights.items()}, "outcomes": results})


def run_twowiki(root, work):
    tokenizer, tokenizer_path, train_path, train, weights = fitted(root, work)
    hashes, outcomes = {}, {}
    for name, folder in (("transfer", work), ("direct-route", work / "direct-route-holdout")):
        manifest_path = folder / "twowiki-manifest.json"
        manifest = read(manifest_path)
        hashes[name] = digest(manifest_path)
        assert manifest["training_manifest_sha256"] == digest(train_path)
        assert manifest["tokenizer_sha256"] == digest(tokenizer_path)
        if name == "direct-route":
            assert manifest["previous_fixture_sha256"] == hashes["transfer"]
        by_width = {}
        for width in (4096, 8192):
            fixture = manifest["fixture"][str(width)]
            records = load_inputs(folder / f"twowiki-{width}.json", fixture["sha256"])
            cases = fixture["questions"]
            ids = [r["id"] for r in cases]
            assert len(ids) == len(set(ids)) == 128
            assert sum(r["anchored_foil"] for r in cases) == 64
            assert {r["id"] for r in train["questions"]}.isdisjoint(ids)
            values, text = panel(tokenizer, records, cases)
            if width == 4096:
                short = list(zip(ids, text, strict=True))
            else:
                assert list(zip(ids, text, strict=True)) == short
            numbers = {key: values[:, :MODES[key]] @ coef for key, coef in weights.items()}
            by_width[str(width)] = [{"id": ident, "family": case["family"], "linked": case["anchored_foil"],
                "margins": {key: float(values[i]) for key, values in numbers.items()}}
                for i, (ident, case) in enumerate(zip(ids, cases, strict=True))]
        outcomes[name] = by_width
    write_json(work / "endpoint-lexical-twowiki.json", {"protocol": PROTOCOL, "fit_sha256": digest(train_path),
        "fixtures": hashes, "l2": L2, "weights": {k: v.tolist() for k,v in weights.items()}, "outcomes": outcomes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--twowiki", action="store_true")
    a = parser.parse_args()
    target = run_twowiki if a.twowiki else run
    target(a.root, a.work)
