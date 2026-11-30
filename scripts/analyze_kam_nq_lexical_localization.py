#!/usr/bin/env python3
"""Audit inference-visible lexical witness localization before reader evaluation."""

from argparse import ArgumentParser
from collections import Counter
from math import fsum, log1p
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from analyze_kam_nq_lexical_control import STOP, windows
from audit_kam_natural_data import digest, stable, words
from audit_kam_qasper_open_answer import normalize, span_in
from eval_kam_squad_answerability_transfer import LABELS, article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_natural_router import title_key
from prepare_kam_qasper_sufficiency import keyed, read


PROTOCOL = "kam-nq-lexical-localization-development-v1"
WIDTHS = (128, 256, 512)
METRICS = ("accepted_alias", "complete_witness", "half_witness")


def read_articles(paths, expected, source_hashes):
    import pyarrow.parquet as pq

    rows = {}
    columns = ["id", "document.title", "document.tokens.token", "document.tokens.is_html", "question.text"]
    for path in paths:
        assert digest(path) == source_hashes[path.name]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=columns):
            for row in batch.to_pylist():
                key = row["id"]
                if key in expected:
                    title = stable(title_key(row["document"]["title"]))
                    query = stable(normalize(row["question"]["text"]))
                    assert key not in rows and (title, query) == tuple(expected[key][i] for i in (
                        "title_sha256", "question_sha256"))
                    rows[key] = row
    assert rows.keys() == expected.keys()
    return rows


def fit_idf(rows):
    total, frequency = 0, Counter()
    for row in rows:
        raw = row["document"]["tokens"]
        body = " ".join(t for t, html in zip(raw["token"], raw["is_html"], strict=True) if not html)
        blocks = windows(body)
        total += len(blocks)
        for block in blocks:
            frequency.update(block.keys())
    return total, frequency


def locate(tokenizer, tokens, body, question, total, frequency, width):
    left, right = body
    end = right - width
    assert left <= end
    stride = width // 2
    starts = sorted(set(range(left, end + 1, stride)) | {end})
    ranges = [(i, i + width) for i in starts]
    strings = tokenizer.batch_decode([tokens[i:j] for i, j in ranges], clean_up_tokenization_spaces=False)
    query = sorted(set(words(question)) - STOP)
    weights = {t: log1p((total - frequency[t] + .5) / (frequency[t] + .5)) for t in query}
    counts = (Counter(words(s)) for s in strings)
    scores = [fsum(weights[t] * c[t] * 2.2 / (c[t] + 1.2) for t in query) for c in counts]
    selected = max(range(len(scores)), key=scores.__getitem__)
    return ranges, strings, selected, scores[selected]


def audit(path, calibration, relocation, fixture, model, output, additional):
    cal, panel, material = map(read, (calibration, relocation, fixture))
    assert panel["file_sha256"] == digest(fixture)
    assert panel["reserved_sha256"]["calibration"] == digest(calibration)
    tokenizer, token_path = load_locked_tokenizer(model)
    assert digest(token_path) == panel["tokenizer_sha256"]
    development = {case["id"]: case for case in panel["cases"]}
    train = {pair[view]["id"]: pair[view] for pair in cal["pairs"] for view in LABELS}
    assert train.keys().isdisjoint(development)
    assert {r["title_sha256"] for r in train.values()}.isdisjoint(r["title_sha256"] for r in development.values())
    raw = read_articles((path, *additional), train | development, panel["sources"])
    total, frequency = fit_idf(raw[k] for k in train)
    output_rows = {str(width): [] for width in WIDTHS}
    for case in material:
        early = case["views"]["first"]
        left, right = case["body_range"]
        a, b = case["witness_original"]
        block, remainder = early[left:left + b - a], early[left + b - a:right]
        original = early[:left] + remainder[:a - left] + block + remainder[a - left:] + early[right:]
        assert keyed(original) == case["original_sha256"] and case["id"] in development
        question = raw[case["id"]]["question"]["text"]
        for width in WIDTHS:
            before = perf_counter()
            locations, text, selected, score = locate(tokenizer, original, (left, right), question, total, frequency, width)
            elapsed_ms = 1000 * (perf_counter() - before)
            tests = [[], [], []]
            for (i, j), content in zip(locations, text, strict=True):
                content = normalize(content)
                tests[0].append(any(span_in(alias, content) for alias in case["answers"]))
                tests[1].append(i <= a and b <= j)
                tests[2].append(2 * max(0, min(j, b) - max(i, a)) >= b - a)
            output_rows[str(width)].append({"id": case["id"], "elapsed_ms": elapsed_ms, "window_count": len(locations),
                "selected": locations[selected], "score": score, "audit": {
                    metric: {"selected": values[selected], "uniform": sum(values) / len(values), "oracle": any(values)}
                    for metric, values in zip(METRICS, tests, strict=True)}})
    summaries, chosen = {}, None
    for width, rows in output_rows.items():
        papers = np.array([development[r["id"]]["title_sha256"] for r in rows])
        assert len(papers) == len(development) == len(set(papers))
        telemetry = [r["elapsed_ms"] for r in rows]
        report = {"median_ms": median(telemetry), "p95_ms": float(np.quantile(telemetry, .95)), "measures": {}}
        for metric in METRICS:
            measured = {key: np.array([[r["audit"][metric][key] for r in rows]], dtype=float)
                        for key in ("selected", "uniform", "oracle")}
            measured["gain_over_uniform"] = measured["selected"] - measured["uniform"]
            report["measures"][metric] = {key: article_ci(value, papers) for key, value in measured.items()}
        alias = report["measures"]["accepted_alias"]
        gain = alias["gain_over_uniform"]
        report["passes_development"] = (alias["selected"]["article_mean"] >= .6 and gain["article_mean"] >= .2
            and gain["article_bootstrap95_given_seeds"][0] > 0 and report["median_ms"] < 50)
        if chosen is None and report["passes_development"]:
            chosen = int(width)
        summaries[width] = report
    write_json(output, {"protocol": PROTOCOL, "articles": len(development), "idf_windows": total,
        "provisional_width": chosen, "calibration_sha256": digest(calibration), "relocation_sha256": digest(relocation),
        "measurements": summaries, "cases": output_rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("path", "calibration", "relocation", "fixture", "model", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--additional", type=Path, action="append", default=[])
    args = cli.parse_args()
    audit(args.path, args.calibration, args.relocation, args.fixture, args.model, args.output, args.additional)
