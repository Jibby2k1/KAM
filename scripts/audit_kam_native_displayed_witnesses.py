#!/usr/bin/env python3
"""Audit literal evidence in the candidate tokens used by frozen native readers."""
import argparse
from hashlib import sha256
from pathlib import Path

from benchmark_kam_conditioned_native_retrieval import context, select as conditioned_selection
from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_compact_retrieve_read import MODES, select as compact_selection, weights
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import display, literal, load_locked_tokenizer
from prepare_kam_musique_answerability import CLASSES

PROTOCOL = "kam-native-visible-witness-audit-v1"
TRACE_PROTOCOL = "kam-compact-prefix-attention-targets-v1"
METHODS = (*MODES, "conditioned", "full")


def contains_literal(text, terms):
    return any(literal(term, text) for term in terms)


def source_token_spans(tokenizer, displayed, docs, selected, support, body, start):
    """Locate source passages in the exact BPE body without counting their delimiters."""
    header = "Candidate passages:\n\n"
    text = header + "\n\n".join(displayed[i] for i in selected)
    tokenized = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    assert tokenized["input_ids"] == body
    offsets = tokenized["offset_mapping"]
    spans = []
    position = len(header)
    for index in selected:
        stop = position + len(displayed[index])
        identity = docs[index]["id"]
        if identity in support:
            span = [i for i, (a, b) in enumerate(offsets) if a < stop and position < b]
            assert span
            spans.append({"start": start + span[0], "stop": start + span[-1] + 1,
                          "role": support.index(identity)})
        position = stop + 2
    assert {span["role"] for span in spans} == set(range(len(support)))
    return spans


def audit(root, work, trace_output=None):
    native = work / "native-sufficiency-broad"
    fit = native / "fit" / "native-pairs.json"
    source = native / "test" / "native-pairs.json"
    heldout = native / "test" / "manifest.json"
    spec = read(heldout)
    assert digest(source) == spec["raw_cases_sha256"]
    assert digest(fit) == read(native / "fit" / "manifest.json")["raw_cases_sha256"]
    tokenizer, lock = load_locked_tokenizer(root)
    assert digest(lock) == spec["tokenizer_sha256"]
    cap = spec["token_cap_per_native_passage"]

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def shown(doc):
        return tokenizer.decode(encode(display(doc))[:cap])

    fit_pool = {doc["id"]: doc for row in read(fit)["cases"] for status in CLASSES for doc in row[status]}
    fit_weights = weights([shown(doc) for doc in fit_pool.values()])
    source_rows = {row["id"]: row for row in read(source)["cases"]}
    cases = [case["id"] for case in spec["cases"]]
    assert set(cases) <= source_rows.keys() and len(set(cases)) == len(cases) == 116
    methods = {name: ("compact-retrieve-read", name) for name in MODES}
    methods |= {"conditioned": ("conditioned-compact-read", "conditioned"), "full": ("native-generation", "8192")}
    inputs, manifest_hashes, input_hashes = {}, {}, {}
    for method, (dirname, variant) in methods.items():
        directory = work / dirname
        manifest = directory / "manifest.json"
        path = directory / f"tokens-{variant}.json"
        info = read(manifest)
        assert [case["id"] for case in info["cases"]] == cases
        pin = info["input_sha256"]
        assert digest(path) == (pin if isinstance(pin, str) else pin[variant])
        records = read(path)
        assert [(r["id"], r["status"]) for r in records] == [(i, s) for i in cases for s in CLASSES]
        inputs[method] = records
        manifest_hashes[method], input_hashes[method] = digest(manifest), digest(path)
    conditioned = read(work / methods["conditioned"][0] / "manifest.json")["conditioned_selector"]
    alpha, beta = conditioned["alpha"], conditioned["beta"]
    rows, trace_cases = [], []
    for index, identity in enumerate(cases):
        row = source_rows[identity]
        terminal = row["support_ids"][-1]
        assert terminal == row["support_checks"][-1]["doc"]
        statuses = {}
        for offset, status in enumerate(CLASSES):
            docs = row[status]
            displayed = [shown(doc) for doc in docs]
            choices = compact_selection(row, displayed, status, fit_weights)
            choices["conditioned"] = sorted(conditioned_selection(
                context(row | {"present": docs}, displayed, fit_weights), alpha, beta))
            choices["full"] = list(range(len(docs)))
            observed = {}
            for method, selected in choices.items():
                record = inputs[method][2 * index + offset]
                ids = record["ids"]
                body = encode("Candidate passages:\n\n" + "\n\n".join(displayed[i] for i in selected))
                matches = [i for i, token in enumerate(ids) if token == body[0] and ids[i:i + len(body)] == body]
                assert len(matches) == 1, (row["id"], status, method, len(matches))
                if trace_output and method == "annotated" and status == "present":
                    position = matches[0]
                    trace_cases.append({"id": row["id"], "depth": row["depth"], "family": row["family"],
                        "candidate_span": [position, position + len(body)],
                        "support_spans": source_token_spans(tokenizer, displayed, docs, selected,
                                                            row["support_ids"], body, position)})
                texts = [(docs[i]["id"], displayed[i]) for i in selected]
                witnesses = [any(doc == check["doc"] and contains_literal(text, check["literals"])
                                 for doc, text in texts) for check in row["support_checks"]]
                answer_hints = [doc for doc, text in texts if contains_literal(text, record["answers"])]
                observed[method] = {
                    "all_source_witnesses": all(witnesses),
                    "preceding_source_witnesses": sum(witnesses[:-1]),
                    "terminal_document": any(identity == terminal for identity, _ in texts),
                    "terminal_source_witness": witnesses[-1],
                    "answer_literal_any_candidate": bool(answer_hints),
                    "answer_literal_other_source": any(identity != terminal for identity in answer_hints),
                }
            statuses[status] = observed
        rows.append({"id": row["id"], "depth": row["depth"], "coverage": statuses})
    if trace_output:
        padded = work / "compact-width-padding" / "manifest.json"
        padding = read(padded)
        assert padding["compact_reference_sha256"] == manifest_hashes["annotated"]
        assert padding["exact_extension_checks"] == 232 and padding["added_reference_tokens"] == 7168
        panel = [r for depth in (2, 3) for r in sorted((t for t in trace_cases if t["depth"] == depth),
                 key=lambda t: sha256((TRACE_PROTOCOL + t["id"]).encode()).digest())[:32]]
        assert len(panel) == 64 and all(r["candidate_span"][0] >= padding["fixed_prefix_tokens"] for r in panel)
        write_json(trace_output, {"protocol": TRACE_PROTOCOL, "cases": panel,
            "compact_manifest_sha256": manifest_hashes["annotated"], "padded_manifest_sha256": digest(padded),
            "compact_tokens_sha256": input_hashes["annotated"], "padded_tokens_sha256": padding["input_sha256"]["annotated"],
            "fixed_prefix_tokens": padding["fixed_prefix_tokens"], "added_reference_tokens": 7168})
    return {"protocol": PROTOCOL, "fixture_sha256_by_reader": manifest_hashes,
            "input_sha256_by_reader": input_hashes, "native_source_sha256": digest(source),
            "frozen_candidate_token_checks": 2 * len(rows) * len(METHODS), "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trace-output", type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.root, args.work, args.trace_output))
