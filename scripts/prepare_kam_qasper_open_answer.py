#!/usr/bin/env python3
"""Materialize the frozen, untruncated QASPER token buffers and development cases."""

import argparse
import json
from pathlib import Path
import tarfile
from types import ModuleType

from audit_kam_natural_data import digest, stable
from audit_kam_qasper_open_answer import TARGETS, native_content, normalize, prompt, read_split
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer


PROTOCOL = "kam-qasper-native-open-answer-v1"
READERS = ("protected", "tail-32", "tail-256", "flash")
SEEDS = (731201, 731211, 731221)
DECODE_CAP = 24
BATCH = 4
BUCKET = 512
BATCHES_PER_SHARD = 4
OUTPUT_KEYS = ("answer_f1", "answer_em", "abstained", "empty", "tokens", "cap")


def publisher_grader(archive):
    with tarfile.open(archive, "r:gz") as source:
        with source.extractfile("qasper_evaluator.py") as stream:
            code = stream.read()
    grader = ModuleType("published_qasper_evaluator")
    exec(compile(code, "qasper_evaluator.py", "exec"), grader.__dict__)
    return grader, stable(code.decode())


def measure(grader, output, gold):
    # The ordered byte string is the model's canonical rejection action.
    response = output.strip()
    abstained = response == "INSUFFICIENT"
    scored = "Unanswerable" if abstained else response
    norm = grader.normalize_answer(scored)
    f1 = max(grader.token_f1_score(scored, reference["answer"]) for reference in gold)
    em = bool(norm) and any(norm == grader.normalize_answer(reference["answer"]) for reference in gold)
    return {"answer_f1": f1, "answer_em": em, "abstained": abstained, "empty": not response}


def materialize(tokenizer, papers, grader, selection):
    result = []
    for label, rows in selection.items():
        for chosen in rows:
            paper_id, question_id = chosen["paper_id"], chosen["question_id"]
            paper = papers[paper_id]
            question, = (q for q in paper["qas"] if q["question_id"] == question_id)
            _, article = native_content(paper)
            ids = tokenizer.encode(prompt(tokenizer, article, question["question"]), add_special_tokens=False)
            ids_hash = stable(json.dumps(ids, separators=(",", ":")))
            assert len(ids) + DECODE_CAP <= 8192 and len(ids) > 256
            if "input_sha256" in chosen:
                assert (ids_hash, len(ids), stable(normalize(question["question"]))) == (
                    chosen["input_sha256"], chosen["input_tokens"], chosen["question_surface_sha256"])
            gold = grader.get_answers_and_evidence({paper_id: {"qas": [question]}}, True)[question_id]
            gold = [{key: row[key] for key in ("answer", "type")} for row in gold]
            assert gold and all(grader.normalize_answer(row["answer"]) for row in gold)
            types = {row["type"] for row in gold}
            assert types == {"none"} if label == "native_unanswerable" else types <= {"extractive", "abstractive"}
            result.append({"paper_id": paper_id, "question_id": question_id, "cohort": label,
                           "input_sha256": ids_hash, "ids": ids, "gold": gold,
                           "answer_types": sorted(types)})
    assert len(result) == len({row["paper_id"] for row in result}) == len({row["question_id"] for row in result})
    return sorted(result, key=lambda row: (len(row["ids"]), row["question_id"]))


def development_cases(tokenizer, papers):
    pools = {"native_unanswerable": [], "supported": []}
    for paper_id in sorted(papers, key=lambda pid: stable(f"{PROTOCOL}:dev:{pid}")):
        _, article = native_content(papers[paper_id])
        for question in papers[paper_id]["qas"]:
            notes = [r["answer"] for r in question["answers"]]
            if notes and all(r["unanswerable"] for r in notes):
                group = "native_unanswerable"
            elif notes and all(not r["unanswerable"] and r["yes_no"] is None for r in notes):
                group = "supported"
            else:
                continue
            ids = tokenizer.encode(prompt(tokenizer, article, question["question"]), add_special_tokens=False)
            if 512 < len(ids) + DECODE_CAP <= 8192:
                pools[group].append({"paper_id": paper_id, "question_id": question["question_id"], "length": len(ids)})
                break
    cases = {}
    for group, pool in pools.items():
        ranked = sorted(pool, key=lambda row: (row["length"], row["question_id"]))
        cases[group] = [ranked[int((len(ranked) - 1) * p)] for p in (.25, .5, .8, .99)]
    return cases


def build(archive, evaluation, selection_path, feasibility_path, model_root, out):
    tokenizer, lock = load_locked_tokenizer(model_root)
    feasibility = json.loads(feasibility_path.read_bytes())
    selection = json.loads(selection_path.read_bytes())
    assert selection["protocol"] == "kam-qasper-native-open-8k-selection-v1"
    assert selection["feasibility_sha256"] == digest(feasibility_path)
    assert selection["width"] == 8192 and selection["decode_reserve"] >= DECODE_CAP
    pins = feasibility["inputs"]
    for label, path in (("train_dev", archive), ("test", evaluation), ("tokenizer", lock),
                        ("tokenizer_config", lock.with_name("tokenizer_config.json"))):
        assert pins[f"{label}_sha256"] == digest(path), label
    grader, grader_hash = publisher_grader(evaluation)
    train, dev = (read_split(archive, split) for split in ("train", "dev"))
    assert not train.keys() & dev.keys()
    assert {k: len(v) for k, v in selection["cohorts"].items()} == TARGETS
    panels = {"test": materialize(tokenizer, train, grader, selection["cohorts"]),
              "dev": materialize(tokenizer, dev, grader, development_cases(tokenizer, dev))}
    assert len(panels["test"]) == 384 and len(panels["dev"]) == 8
    assert grader.token_f1_score("red blue", "The red green") == .5
    assert measure(grader, "INSUFFICIENT", [{"answer": "Unanswerable"}]) == {
        "answer_f1": 1.0, "answer_em": True, "abstained": True, "empty": False}
    assert not measure(grader, "Insufficient information", [{"answer": "Unanswerable"}])["abstained"]
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for split, rows in panels.items():
        path = out / f"{split}.json"
        write_json(path, rows)
        files[split] = digest(path)
    specs = {split: [dict(r | {"input_tokens": len(r["ids"])}) for r in rows] for split, rows in panels.items()}
    for rows in specs.values():
        for row in rows:
            del row["ids"], row["gold"]
    manifest = {"protocol": PROTOCOL, "selection_sha256": digest(selection_path),
                "feasibility_sha256": digest(feasibility_path), "grader_sha256": grader_hash,
                "publisher_split_archive_sha256": digest(evaluation), "split_sizes": {k: len(v) for k, v in panels.items()},
                "files_sha256": files, "cases": specs, "batch": BATCH, "bucket": BUCKET,
                "batch_per_shard": BATCHES_PER_SHARD, "decode_cap": DECODE_CAP, "readers": READERS, "seeds": SEEDS}
    write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "evaluation", "selection", "feasibility", "model_root", "output"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    build(a.archive, a.evaluation, a.selection, a.feasibility, a.model_root, a.output)
