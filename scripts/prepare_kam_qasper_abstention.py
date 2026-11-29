#!/usr/bin/env python3
"""Freeze new paper-disjoint QASPER calibration and test panels."""

import argparse
import json
from pathlib import Path

from audit_kam_natural_data import digest, stable
from audit_kam_qasper_open_answer import audit_split, fit_exclusions, freeze_sample, normalize, read_split
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_qasper_open_answer import BATCH, BUCKET, DECODE_CAP, SEEDS, materialize, measure, publisher_grader


PROTOCOL = "kam-qasper-tail32-abstention-v1"
WINDOW = "tail-32"
READERS = ("protected", WINDOW, "flash")
PAPERS_PER_SHARD = 20
PANELS = {"dev": {"native_unanswerable": 38, "supported_multi": 61, "supported_single": 61},
          "test": {"native_unanswerable": 34, "supported_multi": 63, "supported_single": 63}}


def read(path):
    return json.loads(path.read_bytes())


def build(args):
    tokenizer, token_file = load_locked_tokenizer(args.model_root)
    feasibility = read(args.feasibility)["inputs"]
    inputs = {"train_dev": args.archive, "test": args.evaluation, "tokenizer": token_file,
              "tokenizer_config": token_file.with_name("tokenizer_config.json"), "evidence_fit": args.evidence_fit,
              "generation_fit": args.generation_fit, "musique": args.musique}
    provenance = {f"{name}_sha256": digest(path) for name, path in inputs.items()}
    assert provenance == feasibility
    previous = read(args.prior_manifest)
    assert previous["protocol"] == "kam-qasper-native-open-answer-v1"
    prior = digest(args.prior_manifest)
    assert read(args.prior_summary)["raw_sha256"]["manifest"] == prior
    assert previous["split_sizes"] == {"dev": 8, "test": 384}
    grader, grader_hash = publisher_grader(args.evaluation)
    assert grader_hash == previous["grader_sha256"]
    abstention_ids = tokenizer.encode("INSUFFICIENT", add_special_tokens=False)
    assert len(abstention_ids) == 3 and tokenizer.decode(abstention_ids) == "INSUFFICIENT"
    assert not set(abstention_ids) & set(tokenizer.all_special_ids)

    train, dev = (read_split(args.archive, split) for split in ("train", "dev"))
    reserved = read_split(args.evaluation, "test")
    sources = {"dev": dev, "test": train, "prior": reserved}
    assert not any(set(a) & set(b) for i, a in enumerate(sources.values()) for b in list(sources.values())[i+1:])
    previous_papers = {split: {row["paper_id"] for row in rows} for split, rows in previous["cases"].items()}
    fit_titles, fit_questions = fit_exclusions(args.evidence_fit, args.generation_fit, args.musique)
    args.output.mkdir(parents=True, exist_ok=True)
    public, raw_digests, census = {}, {}, {}
    for phase, targets in PANELS.items():
        assert previous_papers[phase] <= sources[phase].keys()
        excluded = [paper for split, papers in sources.items() for ident, paper in papers.items()
                    if split != phase or ident in previous_papers[phase]]
        excluded_titles = {normalize(p["title"]) for p in excluded}
        excluded_questions = {stable(normalize(q["question"])) for p in excluded for q in p["qas"]} | fit_questions
        remaining = {k: v for k, v in sources[phase].items() if k not in previous_papers[phase]}
        _, candidates = audit_split(tokenizer, remaining, excluded_titles, excluded_questions, fit_titles, True)
        census[phase] = {key: len({r["paper_id"] for r in pool}) for key, pool in candidates.items()}
        assert census[phase]["native_unanswerable"] == targets["native_unanswerable"]
        selection = freeze_sample(candidates, targets, f"{PROTOCOL}:{phase}")
        surfaces = {r["question_id"]: r["question_surface_sha256"] for rows in selection.values() for r in rows}
        rows = materialize(tokenizer, remaining, grader, selection)
        for r in rows:
            canonical = measure(grader, "INSUFFICIENT", r["gold"])
            assert canonical["abstained"] and canonical["answer_f1"] == int(r["cohort"] == "native_unanswerable")
        output = args.output / f"{phase}.json"
        write_json(output, rows)
        raw_digests[phase] = digest(output)
        public[phase] = [{key: val for key, val in r.items() if key not in ("ids", "gold")}
                         | {"input_tokens": len(r["ids"]), "question_surface_sha256": surfaces[r["question_id"]]}
                         for r in rows]
    cases = [r for rows in public.values() for r in rows]
    for key in ("paper_id", "question_id", "question_surface_sha256", "input_sha256"):
        assert len({r[key] for r in cases}) == len(cases)
    for phase, rows in public.items():
        assert not {r["paper_id"] for r in rows} & previous_papers[phase]
        assert len(rows) % PAPERS_PER_SHARD == 0
    write_json(args.output / "manifest.json", {"protocol": PROTOCOL, "prior_manifest_sha256": prior,
        "prior_summary_sha256": digest(args.prior_summary), "source_inputs": provenance,
        "panels": PANELS, "eligible_papers": census, "cases": public, "files_sha256": raw_digests,
        "grader_sha256": grader_hash, "abstention_ids": abstention_ids, "seeds": SEEDS, "readers": READERS,
        "batch": BATCH, "bucket": BUCKET, "decode_cap": DECODE_CAP, "papers_per_shard": PAPERS_PER_SHARD})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "evaluation", "feasibility", "prior_manifest", "prior_summary", "evidence_fit",
                 "generation_fit", "musique", "model_root", "output"):
        parser.add_argument(name, type=Path)
    build(parser.parse_args())
