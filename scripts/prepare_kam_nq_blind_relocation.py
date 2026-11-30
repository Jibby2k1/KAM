#!/usr/bin/env python3
"""Freeze a disjoint supported article panel for inference-visible evidence relocation."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from analyze_kam_nq_lexical_localization import fit_idf, read_articles
from audit_kam_natural_data import digest, stable
from audit_kam_natural_questions_answerability import LEAVES, UPPER, label
from audit_kam_qasper_open_answer import fit_exclusions, normalize
from eval_kam_squad_answerability_transfer import LABELS
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_natural_router import title_key
from prepare_kam_nq_evidence_edits import token_geometry
from prepare_kam_qasper_sufficiency import keyed, read


PROTOCOL = "kam-nq-independent-blind-relocation-v1"
WIDTH = 512
SHARDS = 4


def prepare(args):
    test, cal, relocation, wide, dev = (read(getattr(args,name)) for name in (
        "test", "calibration", "relocation", "wide", "development"))
    assert cal["reserved_test_manifest_sha256"] == digest(args.test)
    assert relocation["reserved_sha256"]["calibration"] == digest(args.calibration)
    assert wide["reserved_sha256"]["relocation"] == digest(args.relocation)
    assert dev["relocation_sha256"] == digest(args.relocation) and dev["provisional_width"] == WIDTH
    tokenizer, model_file = load_locked_tokenizer(args.model)
    assert digest(model_file) == test["sha256"]["tokenizer"]
    for key, value in (("evidence", "evidence_fit"), ("generation", "generation_fit"),
                       ("musique", "musique"), ("squad", "squad")):
        assert digest(getattr(args,key)) == test["sha256"][value]
    cal_rows = {p[k]["id"]:p[k] for p in cal["pairs"] for k in LABELS}
    cal_material = read_articles(args.cal_source, cal_rows, relocation["sources"])
    total, frequency = fit_idf(cal_material.values())
    assert total == dev["idf_windows"]
    idf_file = args.output/"nq-blind-idf.json"
    write_json(idf_file, {"total":total, "frequency":frequency, "calibration_sha256":digest(args.calibration)})

    previous = [p[k] for p in test["pairs"] for k in LABELS] + list(cal_rows.values()) + relocation["cases"] + wide["cases"]
    exclude_titles, exclude_queries = fit_exclusions(args.evidence, args.generation, args.musique)
    for pair in read(args.squad)["pairs"]:
        exclude_titles.add(pair["title_sha256"])
        exclude_queries.update(pair[k]["surface_sha256"] for k in LABELS)
    exclude_titles.update(r["title_sha256"] for r in previous)
    exclude_queries.update(r["question_sha256"] for r in previous)
    exclude_ids = {r["id"] for r in previous}
    exclude_tokens = {r.get("input_sha256", r.get("original_sha256")) for r in previous}
    sources, audit, pool = {}, Counter(), []
    for path in args.fresh_source:
        sources[path.name] = digest(path)
        assert sources[path.name] == wide["sources"][path.name]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=list(LEAVES)):
            for row in batch.to_pylist():
                doc, question, qid = row["document"], row["question"]["text"], row["id"]
                query_hash, title_hash = stable(normalize(question)), stable(title_key(doc["title"]))
                if qid in exclude_ids or title_hash in exclude_titles or query_hash in exclude_queries:
                    audit["already_exposed"] += 1
                    continue
                body = doc["tokens"]
                group, aliases = label(row, body["token"], body["is_html"])
                if group != "supported":
                    continue
                tokens, witnesses, body_bounds = token_geometry(row, tokenizer)
                if not 2048 < len(tokens) <= UPPER or len(witnesses) != 1 or body_bounds[1]-body_bounds[0] < 1024:
                    audit["outside_length_or_single_witness_scope"] += 1
                    continue
                token_hash = keyed(tokens)
                assert token_hash not in exclude_tokens
                pool.append({"id":qid, "title_sha256":title_hash, "question_sha256":query_hash,
                    "input_sha256":token_hash, "input_tokens":len(tokens), "body":body_bounds,
                    "witness":witnesses[0], "question":question, "answers":aliases, "tokens":tokens})
    unique, seen = [], {"id":set(), "title_sha256":set(), "question_sha256":set(), "input_sha256":set()}
    for row in sorted(pool, key=lambda r:stable(PROTOCOL+r["id"])):
        if any(row[k] in values for k,values in seen.items()):
            audit["duplicate_in_pool"] += 1
            continue
        for k,values in seen.items():
            values.add(row[k])
        unique.append(row)
    bands = [[r for r in unique if low < r["input_tokens"] <= high] for low,high in ((2048,4096),(4096,UPPER))]
    count = min(24, min(map(len,bands))//8*8)
    assert count >= 16, (list(map(len,bands)), dict(audit))
    selected = sorted((r for band in bands for r in band[:count]),key=lambda r:(r["input_tokens"],r["id"]))
    config, fixture = (args.output/name for name in ("nq-blind-manifest.json", "nq-blind-cases.json"))
    write_json(fixture, selected)
    write_json(config, {"protocol":PROTOCOL,"width":WIDTH,"shards":SHARDS,"source_sha256":sources,
        "tokenizer_sha256":digest(model_file),"idf_sha256":digest(idf_file),"fixture_sha256":digest(fixture),
        "reserved_sha256":{k:digest(getattr(args,k)) for k in ("test","calibration","relocation","wide","development","squad")},
        "cases":[{k:v for k,v in r.items() if k not in ("tokens","question","answers")} for r in selected],
        "audit":dict(audit),"eligible_by_band":list(map(len,bands))})
    print(dict(audit), list(map(len,bands)), "selected", len(selected), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("test","calibration","relocation","wide","development","model","evidence","generation","musique","squad","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--cal-source",required=True,nargs=2,type=Path)
    cli.add_argument("--fresh-source",required=True,nargs=3,type=Path)
    prepare(cli.parse_args())
