#!/usr/bin/env python3
"""Freeze unseen full-article witness edits for the locked full-width QASPER probe."""

import argparse
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from audit_kam_natural_data import digest, stable
from audit_kam_natural_questions_answerability import LEAVES, UPPER, label
from audit_kam_qasper_open_answer import fit_exclusions, normalize
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_natural_router import title_key
from prepare_kam_nq_evidence_edits import matched_edit, token_geometry
from prepare_kam_qasper_sufficiency import BATCH, keyed, read


PROTOCOL = "kam-nq-independent-wide-evidence-probe-v1"


def prepare(args):
    paths = (args.path,*args.additional_file)
    if len(paths) != 3 or {p.name for p in paths} != {f"nq-fresh-{i:05d}.parquet" for i in (0,1,3)}:
        raise ValueError("The confirmation uses publisher development shards 0, 1, and 3")
    lock = read(args.lock)
    assert lock["width"] == 4096 and len(lock["weights"]) == lock["width"]
    old = read(args.test)
    tokenizer, token_path = load_locked_tokenizer(args.model)
    assert digest(token_path) == old["sha256"]["tokenizer"]
    for field,key in (("evidence","evidence_fit"),("generation","generation_fit"),("musique","musique"),("squad","squad")):
        assert digest(getattr(args,field)) == old["sha256"][key]
    excluded_titles, excluded_queries = fit_exclusions(args.evidence,args.generation,args.musique)
    for item in read(args.squad)["pairs"]:
        excluded_titles.add(item["title_sha256"])
        excluded_queries.update(item[key]["surface_sha256"] for key in ("supported","unanswerable"))
    calibration = read(args.calibration)
    relocation = read(args.relocation)
    assert calibration["reserved_test_manifest_sha256"] == digest(args.test)
    assert relocation["reserved_sha256"]["test"] == digest(args.test)
    reserved = [p[key] for panel in (old,calibration) for p in panel["pairs"] for key in ("supported","unanswerable")]
    reserved += relocation["cases"]
    excluded_titles.update(r["title_sha256"] for r in reserved)
    excluded_queries.update(r["question_sha256"] for r in reserved)
    prior_ids = {r["id"] for r in reserved}
    prior_inputs = {r.get("input_sha256",r.get("original_sha256")) for r in reserved}
    shas, audit, candidates = {}, Counter(), []
    for source in paths:
        shas[source.name] = digest(source)
        assert shas[source.name] not in {r["sha256"] for r in old["sources"].values()}
        for batch in pq.ParquetFile(source).iter_batches(batch_size=32,columns=list(LEAVES)):
            for row in batch.to_pylist():
                audit["scanned"] += 1
                doc, qid = row["document"], row["id"]
                title, query = stable(title_key(doc["title"])), stable(normalize(row["question"]["text"]))
                if title in excluded_titles or query in excluded_queries or qid in prior_ids:
                    audit["known_reader_fit_or_prior_panel"] += 1
                    continue
                raw = doc["tokens"]
                group, aliases = label(row,raw["token"],raw["is_html"])
                if group != "supported" or not any(len(a.split()) >= 2 for a in aliases):
                    continue
                ids, ranges, body = token_geometry(row,tokenizer)
                if not 2048 < len(ids) <= UPPER:
                    audit["outside_length_window"] += 1
                    continue
                input_hash = keyed(ids)
                assert input_hash not in prior_inputs
                choice, edit = matched_edit(tokenizer,ids,ranges,body,aliases)
                audit[choice] += 1
                if edit is not None:
                    candidates.append(edit | {"id":qid,"input_tokens":len(ids),"input_sha256":input_hash,
                                              "title_sha256":title,"question_sha256":query})
    unique, seen_titles, seen_questions = [], set(), set()
    for row in sorted(candidates,key=lambda r:stable(PROTOCOL+r["id"])):
        title, query = row["title_sha256"],row["question_sha256"]
        if title in seen_titles or query in seen_questions:
            audit["duplicate_in_new_pool"] += 1
            continue
        unique.append(row)
        seen_titles.add(title)
        seen_questions.add(query)
    by_band = [[r for r in unique if low < r["input_tokens"] <= high] for low,high in ((2048,4096),(4096,UPPER))]
    per_band = min(32,min(map(len,by_band))//BATCH*BATCH)
    assert per_band >= 24, (list(map(len,by_band)),dict(audit))
    chosen = sorted((r for band in by_band for r in band[:per_band]),key=lambda r:(r["input_tokens"],r["id"]))
    fixture = args.output/"witness-edit-fixture.json"
    write_json(fixture,chosen)
    write_json(args.output/"witness-edit-manifest.json",{"protocol":PROTOCOL,"publisher_revision":"e8103d5",
        "sources":shas,"qasper_full_width_lock_sha256":digest(args.lock),"tokenizer_sha256":digest(token_path),
        "fixture_sha256":digest(fixture),"audit":dict(audit),"eligible_per_band":list(map(len,by_band)),
        "reserved_sha256":{key:digest(getattr(args,key)) for key in ("test","calibration","relocation","squad")},
        "cases":[{k:v for k,v in r.items() if k != "views"} for r in chosen]})
    print(dict(audit), list(map(len,by_band)), "selected", len(chosen),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("path","model","lock","test","calibration","relocation","evidence","generation","musique","squad","output"):
        cli.add_argument(field,type=Path)
    cli.add_argument("--additional-file",action="append",type=Path,default=[])
    prepare(cli.parse_args())
