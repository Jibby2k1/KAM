#!/usr/bin/env python3
"""Freeze disjoint natural articles with the same annotated witness at two positions."""

import argparse
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from audit_kam_natural_data import digest, stable
from audit_kam_natural_questions_answerability import LEAVES, UPPER, label
from audit_kam_qasper_open_answer import fit_exclusions, normalize, span_in
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_natural_router import title_key
from prepare_kam_nq_evidence_edits import token_geometry
from prepare_kam_qasper_sufficiency import keyed, read


PROTOCOL = "kam-nq-disjoint-witness-relocation-v1"
POSITIONS = ("first","last")


def relocate(row, tokenizer, aliases):
    original, witness_ranges, (left,right) = token_geometry(row,tokenizer)
    if not 2048 < len(original) <= UPPER:
        return "outside_length_window",None
    if len(witness_ranges) != 1:
        return "multiple_witness_ranges",None
    i,j = witness_ranges[0]
    assert left <= i < j <= right
    witness = original[i:j]
    remainder = original[left:i] + original[j:right]
    if len(remainder) < 1024:
        return "short_relocation",None
    front, back = original[:left], original[right:]
    views = {"first":front + witness + remainder + back, "last":front + remainder + witness + back}
    if not all(span_in(alias,normalize(tokenizer.decode(witness))) for alias in aliases):
        return "alias_not_contiguous_in_witness",None
    for tokens in views.values():
        if not all(span_in(alias,normalize(tokenizer.decode(tokens))) for alias in aliases):
            return "alias_not_preserved_after_move",None
    assert Counter(views["first"]) == Counter(original) == Counter(views["last"])
    return "eligible", {"input_tokens":len(original),"original_sha256":keyed(original),"body_range":[left,right],
        "witness_original":[i,j], "witness_tokens":len(witness),"displacement":len(remainder),"answers":aliases,
        "views":views,"views_sha256":{k:keyed(v) for k,v in views.items()}}


def prepare(args):
    old = read(args.test)
    calibration = read(args.calibration)
    assert calibration["reserved_test_manifest_sha256"] == digest(args.test)
    tokenizer, token_path = load_locked_tokenizer(args.model)
    assert digest(token_path) == old["sha256"]["tokenizer"]
    for field in ("evidence", "generation", "musique", "squad"):
        key = {"evidence":"evidence_fit","generation":"generation_fit"}.get(field,field)
        assert digest(getattr(args, field)) == old["sha256"][key]
    excluded_titles, excluded_questions = fit_exclusions(args.evidence,args.generation,args.musique)
    for pair in read(args.squad)["pairs"]:
        excluded_titles.add(pair["title_sha256"])
        excluded_questions.update(pair[phase]["surface_sha256"] for phase in ("supported","unanswerable"))
    reserved = [p[phase] for panel in (old,calibration) for p in panel["pairs"] for phase in ("supported","unanswerable")]
    excluded_titles.update(row["title_sha256"] for row in reserved)
    excluded_questions.update(row["question_sha256"] for row in reserved)
    reserved_inputs = {row["input_sha256"] for row in reserved}
    candidates, counts, src = [], Counter(), {}
    for path in (args.path,*args.additional_file):
        src[path.name] = digest(path)
        assert src[path.name] == old["sources"][path.name]["sha256"]
        for group in pq.ParquetFile(path).iter_batches(batch_size=32,columns=list(LEAVES)):
            for row in group.to_pylist():
                doc, qid = row["document"], row["id"]
                title = stable(title_key(doc["title"]))
                query = stable(normalize(row["question"]["text"]))
                if title in excluded_titles or query in excluded_questions:
                    counts["reserved_or_adaptation_overlap"] += 1
                    continue
                group, aliases = label(row,doc["tokens"]["token"],doc["tokens"]["is_html"])
                if group != "supported":
                    continue
                reason, candidate = relocate(row,tokenizer,aliases)
                counts[reason] += 1
                if candidate is not None:
                    assert candidate["original_sha256"] not in reserved_inputs
                    candidates.append(candidate | {"id":qid,"title_sha256":title,"question_sha256":query})
    selected, titles, queries, inputs = [], set(), set(), set()
    for row in sorted(candidates,key=lambda r:stable(PROTOCOL+r["id"])):
        title, query, input_hash = (row[k] for k in ("title_sha256","question_sha256","original_sha256"))
        if title in titles or query in queries or input_hash in inputs:
            counts["duplicate_in_pool"] += 1
            continue
        selected.append(row)
        titles.add(title)
        queries.add(query)
        inputs.add(input_hash)
    bands = [[r for r in selected if low < r["input_tokens"] <= high] for low,high in ((2048,4096),(4096,UPPER))]
    per_band = min(32,min(map(len,bands))//8*8)
    assert per_band >= 24, (list(map(len,bands)),dict(counts))
    chosen = sorted((row for band in bands for row in band[:per_band]),key=lambda r:(r["input_tokens"],r["id"]))
    assert set(row["title_sha256"] for row in chosen).isdisjoint(excluded_titles)
    raw, manifest = (args.output/name for name in ("nq-witness-relocation-cases.json","nq-witness-relocation-manifest.json"))
    write_json(raw,chosen)
    write_json(manifest,{"protocol":PROTOCOL,"file_sha256":digest(raw),"tokenizer_sha256":digest(token_path),
        "reserved_sha256":{"test":digest(args.test),"calibration":digest(args.calibration),"squad":digest(args.squad)},
        "sources":src,"counts":dict(counts),"usable_by_length_band":list(map(len,bands)),"cases":[
            {k:v for k,v in row.items() if k not in {"views","answers"}} for row in chosen]})
    print(dict(counts),list(map(len,bands)),"selected",len(chosen),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("path","model","test","calibration","evidence","generation","musique","squad","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--additional-file",action="append",type=Path,default=[])
    prepare(cli.parse_args())
