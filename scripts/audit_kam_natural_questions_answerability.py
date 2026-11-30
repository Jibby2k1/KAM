#!/usr/bin/env python3
"""Count and freeze length-balanced full-document native cohorts in Natural Questions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from audit_kam_natural_data import digest, stable
from audit_kam_qasper_open_answer import fit_exclusions, normalize, prompt
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_natural_router import title_key
from prepare_kam_qasper_sufficiency import keyed, read


PROTOCOL = "kam-natural-questions-full-context-feasibility-v1"
UPPER = 8192-64
TOLERANCES = (0, 32, 64, 128)
GROUPS = ("supported", "native_null")
LEAVES = ("id","document.title","document.tokens.token","document.tokens.is_html","question.text","annotations")


def label(row, tokens, html):
    a = row["annotations"]
    spans, short, marker = a["long_answer"], a["short_answers"], a["yes_no_answer"]
    assert len(spans) == len(short) == len(marker) == 5
    if all(x["candidate_index"] < 0 and not y["text"] and kind == -1
           for x,y,kind in zip(spans,short,marker,strict=True)):
        return "native_null", []
    votes, aliases = Counter(), defaultdict(set)
    for witness, a_short, kind in zip(spans,short,marker,strict=True):
        if kind != -1 or not a_short["text"] or witness["candidate_index"] < 0:
            continue
        normalized = []
        for lo,hi,text in zip(a_short["start_token"],a_short["end_token"],a_short["text"],strict=True):
            if not witness["start_token"] <= lo < hi <= witness["end_token"] <= len(tokens):
                break
            content = " ".join(t for t,skip in zip(tokens[lo:hi],html[lo:hi],strict=True) if not skip)
            if not normalize(text) or normalize(content) != normalize(text):
                break
            normalized.append(normalize(text))
        else:
            key = tuple(sorted(normalized))
            votes[key] += 1
            aliases[key].add(" ".join(normalized))
    agreement = [group for group,count in votes.items() if count >= 3]
    assert len(agreement) <= 1
    return ("supported", sorted(aliases[agreement[0]])) if agreement else (None, [])


def match(left, right, tolerance):
    left, right = (sorted(group,key=lambda r: (r["input_tokens"],r["rank"])) for group in (left,right))
    i, j, pairs = 0, 0, []
    while i < len(left) and j < len(right):
        a,b = left[i],right[j]
        distance = b["input_tokens"]-a["input_tokens"]
        if abs(distance) <= tolerance:
            pairs.append((a,b,distance))
            i += 1
            j += 1
        elif distance > 0:
            i += 1
        else:
            j += 1
    return pairs


def scan(path, tokenizer, excluded_titles, excluded_questions, include_ids):
    data = pq.ParquetFile(path)
    counts, rows = Counter(), []
    for batch in data.iter_batches(batch_size=32,columns=list(LEAVES)):
        queued = []
        for row in batch.to_pylist():
            counts["rows"] += 1
            doc, question = row["document"], row["question"]["text"]
            title_hash, query_hash = stable(title_key(doc["title"])), stable(normalize(question))
            if title_hash in excluded_titles or query_hash in excluded_questions:
                counts["known_adaptation_or_transfer_overlap"] += 1
                continue
            tokens, html = doc["tokens"]["token"], doc["tokens"]["is_html"]
            group, answers = label(row,tokens,html)
            if group is None:
                counts["ambiguous_or_outside_open_answer"] += 1
                continue
            counts[group+"_before_length_filter"] += 1
            body = " ".join(t for t,skip in zip(tokens,html,strict=True) if not skip)
            rendered = prompt(tokenizer,doc["title"]+"\n\n"+body,question)
            queued.append((rendered,title_hash,query_hash,group,row["id"],answers))
        if not queued:
            continue
        inputs = tokenizer([item[0] for item in queued],add_special_tokens=False,verbose=False)["input_ids"]
        for (_,title_hash,query_hash,group,id_,answers),ids in zip(queued,inputs,strict=True):
            length = len(ids)
            if not 256 < length <= UPPER:
                counts[group+"_outside_window"] += 1
                continue
            record = {"id":id_,"rank":stable(PROTOCOL+id_),"title_sha256":title_hash,"question_sha256":query_hash,
                      "cohort":group,"input_tokens":length,"input_sha256":keyed(ids)}
            if include_ids:
                record |= {"ids":ids,"answers":answers}
            rows.append(record)
    assert counts["rows"] == data.metadata.num_rows
    return rows, counts


def by_band(rows, lower, upper):
    return {group:[r for r in rows if r["cohort"]==group and lower<r["input_tokens"]<=upper] for group in GROUPS}


def balances(pairs):
    return [sorted((q for q in pairs if (q[2]>0)-(q[2]<0)==sign),
                   key=lambda pair: stable(PROTOCOL+pair[0]["id"]+pair[1]["id"])) for sign in (-1,0,1)]


def balance_count(pairs):
    short, same, long = balances(pairs)
    return 2*min(len(short),len(long)) + 2*(len(same)//2)


def freeze(pairs, count):
    short, same, long = balances(pairs)
    ties = 2*(min(count,len(same))//2)
    per_side = (count-ties)//2
    assert per_side <= min(len(short),len(long))
    return same[:ties] + short[:per_side] + long[:per_side]


def audit(paths, model, evidence, generation, musique, squad, output, raw_output, reserved=None):
    tokenizer, lock = load_locked_tokenizer(model)
    excluded_titles, excluded_question = fit_exclusions(evidence, generation, musique)
    for row in read(squad)["pairs"]:
        excluded_titles.add(row["title_sha256"])
        excluded_question.update(row[label]["surface_sha256"] for label in ("supported","unanswerable"))
    if reserved is not None:
        for row in read(reserved)["pairs"]:
            for variant in ("supported", "unanswerable"):
                excluded_titles.add(row[variant]["title_sha256"])
                excluded_question.add(row[variant]["question_sha256"])
    sources = {}
    rows = []
    for path in paths:
        raw, counts = scan(path,tokenizer,excluded_titles,excluded_question,raw_output is not None)
        rows.extend(raw)
        sources[path.name] = {"sha256":digest(path),"audit":dict(counts)}
    chosen, titles, queries = [], set(), set()
    for row in sorted(rows,key=lambda r: r["rank"]):
        title, query = row["title_sha256"],row["question_sha256"]
        if title in titles or query in queries:
            continue
        chosen.append(row)
        titles.add(title)
        queries.add(query)

    panels = {}
    for lower, upper in ((256,UPPER),(2048,UPPER),(4096,UPPER)):
        groups = by_band(chosen,lower,upper)
        matches = {str(tolerance):match(*groups.values(),tolerance) for tolerance in TOLERANCES}
        panels[f"{lower+1}-{upper}"] = {"counts":{k:len(v) for k,v in groups.items()},
            "length_matching":{k:{"pairs":len(v),"largest_distance":max((abs(r[2]) for r in v),default=0)}
                               for k,v in matches.items()}}
    result = {"protocol":PROTOCOL,"sources":sources,"projected_columns":LEAVES,
              "eligible_before_document_deduplication":len(rows),"unique_articles":len(titles),
              "full_context_panels":panels,"sha256":{k:digest(p) for k,p in {
                  "tokenizer":lock,"evidence_fit":evidence,"generation_fit":generation,"musique":musique,"squad":squad}.items()}}
    if raw_output is not None:
        bands = [match(*by_band(chosen,lower,upper).values(),32) for lower,upper in ((2048,4096),(4096,UPPER))]
        per_band = 48 if reserved is None else 36
        assert all(balance_count(group)>=per_band for group in bands), [balance_count(group) for group in bands]
        pairs = [row for group in bands for row in freeze(group,per_band)]
        pairs.sort(key=lambda row: max(row[0]["input_tokens"],row[1]["input_tokens"]))
        def pair_record(pair):
            support, missing, distance = pair
            return {"supported":support,"unanswerable":missing,"length_difference":distance}
        public = [pair_record(({k:v for k,v in a.items() if k not in {"ids","answers","rank"}},
                               {k:v for k,v in b.items() if k not in {"ids","answers","rank"}},d))
                  for a,b,d in pairs]
        write_json(raw_output,[pair_record(row) for row in pairs])
        result |= {"pairs":public,"reader_fixture_sha256":digest(raw_output),"max_matched_length_difference":32}
    if reserved is not None:
        result["reserved_test_manifest_sha256"] = digest(reserved)
    write_json(output,result)
    print(sources,panels,"frozen",len(result.get("pairs",[])),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("path","model","evidence","generation","musique","squad","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--additional-file",action="append",type=Path,default=[])
    parser.add_argument("--freeze-test",type=Path)
    parser.add_argument("--reserve-test",type=Path)
    a=parser.parse_args()
    audit([a.path,*a.additional_file],a.model,a.evidence,a.generation,a.musique,a.squad,a.output,a.freeze_test,a.reserve_test)
