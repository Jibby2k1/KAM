#!/usr/bin/env python3
"""Transfer the locked Natural Questions BM25 relocation rule to scientific papers."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_kam_nq_lexical_localization import locate
from audit_kam_natural_data import digest, stable
from audit_kam_qasper_open_answer import normalize, prompt, span_in
from eval_kam_nq_blind_relocation import ARMS, PROTOCOL as LOCATOR_PROTOCOL, move_tail
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_open_answer import PROTOCOL as ORIGINAL_PROTOCOL, measure, publisher_grader
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, DECODE_CAP, intervals, keyed, read

PROTOCOL = "kam-qasper-blind-layout-transfer-v1"
WIDTH = 512
PAPERS_PER_SHARD = 24
SCORES = ("answer_f1", "answer_em", "abstained")


def question_and_body(tokenizer, row):
    ids = row["ids"]
    full = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    _, combined = full.split("\n\nArticle:\n", 1)
    article, part = combined.rsplit("\n\nQuestion: ", 1)
    question = part.split("<|eot_id|>", 1)[0]
    title, marker, _ = article.partition("\nAbstract\n")
    assert title and marker
    assert prompt(tokenizer, article, question) == full
    encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    assert encoded["input_ids"] == ids and keyed(ids) == row["input_sha256"]
    body, = intervals(encoded["offset_mapping"], full.index(article),
                      [(len(title)+1, len(article))], len(article)).values()
    return question, body


def freeze(original, blind, idf, model, work):
    from prepare_kam_long_sparse import load_locked_tokenizer

    config, packet = original/"manifest.json", original/"test.json"
    spec, lock = read(config), read(blind)
    assert spec["protocol"] == ORIGINAL_PROTOCOL and spec["files_sha256"]["test"] == digest(packet)
    assert lock["protocol"] == LOCATOR_PROTOCOL and lock["width"] == WIDTH
    assert lock["idf_sha256"] == digest(idf) and read(idf)["calibration_sha256"] == lock["reserved_sha256"]["calibration"]
    tokenizer, tok = load_locked_tokenizer(model)
    assert digest(tok) == lock["tokenizer_sha256"]
    material = []
    for raw, committed in zip(read(packet), spec["cases"]["test"], strict=True):
        assert committed == {k: raw[k] for k in committed if k != "input_tokens"} | {"input_tokens": len(raw["ids"])}
        assert 256 < len(raw["ids"]) <= 8192-DECODE_CAP
        question, body = question_and_body(tokenizer, raw)
        material.append(raw | {"question": question, "body": body})
    assert len(material) == 384 and len({r["paper_id"] for r in material}) == 384
    cases = []
    for row in material:
        low, high = row["body"]
        cases.append({key:row[key] for key in ("paper_id","question_id","cohort","input_sha256","body")}
                     | {"input_tokens":len(row["ids"]),"question_sha256":stable(normalize(row["question"])),
                        "eligible":high-low >= WIDTH})
    valid = Counter(row["cohort"] for row in cases if row["eligible"])
    assert set(valid.values()) == {128}, valid
    n_batches = len(cases)//BATCH
    audits = []
    for stratum in range(8):
        begin, end = stratum*n_batches//8, (stratum+1)*n_batches//8
        audits.append(min(range(begin,end), key=lambda i: stable(PROTOCOL+cases[i*BATCH]["question_id"])))
    fixture = work/"qasper-layout-cases.json"
    write_json(fixture, material)
    write_json(work/"qasper-layout-manifest.json", {"protocol": PROTOCOL,"seeds":SEEDS,"arms":ARMS,
        "papers_per_shard":PAPERS_PER_SHARD,"batch":BATCH,"width":WIDTH,"cases":cases,
        "uncached_audit_batch_indices":audits,"tokenizer_sha256":digest(tok),"fixture_sha256":digest(fixture),
        "original_manifest_sha256":digest(config),"original_tokens_sha256":digest(packet),
        "grader_sha256":spec["grader_sha256"],"grader_archive_sha256":spec["publisher_split_archive_sha256"],
        "locator_manifest_sha256":digest(blind),"idf_sha256":digest(idf)})
    print("cases",len(cases),"eligible",dict(valid),"uncached audit batches",audits,flush=True)


def run(work, original, qasper, root, source, checkpoints, seed, shard):
    import torch

    import eval_kam_verified_response_cache as verified
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision
    from kam_ragged_cached_window import StaticRaggedWindowCache
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest = work/"qasper-layout-manifest.json"
    fixture = work/"qasper-layout-cases.json"
    spec, records = read(manifest), read(fixture)
    assert spec["protocol"] == PROTOCOL and spec["fixture_sha256"] == digest(fixture)
    assert spec["original_manifest_sha256"] == digest(original/"manifest.json")
    assert torch.cuda.get_device_name() == GPU and 0 <= shard < len(records)//PAPERS_PER_SHARD
    grader_path = original/"qasper-test-and-evaluator-v0.3.tgz"
    assert spec["grader_archive_sha256"] == digest(grader_path)
    grader, grader_sha = publisher_grader(grader_path)
    assert grader_sha == spec["grader_sha256"]
    idf_path = work/"nq-blind-idf.json"
    assert spec["idf_sha256"] == digest(idf_path)
    idf = read(idf_path)
    freq = Counter(idf["frequency"])
    tokenizer, tok = load_locked_tokenizer(root)
    assert spec["tokenizer_sha256"] == digest(tok)
    start = shard*PAPERS_PER_SHARD
    end = start+PAPERS_PER_SHARD
    batch_data = []
    with torch.inference_mode(), mixed_precision():
        _, model, stack, _, receipt = load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")))
        assert receipt["adapter_sha256"] == read(qasper/"choice.json")["adapter_sha256"][str(seed)]
        stack.context(None,False)
        reader, cache = RaggedAttention(model), StaticRaggedWindowCache(model)
        eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1,-1)
        warmed = set()
        for at in range(start,end,BATCH):
            rows = records[at:at+BATCH]
            arms = {arm:[] for arm in ARMS}
            spent = 0.
            selection = []
            for row, locked in zip(rows,spec["cases"][at:at+BATCH],strict=True):
                original_ids, body, question = row["ids"], row["body"], row["question"]
                assert all(row[key]==locked[key] for key in ("question_id","paper_id","cohort","body"))
                assert len(original_ids) == locked["input_tokens"] and keyed(original_ids) == locked["input_sha256"]
                assert stable(normalize(question)) == locked["question_sha256"] and locked["eligible"]
                before = perf_counter()
                ranges, texts, index, _ = locate(tokenizer,original_ids,body,question,idf["total"],freq,WIDTH)
                chosen = move_tail(original_ids,body,ranges[index])
                spent += perf_counter()-before
                placebo = int(stable(LOCATOR_PROTOCOL+":uniform:"+row["question_id"]),16) % len(ranges)
                uniform = move_tail(original_ids,body,ranges[placebo])
                for changed in (chosen,uniform):
                    assert Counter(changed) == Counter(original_ids) and len(changed) == len(original_ids)
                    assert changed[:body[0]] == original_ids[:body[0]] and changed[body[1]:] == original_ids[body[1]:]
                choice = {}
                for mode, position in (("bm25-32",index),("uniform-32",placebo)):
                    text = normalize(texts[position])
                    choice[mode] = {"range":ranges[position],"gold_string":row["cohort"] != "native_unanswerable"
                                    and any(span_in(normalize(g["answer"]),text) for g in row["gold"])}
                selection.append(choice)
                for arm, ids in zip(ARMS,(original_ids,chosen,uniform,original_ids),strict=True):
                    arms[arm].append({"ids":ids})
            location = at//BATCH
            rotate = (location+SEEDS.index(seed)) % len(ARMS)
            order = ARMS[rotate:]+ARMS[:rotate]
            audit = location in spec["uncached_audit_batch_indices"]
            results = {}
            for j, arm in enumerate(order):
                reader.mode = cache.mode = "flash" if arm == "original-flash" else "tail-32"
                data, indices, cursor, lengths = batch_tokens(reader,arms[arm])
                serving_order = ("retried","uncached") if (location+j)%2 else ("uncached","retried")
                values = verified.benchmark_batch(model,stack,reader,cache,data,indices,cursor,lengths,eos,
                                                  serving_order if audit else ("retried",),warmed)
                out = values["retried"]
                fidelity = None
                if audit:
                    reference = values["uncached"]
                    fidelity = {"tokens":((out["ids"] == reference["ids"]).all(dim=-1) &
                                            (out["counts"] == reference["counts"])).tolist(),
                                "first_logits":torch.equal(out["first_logits"],reference["first_logits"])}
                metrics = [measure(grader,tokenizer.decode(ids[:length],skip_special_tokens=True),row["gold"])
                           for row, ids, length in zip(rows,out["ids"].tolist(),out["counts"].tolist(),strict=True)]
                results[arm] = {"scores":metrics,"peak_bytes":out["peak_bytes"],
                    "generation_seconds":out["generation_seconds"],"first_seconds":out["first_seconds"],
                    "route_seconds":spent if arm == "bm25-32" else 0.,"fidelity":fidelity,
                    "first_mismatch_step":out["first_mismatch_step"],"retry":out["retry"]}
            batch_data.append({"question_ids":[r["question_id"] for r in rows],"cohorts":[r["cohort"] for r in rows],
                "route_decisions":selection,"arms":results})
    write_json(work/f"qasper-layout-{seed}-{shard}.json",{"protocol":PROTOCOL,"seed":seed,"shard":shard,"gpu":GPU,
        "manifest_sha256":digest(manifest),"source_sha256":digest(Path(__file__)),
        "verification_source_sha256":digest(Path(verified.__file__)),"adapter_sha256":receipt["adapter_sha256"],
        "grader_sha256":grader_sha,"batches":batch_data})


def summarize(work):
    manifest=work/"qasper-layout-manifest.json"
    spec, lock = read(manifest), read(work/"qasper-choice.json")
    assert spec["protocol"] == PROTOCOL and tuple(spec["arms"]) == ARMS
    cases = spec["cases"]
    hashes, seeds, sources = {}, {seed:[] for seed in SEEDS}, set()
    for seed, shard in product(SEEDS,range(len(cases)//PAPERS_PER_SHARD)):
        path = work/f"qasper-layout-{seed}-{shard}.json"
        row = read(path)
        assert (row["protocol"],row["seed"],row["shard"]) == (PROTOCOL,seed,shard)
        assert row["manifest_sha256"] == digest(manifest) and row["grader_sha256"] == spec["grader_sha256"]
        assert row["adapter_sha256"] == lock["adapter_sha256"][str(seed)]
        expected=cases[shard*PAPERS_PER_SHARD:(shard+1)*PAPERS_PER_SHARD]
        assert [key for b in row["batches"] for key in b["question_ids"]] == [r["question_id"] for r in expected]
        seeds[seed].extend(row["batches"])
        sources.add((row["source_sha256"],row["verification_source_sha256"]))
        hashes[path.stem] = digest(path)
    assert len(sources) == 1
    for i in range(len(cases)//BATCH):
        base = seeds[SEEDS[0]][i]["route_decisions"]
        assert all(seeds[seed][i]["route_decisions"]==base for seed in SEEDS[1:])
        for seed in SEEDS:
            expected = i in spec["uncached_audit_batch_indices"]
            assert all((b["fidelity"] is not None) == expected for b in seeds[seed][i]["arms"].values())
    fidelity, timings, outcomes = {}, {}, {}
    labels = np.array([row["cohort"] for row in cases])
    paper = np.array([row["paper_id"] for row in cases])
    groups = {"supported":labels!="native_unanswerable","native":labels=="native_unanswerable",
              "single":labels=="supported_single","multi":labels=="supported_multi"}
    for arm in ARMS:
        results = [batch["arms"][arm] for rows in seeds.values() for batch in rows]
        audited = [r["fidelity"] for r in results if r["fidelity"] is not None]
        fidelity[arm]={"token_matches":sum(sum(x["tokens"]) for x in audited),
                       "token_count":len(audited)*BATCH,"all_first_logits_bitwise":all(x["first_logits"] for x in audited)}
        timings[arm]={field:np.quantile([r[field]+(r["route_seconds"] if field.endswith("seconds") else 0.)
                       for r in results],(.5,.95)).tolist() for field in ("first_seconds","generation_seconds","peak_bytes")}
        timings[arm]["rejects"] = sum(r["first_mismatch_step"] is not None for r in results)
        timings[arm]["uncached_fallbacks"] = sum(r["retry"]["second_mismatch_step"] is not None for r in results)
        outcomes[arm]={metric:np.array([[s[metric] for batch in seeds[seed] for s in batch["arms"][arm]["scores"]]
                                       for seed in SEEDS],dtype=float) for metric in SCORES}

    def estimates(scores):
        return {group:{metric:article_ci(values[:,keep],paper[keep]) for metric,values in scores.items()}
                for group,keep in groups.items()}

    skills={arm:estimates(data) for arm,data in outcomes.items()}
    matched={arm:estimates({k:outcomes["bm25-32"][k]-v for k,v in data.items()})
             for arm,data in outcomes.items() if arm!="bm25-32"}
    primary = matched["original-32"]
    f1, native = primary["supported"]["answer_f1"],primary["native"]["abstained"]
    localization = [r for batch in seeds[SEEDS[0]] for r in batch["route_decisions"]]
    return {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"raw_sha256":hashes,"source_hashes":sorted(sources),
        "papers":len(cases),"paired_presentations":len(cases)*len(SEEDS),"fidelity":fidelity,"timing":timings,
        "metrics":skills,"bm25_minus":matched,
        "string_localization_supported":{arm:float(np.mean(np.array([x[arm]["gold_string"] for x in localization])
                                                           [groups["supported"]])) for arm in ("bm25-32","uniform-32")},
        "passes_fidelity":all(a["token_matches"]==a["token_count"] and a["all_first_logits_bitwise"] for a in fidelity.values()),
        "passes_supported_f1":f1["article_mean"]>=.05 and f1["article_bootstrap95_given_seeds"][0]>0,
        "passes_native_guardrail":native["article_mean"]>=-.02 and native["article_bootstrap95_given_seeds"][0]>=-.05}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    modes=(("freeze",("original","blind","idf","model","work")),
           ("run",("work","original","qasper","root","source","checkpoints")),
           ("summary",("work","output")))
    for name,fields in modes:
        command=sub.add_parser(name)
        for field in fields:
            command.add_argument(field,type=Path)
        if name=="run":
            command.add_argument("--seed",type=int,choices=SEEDS,required=True)
            command.add_argument("--shard",type=int,required=True)
    args=cli.parse_args()
    if args.action=="freeze":
        freeze(args.original,args.blind,args.idf,args.model,args.work)
    elif args.action=="run":
        run(args.work,args.original,args.qasper,args.root,args.source,args.checkpoints,args.seed,args.shard)
    else:
        write_json(args.output,summarize(args.work))
