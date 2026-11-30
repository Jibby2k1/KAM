#!/usr/bin/env python3
"""Compare blind evidence relocation with matched generation controls."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter
from types import ModuleType

import numpy as np

from analyze_kam_nq_lexical_localization import locate
from audit_kam_natural_data import digest, stable
from audit_kam_qasper_open_answer import normalize, span_in
from eval_kam_squad_answerability_transfer import GRADER_SHA, article_ci, reader_metrics
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, keyed, read


PROTOCOL = "kam-nq-independent-blind-relocation-v1"
ARMS = ("original-32", "bm25-32", "uniform-32", "original-flash")


def move_tail(tokens, body, window):
    low, high = window
    assert body[0] <= low < high <= body[1]
    return tokens[:low] + tokens[high:body[1]] + tokens[low:high] + tokens[body[1]:]


def run(work, root, source, checkpoints, seed, shard):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, generate
    from eval_kam_qasper_sufficiency import audit_prompt, projection
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest = work/"nq-blind-manifest.json"
    fixture, idf_file = work/"nq-blind-cases.json", work/"nq-blind-idf.json"
    spec, rows, idf = read(manifest), read(fixture), read(idf_file)
    assert spec["protocol"] == PROTOCOL and torch.cuda.get_device_name() == GPU
    assert spec["fixture_sha256"] == digest(fixture) and spec["idf_sha256"] == digest(idf_file)
    assert idf["calibration_sha256"] == spec["reserved_sha256"]["calibration"]
    assert 0 <= shard < spec["shards"] and len(rows) % (BATCH*spec["shards"]) == 0
    n = len(rows)//spec["shards"]
    selected = rows[n*shard:n*(shard+1)]
    for row, record in zip(selected,spec["cases"][n*shard:n*(shard+1)],strict=True):
        assert keyed(row["tokens"]) == record["input_sha256"] and len(row["tokens"]) == record["input_tokens"]
        assert record == {k:row[k] for k in record}
    grader = work/"evaluate-v2.0.py"
    assert digest(grader) == GRADER_SHA
    scoring = ModuleType("publisher_squad_v2")
    exec(compile(grader.read_bytes(),"evaluate-v2.0.py","exec"), scoring.__dict__)
    tokenizer, token_file = load_locked_tokenizer(root)
    assert spec["tokenizer_sha256"] == digest(token_file)
    frequency = Counter(idf["frequency"])
    records, timing, checks = {arm:[] for arm in ARMS}, {arm:[] for arm in ARMS}, {}
    retrieval = []
    with torch.inference_mode():
        _, model, stack, _, receipt = load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")))
        assert receipt["adapter_sha256"] == read(work/"qasper-choice.json")["adapter_sha256"][str(seed)]
        stack.context(None,False)
        attention = RaggedAttention(model)
        transform = projection(model.config.hidden_size)
        eos = torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
        with attention.installed():
            for start in range(0,len(selected),BATCH):
                batch = selected[start:start+BATCH]
                by_arm = {arm:[] for arm in ARMS}
                route_seconds = 0.
                for row in batch:
                    tokens, body = row["tokens"], row["body"]
                    before = perf_counter()
                    ranges, texts, chosen, _ = locate(tokenizer,tokens,body,row["question"],idf["total"],frequency,spec["width"])
                    moved = move_tail(tokens,body,ranges[chosen])
                    route_seconds += perf_counter()-before
                    uniform = int(stable(PROTOCOL+":uniform:"+row["id"]),16) % len(ranges)
                    sham = move_tail(tokens,body,ranges[uniform])
                    for changed in (moved,sham):
                        assert len(changed) == len(tokens) and Counter(changed) == Counter(tokens)
                        assert changed[:body[0]] == tokens[:body[0]] and changed[body[1]:] == tokens[body[1]:]
                    for arm, layout in zip(ARMS,(tokens,moved,sham,tokens),strict=True):
                        by_arm[arm].append({"ids":layout})
                    audits = {}
                    for arm,index in (("bm25-32",chosen),("uniform-32",uniform)):
                        left,right = ranges[index]
                        a,b = row["witness"]
                        audits[arm] = {"range":ranges[index],"complete_witness":left <= a and b <= right,
                            "alias":any(span_in(answer,normalize(texts[index])) for answer in row["answers"])}
                    retrieval.append({"id":row["id"],**audits})
                rotate = (shard + start//BATCH + SEEDS.index(seed)) % len(ARMS)
                for arm in ARMS[rotate:] + ARMS[:rotate]:
                    attention.mode = "flash" if arm == "original-flash" else "tail-32"
                    data, indices, cursor, lengths = batch_tokens(attention,by_arm[arm])
                    shape = f"{attention.mode}-{data.size(1)}"
                    if shape not in checks:
                        checks[shape] = audit_prompt(model,data,indices,cursor,lengths,transform)
                    output, counts, _, seconds = generate(model,data,indices,cursor,eos)
                    timing[arm].append(seconds | {"route_seconds":route_seconds if arm == "bm25-32" else 0.})
                    for row,ids,count in zip(batch,output,counts,strict=True):
                        answer = tokenizer.decode(ids[:count],skip_special_tokens=True)
                        records[arm].append({"id":row["id"],**reader_metrics(scoring,answer,row["answers"])})
    write_json(work/f"nq-blind-{seed}-{shard}.json", {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),
        "source_sha256":digest(Path(__file__)),"seed":seed,"shard":shard,"adapter_sha256":receipt["adapter_sha256"],
        "gpu":GPU,"grader_sha256":digest(grader),"checks":checks,"retrieval":retrieval,"records":records,"timing":timing})


def summarize(work):
    path = work/"nq-blind-manifest.json"
    spec = read(path)
    assert spec["protocol"] == PROTOCOL
    cases, shards = spec["cases"], range(spec["shards"])
    papers = np.array([r["title_sha256"] for r in cases])
    n = len(cases)//len(shards)
    assert len(papers) == len(set(papers))
    rows, hashes = {}, {}
    cutoff = read(work/"qasper-choice.json")
    for seed, shard in product(SEEDS,shards):
        record_path = work/f"nq-blind-{seed}-{shard}.json"
        record = read(record_path)
        assert (record["protocol"],record["seed"],record["shard"]) == (PROTOCOL,seed,shard)
        assert record["manifest_sha256"] == digest(path) and record["grader_sha256"] == GRADER_SHA
        assert record["adapter_sha256"] == cutoff["adapter_sha256"][str(seed)]
        ids = [r["id"] for r in cases[shard*n:(shard+1)*n]]
        assert [r["id"] for r in record["retrieval"]] == ids
        assert all([r["id"] for r in record["records"][arm]] == ids for arm in ARMS)
        assert all(len(record["timing"][arm])*BATCH == n for arm in ARMS)
        if seed != SEEDS[0]:
            assert record["retrieval"] == rows[SEEDS[0],shard]["retrieval"]
        rows[seed,shard] = record
        hashes[record_path.stem] = digest(record_path)
    outcomes, measurements = {}, {}
    for arm in ARMS:
        values = [[r for shard in shards for r in rows[seed,shard]["records"][arm]] for seed in SEEDS]
        metrics = {k:np.array([[r[k] for r in v] for v in values],dtype=float) for k in ("f1","em","abstained")}
        outcomes[arm] = metrics
        times = [r for row in rows.values() for r in row["timing"][arm]]
        measurements[arm] = {k:article_ci(v,papers) for k,v in metrics.items()} | {"seconds":{
            key:dict(zip(("p50","p95"),np.quantile([r[key]+r["route_seconds"] for r in times],(.5,.95)).tolist(),strict=True))
            for key in ("first_seconds","generation_seconds")},"route_median_seconds":float(np.median([r["route_seconds"] for r in times]))}
    contrasts = {arm:{k:article_ci(outcomes["bm25-32"][k]-outcomes[arm][k],papers) for k in outcomes[arm]}
                 for arm in ARMS if arm != "bm25-32"}
    primary = contrasts["original-32"]["f1"]
    retrieval = [item for shard in shards for item in rows[SEEDS[0],shard]["retrieval"]]
    return {"protocol":PROTOCOL,"manifest_sha256":digest(path),"raw_sha256":hashes,"articles":len(cases),
        "measurements":measurements,"bm25_minus_others":contrasts,"primary_passes":primary["article_mean"] >= .05
            and primary["article_bootstrap95_given_seeds"][0]>0,"localization":{arm:{metric:article_ci(
                np.array([[r[arm][metric] for r in retrieval]],dtype=float),papers) for metric in ("alias","complete_witness")}
                for arm in ("bm25-32","uniform-32")}}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action",required=True)
    for action,names in (("run",("work","root","source","checkpoints")),("summary",("work","output"))):
        cmd = commands.add_parser(action)
        for name in names:
            cmd.add_argument(name,type=Path)
        if action == "run":
            cmd.add_argument("seed",type=int,choices=SEEDS)
            cmd.add_argument("shard",type=int)
    args = cli.parse_args()
    if args.action == "run":
        run(args.work,args.root,args.source,args.checkpoints,args.seed,args.shard)
    else:
        write_json(args.output,summarize(args.work))
