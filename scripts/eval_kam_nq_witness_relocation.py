#!/usr/bin/env python3
"""Compare answer quality and latency after exact witness relocation."""

import argparse
from itertools import product
from pathlib import Path
from types import ModuleType

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_squad_answerability_transfer import GRADER_SHA, article_ci, reader_metrics
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, keyed, read


PROTOCOL = "kam-nq-disjoint-witness-relocation-v1"
POSITIONS = ("first","last")
READERS = ("tail-32","tail-256","flash")
SHARDS = 4


def run(work, root, source, checkpoints, seed, shard):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, generate
    from eval_kam_qasper_sufficiency import audit_prompt, projection
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest = work/"nq-witness-relocation-manifest.json"
    fixture = work/"nq-witness-relocation-cases.json"
    spec, rows = read(manifest), read(fixture)
    assert spec["protocol"] == PROTOCOL and spec["file_sha256"] == digest(fixture)
    assert torch.cuda.get_device_name() == GPU and len(rows) % (BATCH*SHARDS) == 0
    per_shard = len(rows)//SHARDS
    selected = rows[shard*per_shard:(shard+1)*per_shard]
    lock = read(work/"qasper-choice.json")
    grader = work/"evaluate-v2.0.py"
    assert digest(grader) == GRADER_SHA
    scoring = ModuleType("publisher_squad_v2")
    exec(compile(grader.read_bytes(),"evaluate-v2.0.py","exec"),scoring.__dict__)
    for row in selected:
        early, late = (row["views"][side] for side in POSITIONS)
        a,b = row["body_range"]
        block = row["witness_tokens"]
        assert early[:a] == late[:a] and early[b:] == late[b:]
        assert early[a:a+block] == late[b-block:b] and early[a+block:b] == late[a:b-block]
        for side in POSITIONS:
            ids = row["views"][side]
            assert len(ids) == row["input_tokens"] and keyed(ids) == row["views_sha256"][side]
    with torch.inference_mode():
        _, model, stack, _, saved = load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")))
        assert saved["adapter_sha256"] == lock["adapter_sha256"][str(seed)]
        tokenizer, token_file = load_locked_tokenizer(root)
        assert digest(token_file) == spec["tokenizer_sha256"]
        eos = torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
        transform = projection(model.config.hidden_size)
        stack.context(None,False)
        attention = RaggedAttention(model)
        records = {position:{mode:[] for mode in READERS} for position in POSITIONS}
        times = {position:{mode:[] for mode in READERS} for position in POSITIONS}
        warmed = {}
        with attention.installed():
            for start in range(0,len(selected),BATCH):
                batch = selected[start:start+BATCH]
                rotation = (shard+start//BATCH+SEEDS.index(seed)) % len(READERS)
                sides = POSITIONS if rotation % 2 == 0 else POSITIONS[::-1]
                modes = READERS[rotation:] + READERS[:rotation]
                for side in sides:
                    data, indices, cursor, lengths = batch_tokens(attention,[{"ids":r["views"][side]} for r in batch])
                    assert lengths == tuple(r["input_tokens"] for r in batch)
                    for mode in modes:
                        attention.mode = mode
                        width = data.size(1)
                        shape = f"{mode}-{width}"
                        if shape not in warmed:
                            warmed[shape] = audit_prompt(model,data,indices,cursor,lengths,transform)
                        output, counts, _, seconds = generate(model,data,indices,cursor,eos)
                        times[side][mode].append(seconds)
                        for row, ids, count in zip(batch,output,counts,strict=True):
                            answer = tokenizer.decode(ids[:count],skip_special_tokens=True)
                            records[side][mode].append({"id":row["id"],**reader_metrics(scoring,answer,row["answers"])})
    write_json(work/f"nq-relocation-{seed}-{shard}.json",{"protocol":PROTOCOL,"seed":seed,"shard":shard,"gpu":GPU,
        "adapter_sha256":saved["adapter_sha256"],"manifest_sha256":digest(manifest),"source_sha256":digest(Path(__file__)),
        "grader_sha256":digest(grader),"checks":warmed,"records":records,"times":times})


def summarize(work):
    config = work/"nq-witness-relocation-manifest.json"
    manifest = read(config)
    assert manifest["protocol"] == PROTOCOL
    cases = manifest["cases"]
    per_shard = len(cases)//SHARDS
    papers = np.array([r["title_sha256"] for r in cases])
    assert len(set(papers)) == len(cases)
    frozen = read(work/"qasper-choice.json")
    receipts, hashes = {}, {}
    for seed,shard in product(SEEDS,range(SHARDS)):
        expected = [r["id"] for r in cases[shard*per_shard:(shard+1)*per_shard]]
        path = work/f"nq-relocation-{seed}-{shard}.json"
        data = read(path)
        assert (data["protocol"],data["seed"],data["shard"]) == (PROTOCOL,seed,shard)
        assert data["manifest_sha256"] == digest(config) and data["grader_sha256"] == GRADER_SHA
        assert data["adapter_sha256"] == frozen["adapter_sha256"][str(seed)] and data["checks"]
        assert all(v == {"hidden":BATCH*4096,"logits":BATCH*128256} for v in data["checks"].values())
        for side, mode in product(POSITIONS,READERS):
            assert [r["id"] for r in data["records"][side][mode]] == expected
            assert len(data["times"][side][mode])*BATCH == len(expected)
        receipts[seed,shard] = data
        hashes[path.stem] = digest(path)
    conditions, scores = {}, {}
    for side,mode in product(POSITIONS,READERS):
        results = [[r for i in range(SHARDS) for r in receipts[seed,i]["records"][side][mode]] for seed in SEEDS]
        scores[side,mode] = {metric:np.array([[r[metric] for r in s] for s in results],dtype=float)
                             for metric in ("f1","em","abstained")}
        batches = [r for packet in receipts.values() for r in packet["times"][side][mode]]
        assert all(0 < r["first_seconds"] <= r["generation_seconds"] for r in batches)
        conditions[f"{side}-{mode}"] = {metric:article_ci(values,papers) for metric,values in scores[side,mode].items()}
        conditions[f"{side}-{mode}"]["seconds"] = {key:dict(zip(("p50","p95"),np.quantile(
            [r[key] for r in batches],(.5,.95)).tolist(),strict=True)) for key in ("first_seconds","generation_seconds")}

    def contrast(cells):
        return {k:article_ci(sum(sign*scores[side,mode][k] for sign,side,mode in cells),papers) for k in ("f1","em","abstained")}

    effects = {mode:contrast(((1,"last",mode),(-1,"first",mode))) for mode in READERS}
    interaction = contrast(((1,"last","tail-32"),(-1,"last","flash"),(-1,"first","tail-32"),(1,"first","flash")))
    upgrade = contrast(((1,"first","tail-256"),(-1,"first","tail-32")))
    return {"protocol":PROTOCOL,"documents":len(cases),"manifest_sha256":digest(config),"raw_sha256":hashes,
            "conditions":conditions,"last_minus_first":effects,"placement_gain_tail_minus_full":interaction,
            "first_256_minus_32":upgrade,"primary_f1_gate":interaction["f1"]["article_mean"] >= .05
            and interaction["f1"]["article_bootstrap95_given_seeds"][0] > 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    for mode,fields in (("run",("work","root","source","checkpoints")),("summary",("work","output"))):
        command = commands.add_parser(mode)
        for key in fields:
            command.add_argument(key,type=Path)
        if mode == "run":
            command.add_argument("seed",type=int,choices=SEEDS)
            command.add_argument("shard",type=int,choices=range(SHARDS))
    args = parser.parse_args()
    if args.action == "run":
        run(args.work,args.root,args.source,args.checkpoints,args.seed,args.shard)
    else:
        write_json(args.output,summarize(args.work))
