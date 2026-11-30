#!/usr/bin/env python3
"""Compare frozen causal readers on the untruncated, eligible MultiFieldQA-en cases."""

import argparse
import ast
import json
import re
import string
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_kam_natural_data import digest, stable
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-longbench-multifieldqa-cached-readers-v1"
DATASET = "multifieldqa_en"
FILES = {
    "data.zip": "5f97abb5457f43a28d7c15526f54ed4fe93a706e94402d16479efb9f23b020a7",
    "metrics.py": "e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323",
    "dataset2prompt.json": "56d22ad4f382169c2b8a11ff4c982a4a1bea096c8152b0f0b85b64686b157c30",
    "dataset2maxlen.json": "72966b3c0933e214591637fb085798c5e687ebff4ddaab5d99bbc31120532022",
}
CAP = 64
SEEDS = (731201, 731211, 731221)
POLICIES = ("protected", "tail-8", "flash")
BANDS = ("up-to-4K", "4K-to-8K")
BATCH = 4
BATCHES_PER_SHARD = 6
PILOT_ID = "synthetic-runtime-pilot"
DEVICE = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


@dataclass(frozen=True)
class ReaderWorkload:
    prefix: str
    protocol: str
    assets: dict
    cap: int
    policies: tuple
    batches_per_shard: int
    grade_factory: object


def multifield_grade(work):
    score_f1, normalize = publisher_metrics(work/"metrics.py")

    def measure(answer, answers):
        return {"f1":max(score_f1(answer, gold) for gold in answers),
                "em":int(any(normalize(answer) == normalize(gold) for gold in answers))}

    return measure


MULTIFIELD = ReaderWorkload("longbench",PROTOCOL,FILES,CAP,POLICIES,BATCHES_PER_SHARD,multifield_grade)


def publisher_metrics(source):
    assert digest(source) == FILES["metrics.py"]
    names = {"normalize_answer", "f1_score", "qa_f1_score"}
    funcs = [node for node in ast.parse(source.read_bytes()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in funcs} == names
    scope = {"re": re, "string": string, "Counter": Counter}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(source), "exec"), scope)
    return scope["qa_f1_score"], scope["normalize_answer"]


def reserve(work, root, base):
    from prepare_kam_long_sparse import load_locked_tokenizer

    tokenizer, _ = load_locked_tokenizer(root)
    files = [(base/"kam_qasper_sufficiency_nov29_v1"/f"{name}.json", False)
             for name in ("train", "calibration", "test")]
    files.extend((base/"kam_nq_native_wide_nov30_v1"/f"nq-native-{name}.json", True)
                 for name in ("calibration", "test"))
    questions, sources = set(), {}
    for path, natural_questions in files:
        inputs = read(path)
        if natural_questions:
            inputs = [pair[label] for pair in inputs for label in ("supported", "unanswerable")]
        for row in inputs:
            prompt = tokenizer.decode(row["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            tail = prompt.rsplit("\n\nQuestion: ", 1)
            assert len(tail) == 2 and "<|eot_id|>" in tail[1], path.name
            questions.add(canonical_question(tail[1].split("<|eot_id|>", 1)[0]))
        sources[path.parent.name + "/" + path.name] = {"sha256": digest(path), "cases": len(inputs)}
    write_json(work/"reservation.json", {"question_normalization": "casefold-whitespace-v1",
        "sources":sources, "question_sha256":sorted(questions)})


def freeze(work, root, prior, reservations):
    from prepare_kam_long_sparse import load_locked_tokenizer

    assert all(digest(work/name) == value for name, value in FILES.items())
    assert read(work/"dataset2maxlen.json")[DATASET] == CAP
    template = read(work/"dataset2prompt.json")[DATASET]
    _, normalize = publisher_metrics(work/"metrics.py")
    tokens, token_path = load_locked_tokenizer(root)
    reserved = read(reservations)
    assert reserved["question_normalization"] == "casefold-whitespace-v1"
    question_hashes = set(reserved["question_sha256"])
    with ZipFile(work/"data.zip") as source:
        rows = source.read(f"data/{DATASET}.jsonl").splitlines()
    cases, rejected = [], {}
    for line in rows:
        row = json.loads(line)
        assert row["dataset"] == DATASET and row["language"] == "en"
        assert row["context"].strip() and row["input"].strip()
        assert len(row["answers"]) and all(normalize(r) for r in row["answers"])
        # Apply the same registered chat serialization to all three policies.
        prompt = tokens.apply_chat_template([{"role": "user", "content": template.format(**row)}],
                                            add_generation_prompt=True, tokenize=False)
        ids = tokens.encode(prompt, add_special_tokens=False, verbose=False)
        question_hash = canonical_question(row["input"])
        label = row["_id"]
        if question_hash in question_hashes or len(ids)+CAP > 8192 or len(ids) <= 256:
            rejected[label] = {"input_tokens": len(ids), "overlap": question_hash in question_hashes}
            continue
        band = BANDS[int(len(ids)+CAP > 4096)]
        cases.append({"id": label, "question_sha256": question_hash, "document_sha256": stable(row["context"]),
                      "input_sha256": keyed(ids), "answer_sha256": keyed(row["answers"]),
                      "input_tokens": len(ids), "band": band, "ids": ids, "answers": row["answers"]})
    assert len(cases)+len(rejected) == 150 and len({r["id"] for r in cases}) == len(cases)
    batches = []
    for band in BANDS:
        group = sorted((r for r in cases if r["band"] == band), key=lambda r: (r["input_tokens"], r["id"]))
        assert len({r["document_sha256"] for r in group}) >= 15
        batches.extend([r["id"] for r in group[at:at+BATCH]] for at in range(0, len(group), BATCH))
    raw = work/"longbench-inputs.json"
    write_json(raw, cases)
    write_json(work/"longbench-manifest.json", {"protocol": PROTOCOL, "dataset": DATASET, "assets": FILES,
        "tokenizer_sha256": digest(token_path), "adapter_sha256": read(prior)["adapter_sha256"],
        "adapter_lock_sha256": digest(prior), "inputs_sha256": digest(raw), "seeds": SEEDS,
        "policies": POLICIES, "batch_capacity": BATCH, "batches_per_shard": BATCHES_PER_SHARD,
        "reserve_tokens": CAP, "reservations_sha256": digest(reservations), "audit": reserved["sources"],
        "cases": [{k: v for k, v in row.items() if k not in ("ids", "answers")} for row in cases],
        "batches": batches, "rejected": rejected})


def canonical_question(text):
    return stable(" ".join(text.casefold().split()))


def run(work, root, source, checkpoints, seed, shard, pilot=False, *, config=MULTIFIELD):
    import torch

    from diagnose_kam_window_cache import trace
    from eval_kam_qasper_open_answer import BatchAttention, packing, project, width_at
    from eval_kam_qasper_sufficiency import unembed
    from kam_adapter_preservation import load_registered_model
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_pretrained_adapters import mixed_precision
    from kam_ragged_cached_window import RaggedCachedAdapters, StaticRaggedWindowCache
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest = work/f"{config.prefix}-manifest.json"
    spec = read(manifest)
    assert spec["protocol"] == config.protocol and torch.cuda.get_device_name() == DEVICE
    assert spec["assets"] == config.assets and tuple(spec["policies"]) == config.policies
    assert spec["reserve_tokens"] == config.cap and spec["batches_per_shard"] == config.batches_per_shard
    policies = ("flash",) if seed is None else config.policies
    runtime = {Path(name).name: digest(Path(name)) for name in (
        __file__, trace.__code__.co_filename, BatchAttention.build.__func__.__code__.co_filename,
        load_trained.__code__.co_filename, StaticRaggedWindowCache.prepare_capacity.__code__.co_filename)}
    if not pilot:
        gate = read(work/f"{config.prefix}-pilot.json")
        assert gate["manifest_sha256"] == digest(manifest) and gate["runtime"] == runtime
        assert gate["audit"] == {"flash_reference_exact": True, "aligned_positions": True}
    packet = work/f"{config.prefix}-inputs.json"
    assert spec["inputs_sha256"] == digest(packet)
    rows = {r["id"]: r for r in read(packet)}
    public = {r["id"]: r for r in spec["cases"]}
    assert rows.keys() == public.keys()
    first = shard*config.batches_per_shard
    batches = spec["batches"][first:first+config.batches_per_shard]
    if pilot:
        ids = [17, 1425, 198, 35755]*120
        rows = {PILOT_ID+str(i): {"id": PILOT_ID+str(i), "ids": ids[:350+i*17], "answers": ["reference"]}
                for i in range(4)}
        batches = [list(rows)]
    assert batches
    tokenizer, tokenizer_path = load_locked_tokenizer(root)
    assert digest(tokenizer_path) == spec["tokenizer_sha256"]
    measure = config.grade_factory(work)
    results, warmed = [], set()
    audit = None

    with torch.inference_mode(), mixed_precision():
        if seed is None:
            model, _ = load_registered_model(root)
            stack, adapter_sha = None, None
        else:
            _, model, stack, _, fit = load_trained(root, source, checkpoints,
                                                  RUNS.index((seed, "answer_and_abstention")))
            adapter_sha = fit["adapter_sha256"]
            assert adapter_sha == spec["adapter_sha256"][str(seed)]
            stack.context(None, False)
        cache = StaticRaggedWindowCache(model)
        eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1, -1)

        for at, case_ids in enumerate(batches):
            cases = [rows[key] for key in case_ids]
            if not pilot:
                for key, row in zip(case_ids, cases, strict=True):
                    assert public[key]["input_sha256"] == keyed(row["ids"]) and len(row["ids"]) == public[key]["input_tokens"]
                    assert public[key]["answer_sha256"] == keyed(row["answers"])
            lengths = tuple(len(r["ids"]) for r in cases)
            ends = tuple(n+config.cap for n in lengths)
            width = width_at(max(ends))
            size = len(lengths)
            data = torch.tensor([r["ids"]+[0]*(width-n) for r,n in zip(cases,lengths,strict=True)],
                                device="cuda", dtype=torch.long)
            positions = torch.tensor(lengths,device="cuda",dtype=torch.long)
            indices = torch.arange(size,device="cuda")
            keys = packing(width,(0,)*size,lengths)
            sizes = {"protected":0,"tail-8":8,"tail-256":256}
            begins = {mode:tuple(n-sizes[mode] for n in lengths) for mode in policies if mode!="flash"}
            queries = {key:packing(width,starts,lengths) for key, starts in begins.items() if key!="protected"}
            bounds = {key:torch.tensor(list(zip(starts,lengths,strict=True)),device="cuda",dtype=torch.int32)
                      for key, starts in begins.items()}
            plan = BatchAttention(ends,width,keys,queries,bounds)
            adapters = RaggedCachedAdapters(stack,width) if stack is not None else None

            def clear():
                cache.cache.clear()
                if adapters is not None:
                    adapters.cache.clear()

            def step(tokens, ix, position, offset):
                if offset == 0:
                    cache.reset(plan, data.device)
                    if adapters is not None:
                        adapters.reset()
                    return project(model, tokens, ix, position)
                cache.advance(position, tuple(n+offset for n in lengths))
                if adapters is not None:
                    adapters.advance(position, ix)
                hidden = model.model(input_ids=tokens[ix,position][:,None], position_ids=position[:,None],
                                     use_cache=False).last_hidden_state[:,0]
                return unembed(model, hidden)

            seed_offset = SEEDS.index(seed) if seed is not None else 0
            order_offset = (first+at+seed_offset) % len(policies)
            order = policies[order_offset:]+policies[:order_offset]
            payload = {"ids":case_ids,"lengths":lengths,"width":width,"order":order,"modes":{}}
            for mode in order:
                cache.mode = mode
                with cache.installed(), (adapters.installed() if adapters is not None else nullcontext()):
                    if (mode,width,size) not in warmed:
                        logits = step(data, indices, positions-1, 0)
                        assert torch.isfinite(logits).all()
                        clear()
                        warmed.add((mode,width,size))
                    result = trace(step,data,indices,positions,eos,record_history=False,decode_cap=config.cap)
                clear()
                if pilot and mode == "flash":
                    from eval_kam_qasper_open_answer import RaggedAttention

                    ref = RaggedAttention(model)
                    ref.mode = "flash"
                    ref.plan = plan
                    with ref.installed():
                        expected = project(model,data,indices,positions-1)
                    assert torch.equal(result["first_logits"], expected)
                    for policy, starts in begins.items():
                        for begin, stop in zip(starts,lengths,strict=True):
                            assert stop-begin == sizes[policy] and stop+config.cap <= width
                    audit = {"flash_reference_exact":True,"aligned_positions":True}
                out = []
                for row, ids, count in zip(cases,result["ids"].tolist(),result["counts"].tolist(),strict=True):
                    answer = tokenizer.decode(ids[:count],skip_special_tokens=True)
                    out.append({**measure(answer,row["answers"]),"count":count,
                                "empty":not answer.strip(),"output_sha256":keyed(ids[:count])})
                payload["modes"][mode] = {"outcomes":out,**{key:result[key] for key in
                    ("first_seconds","generation_seconds","peak_bytes")}}
            results.append(payload)
    name = f"{config.prefix}-pilot.json" if pilot else f"{config.prefix}-{seed}-{shard}.json"
    write_json(work/name,{"protocol":config.protocol,"seed":seed,"shard":shard,"gpu":DEVICE,"runtime":runtime,
        "versions":{"torch":str(torch.__version__),"cuda":torch.version.cuda},"manifest_sha256":digest(manifest),
        "adapter_sha256":adapter_sha,"audit":audit,"batches":results})


def document_ci(values, documents, rng_seed=733071):
    labels = np.unique(documents)
    rng = np.random.default_rng(rng_seed)
    # Draw documents and keep all questions belonging to each drawn document.
    sizes = np.array([np.sum(documents == label) for label in labels])
    counts = np.array([values[:,documents==label].mean(axis=0).sum() for label in labels])
    draw = rng.integers(len(labels),size=(10000,len(labels)))
    samples = counts[draw].sum(axis=1)/sizes[draw].sum(axis=1)
    return {"mean":float(values.mean()),"ci95_document":np.quantile(samples,(.025,.975)).tolist(),
            "by_seed":values.mean(axis=1).tolist(),"documents":len(labels)}


def summary(work):
    manifest = work/"longbench-manifest.json"
    pilot = work/"longbench-pilot.json"
    spec, gate = read(manifest), read(pilot)
    assert spec["protocol"] == gate["protocol"] == PROTOCOL
    assert gate["audit"] == {"flash_reference_exact":True,"aligned_positions":True}
    by_case = {case["id"]:case for case in spec["cases"]}
    expected = spec["batches"]
    expected_ids = [case for batch in expected for case in batch]
    assert set(expected_ids) == by_case.keys()
    bands = np.array([by_case[key]["band"] for key in expected_ids])
    groups = np.array([by_case[key]["document_sha256"] for key in expected_ids])
    timing_bands = np.array([by_case[batch[0]]["band"] for batch in expected])
    counts, results = {}, {}
    hashes = {manifest.stem:digest(manifest),pilot.stem:digest(pilot)}
    from math import ceil
    for seed in SEEDS:
        batches = []
        for shard in range(ceil(len(expected)/BATCHES_PER_SHARD)):
            path = work/f"longbench-{seed}-{shard}.json"
            receipt = read(path)
            assert (receipt["protocol"],receipt["seed"],receipt["shard"]) == (PROTOCOL,seed,shard)
            assert receipt["manifest_sha256"] == digest(manifest) and receipt["runtime"] == gate["runtime"]
            assert receipt["gpu"] == DEVICE and receipt["versions"] == gate["versions"]
            assert receipt["adapter_sha256"] == spec["adapter_sha256"][str(seed)]
            batches.extend(receipt["batches"])
            hashes[path.stem] = digest(path)
        assert [row["ids"] for row in batches] == expected
        results[seed] = batches
    metrics = ("f1","em","count","empty","cap")
    times = ("first_seconds","generation_seconds","peak_bytes")
    values = {}
    timings = {}
    for mode in POLICIES:
        values[mode] = {metric:np.array([[r["count"]==CAP if metric=="cap" else r[metric] for batch in results[seed]
                            for r in batch["modes"][mode]["outcomes"]] for seed in SEEDS]) for metric in metrics}
        timings[mode] = {metric:np.array([[batch["modes"][mode][metric] for batch in results[seed]]
                                         for seed in SEEDS]) for metric in times}
    for band in ("all", *BANDS):
        use = np.ones(len(bands),dtype=bool) if band == "all" else bands == band
        clk = np.ones(len(timing_bands),dtype=bool) if band=="all" else timing_bands == band
        scores = {mode:{metric:document_ci(values[mode][metric][:,use],groups[use]) for metric in metrics}
                  for mode in POLICIES}
        measures = {mode:{metric:np.quantile(timings[mode][metric][:,clk],(.5,.95)).tolist() for metric in times}
                    for mode in POLICIES}
        delta = values["tail-8"]["f1"][:,use]-values["flash"]["f1"][:,use]
        saving = 1-timings["tail-8"]["first_seconds"][:,clk]/timings["flash"]["first_seconds"][:,clk]
        bootstrap = np.random.default_rng(733077).integers(clk.sum(),size=(10000,clk.sum()))
        counts[band] = {"questions":int(use.sum()),"batches_per_seed":int(clk.sum()),"scores":scores,
            "timing_p50_p95":measures,
            "tail8_minus_flash_f1":document_ci(delta,groups[use]),
            "tail8_prefill_saving":{"median":float(np.median(saving)), "batch_ci95":np.quantile(
                np.median(saving[:,bootstrap],axis=(0,2)),(.025,.975)).tolist()}}
    all_pass = all(counts[band]["tail8_minus_flash_f1"]["ci95_document"][0]>=-.02 for band in ("all",BANDS[1]))
    speed = counts[BANDS[1]]["tail8_prefill_saving"]
    return {"protocol":PROTOCOL,"raw_sha256":hashes,"manifest_sha256":digest(manifest),"gpu":DEVICE,
        "results":counts,"eligible":len(by_case),"exclusions":len(spec["rejected"]),
        "gate":{"f1_noninferiority":all_pass,"long_prefill":speed["median"]>=.05 and speed["batch_ci95"][0]>0}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode",required=True)
    for action, fields in (("reserve",("work","root","base")), ("freeze",("work","root","prior","reservations")),
                           ("run",("work","root","source","checkpoints")),("summary",("work","output"))):
        command = commands.add_parser(action)
        for field in fields:
            command.add_argument(field,type=Path)
        if action=="run":
            command.add_argument("--seed",required=True,type=int,choices=SEEDS)
            command.add_argument("--shard",required=True,type=int)
            command.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    if args.mode == "reserve":
        reserve(args.work,args.root,args.base)
    elif args.mode == "freeze":
        freeze(args.work,args.root,args.prior,args.reservations)
    elif args.mode == "run":
        run(args.work,args.root,args.source,args.checkpoints,args.seed,args.shard,args.pilot)
    else:
        write_json(args.output,summary(args.work))
