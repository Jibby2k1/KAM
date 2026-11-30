#!/usr/bin/env python3
"""Audit question-only behavior and fixed margin subtraction on Natural Questions."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from audit_kam_qasper_open_answer import normalize, prompt
from eval_kam_squad_answerability_transfer import LABELS, article_ci, load_outcomes, weights
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, keyed, read


PROTOCOL = "kam-nq-question-only-prior-v1"
WIDTH = 256
PHASES = ("calibration", "test")


def freeze(paths, model, cal_manifest, test_manifest, out):
    import pyarrow.parquet as pq

    from prepare_kam_long_sparse import load_locked_tokenizer

    panels = {k:read(p) for k,p in zip(PHASES,(cal_manifest,test_manifest),strict=True)}
    cal, test = (panels[k] for k in PHASES)
    assert cal["reserved_test_manifest_sha256"] == digest(test_manifest)
    ordered = {name:[pair[label] for pair in panel["pairs"] for label in LABELS] for name,panel in panels.items()}
    targets = {r["id"]:r["question_sha256"] for rows in ordered.values() for r in rows}
    assert len(targets) == sum(map(len,ordered.values())) == len(set(targets.values()))
    tokenizer, lock = load_locked_tokenizer(model)
    assert digest(lock) == test["sha256"]["tokenizer"]
    questions = {}
    for path in paths:
        assert digest(path) == test["sources"][path.name]["sha256"]
        for rows in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["id","question.text"]):
            for row in rows.to_pylist():
                id_, question = row["id"], row["question"]["text"]
                if id_ in targets:
                    assert stable(normalize(question)) == targets[id_]
                    questions[id_] = prompt(tokenizer,"",question)
    assert questions.keys() == targets.keys()
    fixture = {}
    for name,panel in ordered.items():
        ids = [r["id"] for r in panel]
        tokenized = tokenizer([questions[k] for k in ids], add_special_tokens=False)["input_ids"]
        fixture[name] = [{"id":k,"ids":t,"token_sha256":keyed(t)} for k,t in zip(ids,tokenized,strict=True)]
        assert all(0 < len(r["ids"]) < WIDTH for r in fixture[name])
    raw = out/"question-prior-fixture.json"
    write_json(raw,fixture)
    spec = {"protocol":PROTOCOL,"width":WIDTH,"fixture_sha256":digest(raw),"tokenizer_sha256":digest(lock),
            "manifest_sha256":{k:digest(p) for k,p in zip(PHASES,(cal_manifest,test_manifest),strict=True)},
            "panels":{name:[{"id":r["id"],"token_sha256":r["token_sha256"],"input_tokens":len(r["ids"])} for r in rows]
                      for name,rows in fixture.items()}}
    write_json(out/"question-prior-manifest.json",spec)


def run(work, root, source, checkpoints, seed):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_sufficiency import audit_prompt, projection, state, unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest, raw = (work/name for name in ("question-prior-manifest.json","question-prior-fixture.json"))
    spec, fixture = read(manifest), read(raw)
    assert spec["protocol"] == PROTOCOL and spec["fixture_sha256"] == digest(raw)
    assert torch.cuda.get_device_name() == GPU
    qasper, _, _ = weights(work)
    index = RUNS.index((seed,"answer_and_abstention"))
    _, model, stack, _, receipt = load_trained(root,source,checkpoints,index)
    assert receipt["adapter_sha256"] == qasper["adapter_sha256"][str(seed)]
    tokenizer, token_path = load_locked_tokenizer(root)
    assert digest(token_path) == spec["tokenizer_sha256"]
    marker = tokenizer.encode("INSUFFICIENT",add_special_tokens=False)[0]
    stack.context(None,False)
    indices = torch.arange(BATCH,device="cuda")
    timings, scores, checks = {}, {}, {}
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        transform = projection(model.config.hidden_size)
        for name in PHASES:
            rows = fixture[name]
            assert len(rows) % BATCH == 0
            expected = [{"id":r["id"],"token_sha256":keyed(r["ids"]),"input_tokens":len(r["ids"])} for r in rows]
            assert spec["panels"][name] == expected
            timings[name], scores[name] = [], []
            for i in range(0,len(rows),BATCH):
                batch = rows[i:i+BATCH]
                lengths = tuple(len(row["ids"]) for row in batch)
                data = torch.tensor([r["ids"]+[0]*(WIDTH-n) for r,n in zip(batch,lengths,strict=True)],device="cuda")
                cursor = torch.tensor(lengths,device="cuda")
                if i == 0:
                    checks[name] = audit_prompt(model,data,indices,cursor,lengths,transform)
                torch.cuda.synchronize()
                before = perf_counter()
                marker_margin = canonical_margin(unembed(model,state(model,data,indices,cursor-1)),marker)
                torch.cuda.synchronize()
                timings[name].append(perf_counter()-before)
                scores[name].extend({"id":r["id"],"margin":value} for r,value in zip(batch,marker_margin.tolist(),strict=True))
    write_json(work/f"question-prior-{seed}.json",{"protocol":PROTOCOL,"seed":seed,"gpu":GPU,"scores":scores,
       "first_seconds":timings,"checks":checks,"adapter_sha256":receipt["adapter_sha256"],"manifest_sha256":digest(manifest)})


def summarize(work, calibration, test):
    manifest = work/"question-prior-manifest.json"
    spec = read(manifest)
    control, _, _ = weights(work)
    packets, hashes = [], {}
    for seed in SEEDS:
        path = work/f"question-prior-{seed}.json"
        receipt = read(path)
        assert (receipt["protocol"],receipt["seed"],receipt["manifest_sha256"]) == (PROTOCOL,seed,digest(manifest))
        assert receipt["adapter_sha256"] == control["adapter_sha256"][str(seed)]
        packets.append(receipt)
        hashes[path.stem] = digest(path)
    report = {}
    for name, root in zip(PHASES,(calibration,test),strict=True):
        panel, full, _, raw = load_outcomes(root,"nq")
        ids = [r["id"] for r in spec["panels"][name]]
        assert spec["manifest_sha256"][name] == digest(root/"nq-transfer-manifest.json")
        assert all(row["checks"][name] == {"hidden":BATCH*4096,"logits":BATCH*128256} for row in packets)
        assert all([r["id"] for r in row["scores"][name]] == ids for row in packets)
        assert all([r["id"] for r in seed] == ids for seed in full)
        question = np.array([[r["margin"] for r in x["scores"][name]] for x in packets])
        baseline = np.array([[r["original_margin"] for r in seed] for seed in full])
        corrected = baseline-question
        titles = np.array([r["supported"]["title_sha256"] for r in panel["pairs"]])
        directions = {}
        for k, score in (("ordinary_margin",baseline),("question_only",question),("context_increment",corrected)):
            assert np.isfinite(score).all()
            gaps = score[:,1::2]-score[:,::2]
            directions[k] = (gaps>0)+.5*(gaps==0)
        times = [x for row in packets for x in row["first_seconds"][name]]
        report[name] = {"directions":{k:article_ci(v,titles) for k,v in directions.items()},
                        "context_increment_minus_ordinary":article_ci(directions["context_increment"]-directions["ordinary_margin"],titles),
                        "question_only_seconds":dict(zip(("p50","p95"),np.quantile(times,(.5,.95)).tolist(),strict=True))}
        for k,v in raw.items():
            hashes[f"{name}-{k}"] = v
    # The transfer receipts remain in their respective signed archives.
    return {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),
            "raw_sha256":{k:v for k,v in hashes.items() if k.startswith("question-prior-")},
            "comparison_receipt_sha256":{k:v for k,v in hashes.items() if not k.startswith("question-prior-")},**report}


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    actions = c.add_subparsers(dest="action",required=True)
    f = actions.add_parser("freeze")
    for key in ("path","model","calibration","test","output"):
        f.add_argument(key,type=Path)
    f.add_argument("--additional-file",action="append",type=Path,default=[])
    r = actions.add_parser("run")
    for key in ("work","root","source","checkpoints"):
        r.add_argument(key,type=Path)
    r.add_argument("seed",type=int,choices=SEEDS)
    summary = actions.add_parser("summary")
    for key in ("work","calibration","test","output"):
        summary.add_argument(key,type=Path)
    a = c.parse_args()
    if a.action == "freeze":
        freeze([a.path,*a.additional_file],a.model,a.calibration,a.test,a.output)
    elif a.action == "run":
        run(a.work,a.root,a.source,a.checkpoints,a.seed)
    else:
        write_json(a.output,summarize(a.work,a.calibration,a.test))
