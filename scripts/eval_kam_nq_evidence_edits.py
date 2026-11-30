#!/usr/bin/env python3
"""Compare frozen evidence scores on real-document witness and sham edits."""

import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_squad_answerability_transfer import SCORES, article_ci, weights
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, keyed, read


PROTOCOL = "kam-nq-full-context-evidence-edits-v1"
VIEWS = ("ids", "removed", "sham")
READERS = ("tail-32", "flash")


def run(work, root, source, checkpoints, seed):
    import torch

    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens
    from eval_kam_qasper_sufficiency import audit_prompt, projection, state, unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest, fixture = (work/name for name in ("witness-edit-manifest.json","witness-edit-fixture.json"))
    spec = read(manifest)
    assert spec["protocol"] == PROTOCOL and spec["fixture_sha256"] == digest(fixture)
    cases = read(fixture)
    assert len(cases) % BATCH == 0 and torch.cuda.get_device_name() == GPU
    for expected, case in zip(spec["cases"],cases,strict=True):
        assert expected == {k:v for k,v in case.items() if k != "views"}
        assert case["input_sha256"] == case["views_sha256"]["ids"]
        for label in VIEWS:
            assert keyed(case["views"][label]) == case["views_sha256"][label]
            assert len(case["views"][label]) == case["input_tokens"]
        for label in VIEWS[1:]:
            intact = case["views"]["ids"]
            restored = intact.copy()
            for record in case["edit_ranges"]:
                low, high = record[label]
                start, stop = record["donor"]
                assert high-low == stop-start
                restored[low:high] = intact[start:stop]
            assert restored == case["views"][label]

    qasper, pair, blend = weights(work)
    locks = {name:digest(work/name) for name in ("qasper-choice.json","objective-choice.json","blend-choice.json")}
    with torch.inference_mode():
        index = RUNS.index((seed,"answer_and_abstention"))
        _, model, stack, _, receipt = load_trained(root,source,checkpoints,index)
        assert receipt["adapter_sha256"] == qasper["adapter_sha256"][str(seed)]
        tokenizer, token_file = load_locked_tokenizer(root)
        assert digest(token_file) == spec["tokenizer_sha256"]
        marker = tokenizer.encode("INSUFFICIENT",add_special_tokens=False)[0]
        transform = projection(model.config.hidden_size)
        weight = torch.tensor([qasper["weights"],pair["weights"]],device="cuda",dtype=torch.float32).T
        bias = torch.tensor([qasper["bias"],pair["bias"]],device="cuda",dtype=torch.float32)
        stack.context(None,False)
        attention = RaggedAttention(model)
        checks, records = {}, {mode:{view:[] for view in VIEWS} for mode in READERS}
        with attention.installed():
            for at in range(0,len(cases),BATCH):
                current = cases[at:at+BATCH]
                for mode in READERS:
                    attention.mode = mode
                    for view in VIEWS:
                        data, rows, cursor, lengths = batch_tokens(attention,[{"ids":r["views"][view]} for r in current])
                        if at == 0 and view == "ids":
                            checks[mode] = audit_prompt(model,data,rows,cursor,lengths,transform)
                        hidden = state(model,data,rows,cursor-1)
                        margin = canonical_margin(unembed(model,hidden),marker)
                        projected = (hidden.float() @ transform) @ weight + bias
                        values = torch.stack((margin,projected[:,0],projected[:,1],margin+blend["probe_weight"]*projected[:,0]),dim=1)
                        records[mode][view].extend({"id":r["id"], **dict(zip(SCORES,s,strict=True))}
                                                   for r,s in zip(current,values.tolist(),strict=True))
    write_json(work/f"nq-witness-edit-{seed}.json",{"protocol":PROTOCOL,"seed":seed,"gpu":GPU,"records":records,"checks":checks,
        "adapter_sha256":receipt["adapter_sha256"],"manifest_sha256":digest(manifest),"source_sha256":digest(Path(__file__)),"locks":locks})


def summarize(work):
    manifest = work/"witness-edit-manifest.json"
    cases = read(manifest)["cases"]
    ids = [r["id"] for r in cases]
    docs = np.array([r["title_sha256"] for r in cases])
    assert len(set(docs)) == len(ids)
    files = [work/f"nq-witness-edit-{seed}.json" for seed in SEEDS]
    qasper, _, _ = weights(work)
    locks = {name:digest(work/name) for name in ("qasper-choice.json","objective-choice.json","blend-choice.json")}
    records = []
    for path,seed in zip(files,SEEDS,strict=True):
        packet = read(path)
        assert (packet["protocol"],packet["seed"],packet["manifest_sha256"]) == (PROTOCOL,seed,digest(manifest))
        assert packet["adapter_sha256"] == qasper["adapter_sha256"][str(seed)] and packet["locks"] == locks
        for mode in READERS:
            assert packet["checks"][mode] == {"hidden":BATCH*4096,"logits":BATCH*128256}
            for view in VIEWS:
                assert [r["id"] for r in packet["records"][mode][view]] == ids
        records.append(packet["records"])

    report, reader_directions = {}, {}
    for mode in READERS:
        score = {name:{view:np.array([[r[name] for r in seed[mode][view]] for seed in records]) for view in VIEWS}
                 for name in SCORES}
        assert all(np.isfinite(v).all() for head in score.values() for v in head.values())
        directions = {}
        for name, views in score.items():
            differences = {f"{a}_minus_{b}":views[a]-views[b] for a,b in (("removed","sham"),("removed","ids"),("sham","ids"))}
            deltas = differences["removed_minus_sham"]
            directions[name] = (deltas>0) + .5*(deltas==0)
            report.setdefault(mode,{})[name] = {"removed_above_sham":article_ci(directions[name],docs),
                                                "score_change_median":{key:float(np.median(v)) for key,v in differences.items()}}
        report[mode]["paired_only_minus_margin"] = article_ci(directions["paired_only"]-directions["original_margin"],docs)
        reader_directions[mode] = directions
    shapes = [sum(r["removed"][1]-r["removed"][0] for r in row["edit_ranges"]) for row in cases]
    return {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"raw_sha256":{p.stem:digest(p) for p in files},
            "documents":len(docs),"edited_tokens_median":float(np.median(shapes)),"readers":report,
            "exploratory_flash_minus_tail_direction":{name:article_ci(
                reader_directions["flash"][name]-reader_directions["tail-32"][name],docs) for name in SCORES}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    live = commands.add_parser("run")
    for name in ("work","root","source","checkpoints"):
        live.add_argument(name,type=Path)
    live.add_argument("seed",type=int,choices=SEEDS)
    replay = commands.add_parser("summary")
    replay.add_argument("work",type=Path)
    replay.add_argument("output",type=Path)
    a = parser.parse_args()
    if a.action == "run":
        run(a.work,a.root,a.source,a.checkpoints,a.seed)
    else:
        write_json(a.output,summarize(a.work))
