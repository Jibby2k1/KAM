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
WIDE_PROTOCOL = "kam-nq-independent-wide-evidence-probe-v1"
VIEWS = ("ids", "removed", "sham")
READERS = ("tail-32", "flash")


def run(work, root, source, checkpoints, seed, expected_device=None):
    import torch

    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens
    from eval_kam_qasper_sufficiency import audit_prompt, projection, state, unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest, fixture = (work/name for name in ("witness-edit-manifest.json","witness-edit-fixture.json"))
    device = GPU if expected_device is None else expected_device
    spec = read(manifest)
    protocol = spec["protocol"]
    wide = protocol == WIDE_PROTOCOL
    head_names = (*SCORES,"full_width_probe") if wide else SCORES
    assert protocol in (PROTOCOL,WIDE_PROTOCOL) and spec["fixture_sha256"] == digest(fixture)
    cases = read(fixture)
    assert len(cases) % BATCH == 0 and torch.cuda.get_device_name() == device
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
        loader = {} if expected_device is None else {"expected_device":device}
        _, model, stack, _, receipt = load_trained(root,source,checkpoints,index,**loader)
        assert receipt["adapter_sha256"] == qasper["adapter_sha256"][str(seed)]
        tokenizer, token_file = load_locked_tokenizer(root)
        assert digest(token_file) == spec["tokenizer_sha256"]
        marker = tokenizer.encode("INSUFFICIENT",add_special_tokens=False)[0]
        transform = projection(model.config.hidden_size)
        weight = torch.tensor([qasper["weights"],pair["weights"]],device="cuda",dtype=torch.float32).T
        bias = torch.tensor([qasper["bias"],pair["bias"]],device="cuda",dtype=torch.float32)
        if wide:
            path = work/"qasper-full-width-lock.json"
            lock = read(path)
            assert digest(path) == spec["qasper_full_width_lock_sha256"]
            assert lock["checkpoint_sha256"] == qasper["adapter_sha256"] and lock["qasper_manifest_sha256"] == qasper["manifest_sha256"]
            assert lock["width"] == model.config.hidden_size and lock["bias"] == 0
            wide_weight = torch.tensor(lock["weights"],device="cuda",dtype=torch.float32)
            locks[path.name] = digest(path)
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
                        scores = [margin,projected[:,0],projected[:,1],margin+blend["probe_weight"]*projected[:,0]]
                        if wide:
                            scores.append(hidden.float() @ wide_weight)
                        values = torch.stack(scores,dim=1)
                        records[mode][view].extend({"id":r["id"], **dict(zip(head_names,s,strict=True))}
                                                   for r,s in zip(current,values.tolist(),strict=True))
    prefix = "nq-wide-edit" if wide else "nq-witness-edit"
    write_json(work/f"{prefix}-{seed}.json",{"protocol":protocol,"seed":seed,"gpu":device,"records":records,"checks":checks,
        "adapter_sha256":receipt["adapter_sha256"],"manifest_sha256":digest(manifest),"source_sha256":digest(Path(__file__)),"locks":locks})


def summarize(work):
    manifest = work/"witness-edit-manifest.json"
    spec = read(manifest)
    protocol = spec["protocol"]
    assert protocol in (PROTOCOL,WIDE_PROTOCOL)
    wide = protocol == WIDE_PROTOCOL
    head_names = (*SCORES,"full_width_probe") if wide else SCORES
    prefix = "nq-wide-edit" if wide else "nq-witness-edit"
    cases = spec["cases"]
    ids = [r["id"] for r in cases]
    docs = np.array([r["title_sha256"] for r in cases])
    assert len(set(docs)) == len(ids)
    files = [work/f"{prefix}-{seed}.json" for seed in SEEDS]
    qasper, _, _ = weights(work)
    locks = {name:digest(work/name) for name in ("qasper-choice.json","objective-choice.json","blend-choice.json")}
    if wide:
        locks["qasper-full-width-lock.json"] = digest(work/"qasper-full-width-lock.json")
        assert locks["qasper-full-width-lock.json"] == spec["qasper_full_width_lock_sha256"]
    records, gpu = [], set()
    for path,seed in zip(files,SEEDS,strict=True):
        packet = read(path)
        assert (packet["protocol"],packet["seed"],packet["manifest_sha256"]) == (protocol,seed,digest(manifest))
        assert packet["adapter_sha256"] == qasper["adapter_sha256"][str(seed)] and packet["locks"] == locks
        gpu.add(packet["gpu"])
        for mode in READERS:
            assert packet["checks"][mode] == {"hidden":BATCH*4096,"logits":BATCH*128256}
            for view in VIEWS:
                assert [r["id"] for r in packet["records"][mode][view]] == ids
        records.append(packet["records"])
    assert len(gpu) == 1

    report, reader_directions = {}, {}
    for mode in READERS:
        score = {name:{view:np.array([[r[name] for r in seed[mode][view]] for seed in records]) for view in VIEWS}
                 for name in head_names}
        assert all(np.isfinite(v).all() for head in score.values() for v in head.values())
        directions = {}
        for name, views in score.items():
            differences = {f"{a}_minus_{b}":views[a]-views[b] for a,b in (("removed","sham"),("removed","ids"),("sham","ids"))}
            deltas = differences["removed_minus_sham"]
            directions[name] = (deltas>0) + .5*(deltas==0)
            report.setdefault(mode,{})[name] = {"removed_above_sham":article_ci(directions[name],docs),
                                                "score_change_median":{key:float(np.median(v)) for key,v in differences.items()}}
        report[mode]["paired_only_minus_margin"] = article_ci(directions["paired_only"]-directions["original_margin"],docs)
        if wide:
            for name in ("paired_only","original_margin"):
                delta = directions["full_width_probe"]-directions[name]
                report[mode][f"full_width_minus_{name}"] = article_ci(delta,docs) | {"gain_by_seed":delta.mean(axis=1).tolist()}
        reader_directions[mode] = directions
    shapes = [sum(r["removed"][1]-r["removed"][0] for r in row["edit_ranges"]) for row in cases]
    summary = {"protocol":protocol,"gpu":next(iter(gpu)),"manifest_sha256":digest(manifest),"raw_sha256":{p.stem:digest(p) for p in files},
            "documents":len(docs),"edited_tokens_median":float(np.median(shapes)),"readers":report,
            "exploratory_flash_minus_tail_direction":{name:article_ci(
                reader_directions["flash"][name]-reader_directions["tail-32"][name],docs) for name in head_names}}
    if wide:
        head = report["tail-32"]
        own = head["full_width_probe"]["removed_above_sham"]
        delta = head["full_width_minus_paired_only"]
        summary["locked_width_decisions"] = {
            "evidence_sensitivity": own["article_mean"] >= .60 and own["article_bootstrap95_given_seeds"][0] > .50,
            "higher_direction_than_32_projection": delta["article_mean"] >= .05
            and delta["article_bootstrap95_given_seeds"][0] > 0 and sum(x>0 for x in delta["gain_by_seed"]) >= 2,
            "higher_direction_than_original_margin": head["full_width_minus_original_margin"]["article_bootstrap95_given_seeds"][0] > 0}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    live = commands.add_parser("run")
    for name in ("work","root","source","checkpoints"):
        live.add_argument(name,type=Path)
    live.add_argument("seed",type=int,choices=SEEDS)
    live.add_argument("--device")
    replay = commands.add_parser("summary")
    replay.add_argument("work",type=Path)
    replay.add_argument("output",type=Path)
    a = parser.parse_args()
    if a.action == "run":
        run(a.work,a.root,a.source,a.checkpoints,a.seed,a.device)
    else:
        write_json(a.output,summarize(a.work))
