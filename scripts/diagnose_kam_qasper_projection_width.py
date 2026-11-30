#!/usr/bin/env python3
"""Audit the width of a folded pair-only evidence probe on development data."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from audit_kam_natural_data import digest
from eval_kam_squad_answerability_transfer import article_ci
from fit_kam_qasper_sufficiency import RIDGE
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, MAX_SHARD, SEEDS, keyed, read


PROTOCOL = "kam-qasper-development-projection-width-v1"
WIDTHS = (32,128,512,4096)
EXTENSION_SEED = 731319
PHASES = ("train","calibration")
VIEWS = ("removed","sham")


def run(work, qasper, root, source, checkpoints, seed):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens
    from eval_kam_qasper_sufficiency import audit_prompt, projection, state
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU

    manifest = qasper/"manifest.json"
    spec = read(manifest)
    params = read(qasper/"choice.json")
    assert params["manifest_sha256"] == digest(manifest) and torch.cuda.get_device_name() == GPU
    _, model, stack, _, run_receipt = load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")))
    assert params["adapter_sha256"][str(seed)] == run_receipt["adapter_sha256"]
    hidden = model.config.hidden_size
    assert hidden == WIDTHS[-1]
    arrays, audits = {}, {}
    stack.context(None,False)
    attention = RaggedAttention(model)
    attention.mode = "tail-32"
    with torch.inference_mode(), attention.installed():
        base_projection = projection(hidden)

        def observe(rows, view, check=False):
            result, reference = [], []
            for start in range(0,len(rows),BATCH):
                chunk = rows[start:start+BATCH]
                group = chunk + chunk[-1:]*(BATCH-len(chunk))
                raw = [{"ids":r["ids"] if view == "intact" else r["views"][view]} for r in group]
                data, indices, cursor, lengths = batch_tokens(attention,raw)
                if check and start == 0:
                    audits[phase] = audit_prompt(model,data,indices,cursor,lengths,base_projection)
                values = state(model,data,indices,cursor-1).float()[:len(chunk)]
                reference.append((values @ base_projection).cpu().numpy())
                result.append(values.cpu().numpy())
            return result, reference

        for phase in PHASES:
            raw = qasper/f"{phase}.json"
            rows = read(raw)
            assert digest(raw) == spec["files_sha256"][phase]
            assert [r["question_id"] for r in rows] == [r["question_id"] for r in spec["cases"][phase]]
            batches, refs = {k: [] for k in (*VIEWS,"intact")}, {k: [] for k in (*VIEWS,"intact")}
            for start in range(0,len(rows),MAX_SHARD):
                shard = rows[start:start+MAX_SHARD]
                eligible = [r for r in shard if "views" in r]
                for r in eligible:
                    assert all(keyed(r["views"][k]) == r["views_sha256"][k] for k in VIEWS)
                for k in (*VIEWS,"intact"):
                    if k == "intact" and phase != "train":
                        continue
                    values, reference = observe(shard if k == "intact" else eligible,k,
                                                check=start == 0 and k == "removed")
                    batches[k].extend(values)
                    refs[k].extend(reference)
            arrays.update({f"{phase}_{k}":np.concatenate(v) for k,v in batches.items() if v})
            arrays.update({f"{phase}_{k}_32":np.concatenate(v) for k,v in refs.items() if v})
    path = work/f"projection-hidden-{seed}.npz"
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as f:
        np.savez_compressed(f,**arrays)
    pending.replace(path)
    write_json(work/f"projection-hidden-{seed}.json",{"protocol":PROTOCOL,"seed":seed,"gpu":GPU,
        "manifest_sha256":digest(manifest),"captures_sha256":digest(path),"adapter_sha256":run_receipt["adapter_sha256"],
        "audits":audits,"record_counts":{k:list(v.shape) for k,v in arrays.items()}})


def projection_fit(matrix):
    def objective(w):
        logits = matrix @ w
        loss = np.logaddexp(0,-logits).mean() + .5*RIDGE*(w @ w)
        gradient = -(expit(-logits) @ matrix)/len(matrix) + RIDGE*w
        return loss,gradient
    result = minimize(objective,np.zeros(matrix.shape[1]),method="L-BFGS-B",jac=True,
                      options={"gtol":1e-10,"ftol":1e-15,"maxiter":500})
    residual = float(np.linalg.norm(result.jac))
    assert result.success and residual < 1e-7
    return result.x,residual


def summarize(work, qasper, export=None):
    manifest = qasper/"manifest.json"
    spec = read(manifest)
    keys = read(qasper/"choice.json")
    receipts, packets, reference_error = {}, [], []
    for seed in SEEDS:
        path = work/f"projection-hidden-{seed}.json"
        capture = path.with_suffix(".npz")
        note = read(path)
        assert (note["protocol"],note["seed"],note["manifest_sha256"]) == (PROTOCOL,seed,digest(manifest))
        assert note["adapter_sha256"] == keys["adapter_sha256"][str(seed)] and note["captures_sha256"] == digest(capture)
        assert note["audits"] == {phase:{"hidden":BATCH*4096,"logits":BATCH*128256} for phase in PHASES}
        receipts[path.stem] = digest(path)
        with np.load(capture,allow_pickle=False) as data:
            packet = dict(data)
        old = [read(qasper/f"train-{seed}-{i:02d}.json") for i in range((len(spec["cases"]["train"])+MAX_SHARD-1)//MAX_SHARD)]
        expected = {f"train_{view}_32": np.array([r[view] for group in old for r in group["edited"]]) for view in VIEWS}
        expected["train_intact_32"] = np.array([r["features"] for group in old for r in group["records"]])
        error = max(float(np.max(np.abs(packet[k]-values))) for k,values in expected.items())
        assert error <= 2e-5, (seed, error)
        reference_error.append(error)
        packets.append(packet)
    joint = {k:np.stack([p[k] for p in packets]).astype(np.float64) for k in packets[0]}
    hidden = WIDTHS[-1]
    signs = np.random.default_rng(EXTENSION_SEED).integers(0,2,(hidden,WIDTHS[-2]-32),dtype=np.int8)
    extension = (2*signs.astype(np.float64)-1)/np.sqrt(hidden)
    titles = np.array([r["title_sha256"] for r in spec["cases"]["calibration"] if "views_sha256" in r])
    correct, rows, full_weight = {}, {}, None
    for size in WIDTHS:
        projected = {}
        for k, original in joint.items():
            if k.endswith("_32"):
                continue
            projected[k] = original if size == hidden else np.concatenate((joint[k+"_32"],original @ extension[:,:size-32]),axis=-1)
        scale = np.maximum(projected["train_intact"].reshape(-1,size).std(axis=0),.1)
        norm = np.sqrt(32/size)/scale
        dev = ((projected["train_removed"]-projected["train_sham"])*norm).reshape(-1,size)
        val = (projected["calibration_removed"]-projected["calibration_sham"])*norm
        w, res = projection_fit(dev)
        target = val @ w
        if size == hidden:
            full_weight = (norm*w).astype(np.float32)
            difference = joint["calibration_removed"]-joint["calibration_sham"]
            assert np.array_equal(np.sign(target),np.sign(difference @ full_weight))
        assert len(titles) == target.shape[1]
        correct[size] = (target>0)+.5*(target==0)
        rows[size] = {"calibration_direction":article_ci(correct[size],titles),
            "train_pair_rms_norm":float(np.sqrt(np.mean(np.sum(dev*dev,axis=-1)))), "fit_gradient_l2":res,
            "readout_weight_l2":float(np.linalg.norm(w))}
    comparisons = {}
    for size in WIDTHS[1:]:
        delta = correct[size]-correct[32]
        comparisons[size] = article_ci(delta,titles) | {"gain_by_seed":delta.mean(axis=1).tolist()}
    candidates = [d for d in WIDTHS[1:] if comparisons[d]["pair_mean"] >= .05
                  and comparisons[d]["article_bootstrap95_given_seeds"][0] > 0
                  and sum(x > 0 for x in comparisons[d]["gain_by_seed"]) >= 2]
    if export is not None:
        assert candidates == [hidden] and full_weight is not None
        write_json(export,{"protocol":PROTOCOL,"locked_at":datetime.now().astimezone().isoformat(timespec="seconds"),
            "fitted_on":"QASPER train paired edits", "selected_on":"QASPER calibration paired edits", "width":hidden,
            "weights":full_weight.tolist(),"bias":0.,"source_capture_receipt_sha256":receipts,"qasper_manifest_sha256":digest(manifest),
            "checkpoint_sha256":keys["adapter_sha256"],"calibration_delta_vs_32":comparisons[hidden]})
    return {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"raw_sha256":receipts,
            "fit_pairs":joint["train_removed"].shape[1],"calibration_pairs":len(titles),
            "objectives":rows,"candidate_deltas_vs_32":comparisons,"passed_widths":candidates,
            "max_reference_32_coordinate_error":max(reference_error)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action",required=True)
    for method,fields in (("run",("work","qasper","root","source","checkpoints")), ("summary",("work","qasper","output"))):
        c = commands.add_parser(method)
        for field in fields:
            c.add_argument(field,type=Path)
        if method == "run":
            c.add_argument("seed",type=int,choices=SEEDS)
        else:
            c.add_argument("--export",type=Path)
    a = p.parse_args()
    if a.action == "run":
        run(a.work,a.qasper,a.root,a.source,a.checkpoints,a.seed)
    else:
        write_json(a.output,summarize(a.work,a.qasper,a.export))
