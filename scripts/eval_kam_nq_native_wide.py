#!/usr/bin/env python3
"""Calibrate the locked full-width probe on frozen native Natural Questions pairs."""

import argparse
from datetime import datetime
from pathlib import Path
from types import ModuleType

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_squad_answerability_transfer import GRADER_SHA, LABELS, reader_metrics, weights
from fit_kam_qasper_sufficiency import MAX_CAL_LOSS, SEED_CAL_LOSS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, keyed, read
from summarize_kam_qasper_abstention import best, override, sweep


PROTOCOL = "kam-nq-native-wide-abstention-v1"
PANEL = "kam-nq-native-abstention-later-capacity-v1"
SCORES = ("original_margin", "paired_only", "full_width_probe")
BANDS = ((256,2048),(2048,4096),(4096,8128))
SHARD_PAIRS = 10
LOCK_FILES = ("qasper-choice.json", "objective-choice.json", "blend-choice.json", "qasper-full-width-lock.json",
              "qasper-sufficiency-manifest.json")


def phase_manifest(work, phase):
    return work/f"nq-native-{phase}-manifest.json"


def sha_locks(work):
    return {name:digest(work/name) for name in LOCK_FILES}


def load_panel(work, phase):
    path = phase_manifest(work, phase)
    spec = read(path)
    assert (spec["protocol"],spec["split"]) == (PANEL,phase)
    assert spec["allocation"] == ([32,20,48] if phase == "calibration" else [32,16,48])
    assert len(spec["pairs"]) == sum(spec["allocation"])
    for band,(low,high) in enumerate(BANDS):
        pairs = [p for p in spec["pairs"] if low < p["supported"]["input_tokens"] <= high]
        assert len(pairs) == spec["allocation"][band]
        assert all(low < p["unanswerable"]["input_tokens"] <= high and abs(p["length_difference"]) <= 32
                   and p["length_difference"] == p["unanswerable"]["input_tokens"]-p["supported"]["input_tokens"]
                   for p in pairs)
        assert sum(p["length_difference"]>0 for p in pairs) == sum(p["length_difference"]<0 for p in pairs)
    return spec


def run(work, root, source, checkpoints, phase, seed, shard, device=None):
    import torch

    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, generate
    from eval_kam_qasper_sufficiency import audit_prompt, projection, state, unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    path = phase_manifest(work, phase)
    raw = work/f"nq-native-{phase}.json"
    spec = load_panel(work, phase)
    assert digest(raw) == spec["raw_sha256"]
    choice = work/"native-choice.json"
    frozen = None
    device = GPU if device is None else device
    assert torch.cuda.get_device_name() == device
    if phase == "test":
        frozen = read(choice)
        assert frozen["protocol"] == PROTOCOL and frozen["test_absent_at_lock"]
        assert frozen["test_manifest_sha256"] == digest(path)
        assert frozen["score_locks_sha256"] == sha_locks(work) and frozen["device"] == device
    pairs = read(raw)
    assert len(pairs) == len(spec["pairs"])
    start = shard*SHARD_PAIRS
    end = start+SHARD_PAIRS
    ordered = []
    for actual, expected in zip(pairs[start:end],spec["pairs"][start:end],strict=True):
        assert expected["length_difference"] == actual["length_difference"]
        for label in LABELS:
            row = actual[label]
            assert expected[label] == {k:row[k] for k in expected[label]}
            assert len(row["ids"]) == row["input_tokens"] and keyed(row["ids"]) == row["input_sha256"]
            assert bool(row["answers"]) == (label == "supported")
            ordered.append(row)
    assert ordered and len(ordered) % BATCH == 0
    grader = work/"evaluate-v2.0.py"
    assert digest(grader) == GRADER_SHA
    official = ModuleType("publisher_squad_v2")
    exec(compile(grader.read_bytes(), "evaluate-v2.0.py", "exec"), official.__dict__)
    qasper, paired, _ = weights(work)
    full = read(work/"qasper-full-width-lock.json")
    assert full["checkpoint_sha256"] == qasper["adapter_sha256"]
    assert full["qasper_manifest_sha256"] == qasper["manifest_sha256"] == digest(work/"qasper-sufficiency-manifest.json")

    with torch.inference_mode():
        loader = {} if device == GPU else {"expected_device":device}
        _, model, stack, _, receipt = load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")),**loader)
        assert receipt["adapter_sha256"] == qasper["adapter_sha256"][str(seed)]
        tokenizer, token_path = load_locked_tokenizer(root)
        assert digest(token_path) == read(work/"qasper-sufficiency-manifest.json")["source_inputs"]["tokenizer_sha256"]
        marker = tokenizer.encode("INSUFFICIENT",add_special_tokens=False)[0]
        eos = torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
        transform = projection(model.config.hidden_size)
        projected = torch.tensor(paired["weights"],device="cuda",dtype=torch.float32)
        full_weight = torch.tensor(full["weights"],device="cuda",dtype=torch.float32)
        assert full["width"] == model.config.hidden_size == len(full_weight) and full["bias"] == 0
        never = torch.zeros(BATCH,dtype=torch.bool,device="cuda")
        reader = RaggedAttention(model)
        reader.mode = "tail-32"
        stack.context(None,False)
        records = []
        with reader.installed():
            for at in range(0,len(ordered),BATCH):
                current = ordered[at:at+BATCH]
                data, indices, cursor, lengths = batch_tokens(reader,current)
                if at == 0:
                    causal = audit_prompt(model,data,indices,cursor,lengths,transform)
                captured = []

                def observe(m, data, indices, positions):
                    hidden = state(m,data,indices,positions)
                    logits = unembed(m,hidden)
                    rows = hidden.float()
                    scores = (canonical_margin(logits,marker),
                              (rows @ transform) @ projected + paired["bias"],rows @ full_weight)
                    captured.append(torch.stack(scores,dim=1))
                    return logits, never

                seq, lens, _, _ = generate(model,data,indices,cursor,eos,first_decision=observe)
                for case, ids, n, scores in zip(current,seq,lens,captured[0].tolist(),strict=True):
                    metrics = reader_metrics(official,tokenizer.decode(ids[:n],skip_special_tokens=True),case["answers"])
                    records.append({"id":case["id"],**metrics,**dict(zip(SCORES,scores,strict=True))})
    write_json(work/f"native-{phase}-{seed}-{shard}.json",{"protocol":PROTOCOL,"phase":phase,"seed":seed,"shard":shard,
        "device":device,"decoder":"tail-32","adapter_sha256":receipt["adapter_sha256"],"manifest_sha256":digest(path),
        "source_sha256":digest(Path(__file__)),"choice_sha256":digest(choice) if frozen is not None else None,
        "score_locks_sha256":sha_locks(work),"causal":causal,"records":records})


def collect(work, phase, choice=None):
    spec = load_panel(work,phase)
    path = phase_manifest(work,phase)
    qasper = read(work/"qasper-choice.json")
    docs, hashes, devices = [], {}, set()
    score_locks = sha_locks(work)
    for seed in SEEDS:
        rows = []
        for shard,start in enumerate(range(0,len(spec["pairs"]),SHARD_PAIRS)):
            file = work/f"native-{phase}-{seed}-{shard}.json"
            packet = read(file)
            assert (packet["protocol"],packet["phase"],packet["seed"],packet["shard"]) == (PROTOCOL,phase,seed,shard)
            assert packet["manifest_sha256"] == digest(path) and packet["adapter_sha256"] == qasper["adapter_sha256"][str(seed)]
            assert packet["choice_sha256"] == (digest(choice) if choice is not None else None)
            assert packet["score_locks_sha256"] == score_locks and packet["source_sha256"] == digest(Path(__file__))
            assert packet["causal"] == {"hidden":BATCH*4096,"logits":BATCH*128256}
            expected = [p[label]["id"] for p in spec["pairs"][start:start+SHARD_PAIRS] for label in LABELS]
            assert [r["id"] for r in packet["records"]] == expected
            rows.extend(packet["records"])
            hashes[file.stem] = digest(file)
            devices.add(packet["device"])
        docs.append(rows)
    assert len(devices) == 1
    values = {k:np.array([[r[k] for r in row] for row in docs]) for k in ("f1","em","abstained",*SCORES)}
    assert all(np.isfinite(a).all() for a in values.values())
    return spec, values, hashes, next(iter(devices))


def lock(work, output):
    cal, values, hashes, device = collect(work,"calibration")
    test = load_panel(work,"test")
    assert not (work/"nq-native-test.json").exists() and not list(work.glob("native-test-[0-9]*.json"))
    for field in ("id","title_sha256","question_sha256","input_sha256"):
        groups = [{p[label][field] for p in part["pairs"] for label in LABELS} for part in (cal,test)]
        assert len(groups[0]) == 200 and len(groups[1]) == 192 and groups[0].isdisjoint(groups[1]),field
    native = np.arange(values["f1"].shape[1]) % 2 == 1
    base = {"answer_f1":values["f1"],"abstained":values["abstained"]}
    choices = {name:best(sweep(base,values[name],native),MAX_CAL_LOSS,SEED_CAL_LOSS) for name in SCORES}
    write_json(output,{"protocol":PROTOCOL,"locked_at":datetime.now().astimezone().isoformat(timespec="seconds"),
        "calibration_manifest_sha256":digest(phase_manifest(work,"calibration")),
        "test_manifest_sha256":digest(phase_manifest(work,"test")),"test_absent_at_lock":True,"device":device,
        "calibration_pairs":len(cal["pairs"]),"score_locks_sha256":sha_locks(work),"raw_sha256":hashes,"cutoffs":choices,
        "calibration_native_abstention":float(values["abstained"][:,1::2].mean()),
        "calibration_supported_f1":float(values["f1"][:,::2].mean()),
        "budgets":{"mean_f1":MAX_CAL_LOSS,"worst_seed_f1":SEED_CAL_LOSS}})


def summarize(work, output):
    choice = work/"native-choice.json"
    frozen = read(choice)
    spec, values, hashes, device = collect(work,"test",choice)
    assert frozen["device"] == device and frozen["test_absent_at_lock"]
    assert frozen["test_manifest_sha256"] == digest(phase_manifest(work,"test"))
    lengths = np.array([p["supported"]["input_tokens"] for p in spec["pairs"]])
    groups = [(low < lengths) & (lengths <= high) for low,high in BANDS]
    rng = np.random.default_rng(731739)
    draws = [rng.integers(g.sum(),size=(10000,g.sum())) for g in groups]

    def interval(delta):
        by_pair = delta.mean(axis=0)
        boot = sum(by_pair[g][draw].sum(axis=1) for g,draw in zip(groups,draws,strict=True))/len(by_pair)
        return {"mean":float(by_pair.mean()),"ci95":np.quantile(boot,(.025,.975)).tolist(),"by_seed":delta.mean(axis=1).tolist()}

    outcomes, rates = {}, {}
    for name in ("ordinary",*SCORES):
        forced = override(values.get(name,values["f1"]),None if name == "ordinary" else frozen["cutoffs"][name]["threshold"])
        abstain = values["abstained"] | forced
        metrics = {"native_abstention":abstain[:,1::2].astype(float),
                   "supported_false_abstention":abstain[:,::2].astype(float),
                   "supported_f1":np.where(forced,0,values["f1"])[:,::2],
                   "supported_em":np.where(forced,0,values["em"])[:,::2]}
        outcomes[name] = metrics
        rates[name] = {"overall":{k:float(x.mean()) for k,x in metrics.items()},"by_band":{
            f"{low+1}-{high}":{k:float(x[:,g].mean()) for k,x in metrics.items()}
            for (low,high),g in zip(BANDS,groups,strict=True)}}
    wide = outcomes["full_width_probe"]
    effects = {other:{k:interval(wide[k]-x) for k,x in metrics.items()} for other,metrics in outcomes.items()
               if other != "full_width_probe"}
    ordering = {}
    for name in SCORES:
        delta = values[name][:,1::2]-values[name][:,::2]
        ordering[name] = interval((delta>0)+.5*(delta==0))
    native = effects["ordinary"]["native_abstention"]
    f1 = effects["ordinary"]["supported_f1"]
    write_json(output,{"protocol":PROTOCOL,"device":device,"choice_sha256":digest(choice),"test_pairs":len(lengths),
        "raw_sha256":hashes,"quality":rates,"wide_minus":effects,"answerability_ordering":ordering,"gates":{
            "native_at_least_five_points":native["mean"] >= .05,"native_ci_above_zero":native["ci95"][0] > 0,
            "native_two_positive_seeds":sum(x>0 for x in native["by_seed"]) >= 2,
            "supported_f1_noninferior":f1["ci95"][0] >= -.02,
            "native_improves_calibrated_marker":effects["original_margin"]["native_abstention"]["ci95"][0] > 0}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action",required=True)
    for op,names in (("run",("work","root","source","checkpoints")),("lock",("work","output")),("summary",("work","output"))):
        sub = commands.add_parser(op)
        for name in names:
            sub.add_argument(name,type=Path)
        if op == "run":
            sub.add_argument("phase",choices=("calibration","test"))
            sub.add_argument("seed",choices=SEEDS,type=int)
            sub.add_argument("shard",type=int)
            sub.add_argument("--device")
    args = cli.parse_args()
    if args.action == "run":
        run(args.work,args.root,args.source,args.checkpoints,args.phase,args.seed,args.shard,args.device)
    elif args.action == "lock":
        lock(args.work,args.output)
    else:
        summarize(args.work,args.output)
