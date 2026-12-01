"""Run the FewRel paired binding factorial with separate feature, fit and score phases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from model import (ARMS, KEY_BUCKETS, PARAMETERS, PROTOCOL, QUERY_BUCKETS, Features,
                   Head, digest, encode, evaluate, fixture, json_file, json_lines,
                   role_margin, train_fold, write_json)

MAIN_FAMILIES = ("creation", "institution", "place")
ALL_FAMILIES = MAIN_FAMILIES + ("kinship",)


def panel_dir(source, family):
    return source / ("p22-sensitivity" if family == "kinship" else "primary")


def check_source(source, spec):
    path = source / "split-manifest.json"
    manifest = json_file(path)
    fields = ("fit", "development", "test")
    frozen = [{field: row[field] for field in fields} for row in manifest["primary_cycles"]]
    assert frozen == spec["split"]
    assert not manifest["official_development_or_test_opened"] and not manifest["p22_used_in_primary_cycles"]
    assert manifest["presentations_per_source_per_view"] == 4
    return manifest, digest(path)


def check_file(file, source, manifest):
    expected = manifest["artifact_commitments"][file.relative_to(source).as_posix()]
    checksum = expected["sha256"] if isinstance(expected, dict) else expected
    assert digest(file) == checksum


def encode_all(source, result, spec):
    manifest, manifest_hash = check_source(source, spec)
    features, created = result / "features", {}
    features.mkdir(parents=True)
    for family in ALL_FAMILIES:
        directory = panel_dir(source, family)
        for variant in ("anonymized", "literal"):
            reader = directory / f"reader-{variant}-{family}.jsonl"
            check_file(reader, source, manifest)
            target = features / f"{variant}-{family}.npz"
            created[target.name] = encode(reader, target, literal=variant == "literal")
    write_json(features / "lock.json",
               {"protocol_sha256": digest(PROTOCOL), "source_split_sha256": manifest_hash,
                "model_sha256": digest(Path(__file__).with_name("model.py")),
                "runner_sha256": digest(Path(__file__)), "files": created})


def check_feature_lock(source, result, spec):
    manifest, manifest_hash = check_source(source, spec)
    lock = json_file(result / "features/lock.json")
    assert lock["protocol_sha256"] == digest(PROTOCOL) and lock["source_split_sha256"] == manifest_hash
    assert lock["model_sha256"] == digest(Path(__file__).with_name("model.py"))
    assert lock["runner_sha256"] == digest(Path(__file__))
    return manifest, lock


def load_features(result, lock, variant, families, device):
    parts = {}
    for family in families:
        name = f"{variant}-{family}.npz"
        path = result / "features" / name
        assert digest(path) == lock["files"][name]["features_sha256"]
        parts[family] = Features(path, device)
    return parts


class FoldFeatures:
    def __init__(self, parts, device):
        self.parts = parts
        self.device = device

    def take(self, labels, *, full):
        families = {r["family"] for r in labels}
        assert len(families) == 1
        return self.parts[families.pop()].take(labels, full=full)


def fit_single(source, result, spec, fold, device):
    manifest, lock = check_feature_lock(source, result, spec)
    fit, dev = fold["fit"], fold["development"]
    for family in (fit, dev):
        check_file(panel_dir(source, family) / f"labels-{family}.jsonl", source, manifest)
    parts = load_features(result, lock, "anonymized", (fit, dev), device)
    outcomes = train_fold(FoldFeatures(parts, device), source / "primary", result, fold, spec)
    write_json(result / f"held-out-{fold['test']}" / "selection.json", outcomes)
    return outcomes["training_wall_seconds"]


def worker(task):
    source, result, fold, device, threads = task
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    return fit_single(source, result, json_file(PROTOCOL), fold, device)


def seal(source, result, spec, device, threads):
    check_feature_lock(source, result, spec)
    recorded = {}
    for fold in spec["split"]:
        directory = result / f"held-out-{fold['test']}"
        path = directory / "selection.json"
        rows = json_file(path)
        assert rows["split"] == fold
        for arm in ARMS:
            for row in rows["choices"][arm]["development"].values():
                assert digest(directory / row["file"]) == row["checkpoint_sha256"]
        recorded[fold["test"]] = {"selection_sha256": digest(path), "fit": fold["fit"],
                                  "development": fold["development"], "wall_seconds": rows["training_wall_seconds"]}
    write_json(result / "all-selections-sealed.json",
               {"device": device, "threads_per_fit": threads, "seed_count": len(spec["training"]["paired_seeds"]),
                "feature_lock_sha256": digest(result / "features/lock.json"), "protocol_sha256": digest(PROTOCOL),
                "never_scored_test_before_seal": True, "parameters": PARAMETERS, "folds": recorded,
                "torch_version": torch.__version__})


def fixed_controls(dataset):
    gold = dataset[3].detach().cpu().numpy()
    earlier = np.asarray(dataset[4])
    perfect = lambda pred: {"view_accuracy": float((pred == gold).mean()),
                            "pair_em": float((pred == gold).all(-1).mean())}
    early, late = perfect(earlier), perfect(1-earlier)
    slot0, slot1 = perfect(0), perfect(1)
    assert all(x == {"view_accuracy": .5, "pair_em":0.} for x in (early,late,slot0,slot1))
    return {"typed_earlier_subject":early, "typed_later_subject":late,
            "physical_first":slot0, "physical_second":slot1,
            "independent_fair_orientation_expectation":{"view_accuracy":.5,"pair_em":.25}}


def conditional_interval(by_family):
    """Resample the same source pairs for every realized seed within each fixed family."""
    rng = np.random.default_rng(438085)
    samples = np.zeros(4096)
    for comparisons in by_family.values():
        comparisons = np.asarray(comparisons, dtype=np.float64)
        delta = comparisons.mean(axis=0)
        indices = rng.integers(0, len(delta), size=(len(samples), len(delta)))
        samples += delta[indices].mean(-1) / len(by_family)
    return np.quantile(samples, (.025,.975)).tolist()


def score_all(source, result, spec, device):
    manifest, lock = check_feature_lock(source, result, spec)
    sealed = json_file(result / "all-selections-sealed.json")
    assert sealed["feature_lock_sha256"] == digest(result / "features/lock.json")
    assert sealed["protocol_sha256"] == digest(PROTOCOL)
    seeds = [str(x) for x in spec["training"]["paired_seeds"]]
    raw, per_pair = {}, {}
    started = perf_counter()
    for family in ALL_FAMILIES:
        labels_path = panel_dir(source, family) / f"labels-{family}.jsonl"
        check_file(labels_path, source, manifest)
        labels = json_lines(labels_path)
        assert {r["family"] for r in labels} == {family}
        feature = {}
        for variant in ("anonymized", "literal"):
            parts = load_features(result, lock, variant, (family,), device)
            feature[variant] = parts[family].take(labels, full=True)
        raw[family] = {"fixed_controls": fixed_controls(feature["anonymized"]), "training_folds": {}}
        for fold in spec["split"]:
            held = fold["test"]
            if family not in {held, "kinship"}:
                continue
            directory = result / f"held-out-{held}"
            path = directory / "selection.json"
            assert digest(path) == sealed["folds"][held]["selection_sha256"]
            selected = json_file(path)["choices"]
            cases = {}
            for arm in ARMS:
                cases[arm] = {}
                for seed in seeds:
                    receipt = selected[arm]["development"][seed]
                    checkpoint = directory / receipt["file"]
                    assert digest(checkpoint) == receipt["checkpoint_sha256"]
                    model = Head(arm).to(device)
                    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True), strict=True)
                    model.eval()
                    main, flags = evaluate(model, feature["anonymized"])
                    literal, _ = evaluate(model, feature["literal"])
                    knockout, _ = evaluate(model, feature["anonymized"], knockout=True)
                    cases[arm][seed] = {"anonymized": main, "literal": literal, "relation_knockout": knockout}
                    if family == held:
                        per_pair.setdefault(family,{}).setdefault(arm,[]).append(flags.to(torch.int8).cpu().numpy())
            raw[family]["training_folds"][held] = cases
    delta = {family: np.asarray(arms["silu_both"]) - np.asarray(arms["affine"])
             for family,arms in per_pair.items()}
    per_family = {family: float(x.mean()) for family,x in delta.items()}
    per_seed = dict(zip(seeds,np.stack([x.mean(1) for x in delta.values()]).mean(0).tolist(),strict=True))
    observed = mean(per_family.values())
    interval = conditional_interval(delta)
    nll = mean(mean(rows["silu_both"][seed]["anonymized"]["nll"]-rows["affine"][seed]["anonymized"]["nll"]
                    for seed in seeds)
               for family in MAIN_FAMILIES
               for rows in [raw[family]["training_folds"][family]])
    gates = {"five_point_gain": observed >= .05, "positive_conditional_interval": bool(interval[0] > 0),
             "four_positive_seeds": sum(x > 0 for x in per_seed.values()) >= 4,
             "two_positive_families": sum(x > 0 for x in per_family.values()) >= 2,
             "nll_guardrail": nll <= .03}
    cells = {"matched_parameter_count":PARAMETERS, "family_effects":per_family, "seed_effects":per_seed,
             "primary_pair_em_difference":observed, "conditional_source_pair_ci95":interval,
             "nll_difference":nll,"gates":gates,"passes":all(gates.values()),"fold_summary":raw,
             "seal_sha256":digest(result / "all-selections-sealed.json"), "score_device": device,
             "score_wall_seconds":perf_counter()-started}
    write_json(result / "aggregate.json", cells)
    print({k:v for k,v in cells.items() if k!="fold_summary"})


def throughput(result):
    """Generated training-operator timing used before the real fit."""
    result.mkdir(parents=True, exist_ok=True)
    gen=torch.Generator().manual_seed(60998)
    query=torch.randn(32,2,QUERY_BUCKETS+1,generator=gen)
    keys=torch.randn(32,2,2,KEY_BUCKETS+4,generator=gen)
    gold=torch.randint(0,2,(32,2),generator=gen)
    configs=[("cpu",1),("cpu",2),("cpu",4)]
    if torch.backends.mps.is_available():
        configs.append(("mps",1))
    if torch.cuda.is_available():
        configs.append(("cuda",1))
    timings={}
    for device, threads in configs:
        torch.set_num_threads(threads)
        torch.manual_seed(710067)
        model=Head("silu_both").to(device)
        optim=torch.optim.AdamW(model.parameters(), lr=.001)
        q,k,y=(x.to(device) for x in (query,keys,gold))
        sync = torch.mps.synchronize if device=="mps" else torch.cuda.synchronize if device=="cuda" else lambda:None
        times=[]
        for step in range(34):
            sync()
            t=perf_counter()
            loss=F.softplus(-role_margin(model(q,k),0,y)).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()
            sync()
            if step>=7:
                times.append(perf_counter()-t)
        assert len(times)==27 and torch.isfinite(loss.detach().cpu())
        timings[f"{device}_{threads}"]={"replicates":len(times),"median_seconds":median(times),"samples":times}
    write_json(result/"throughput-generated.json",{"torch":torch.__version__,"results":timings})
    print({k:round(v["median_seconds"]*1000,3) for k,v in timings.items()})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("fixture","throughput","encode","fit","test"))
    ap.add_argument("--source",type=Path)
    ap.add_argument("--work",type=Path)
    ap.add_argument("--device",default="cpu",choices=("cpu","mps","cuda"))
    ap.add_argument("--threads",type=int,default=1)
    ap.add_argument("--workers",type=int,default=1)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.stage=="fixture":
        fixture()
        return
    assert args.work is not None
    if args.stage=="throughput":
        throughput(args.work)
        return
    assert args.source is not None
    spec=json_file(PROTOCOL)
    torch.use_deterministic_algorithms(True)
    if args.stage=="encode":
        encode_all(args.source,args.work,spec)
    if args.stage=="fit":
        assert args.device=="cpu" or args.workers==1
        remaining=[(args.source,args.work,fold,args.device,args.threads) for fold in spec["split"]]
        if args.workers==1:
            print([worker(task) for task in remaining])
        else:
            assert args.workers <= len(remaining)
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                print(list(executor.map(worker,remaining)))
        seal(args.source,args.work,spec,args.device,args.threads)
    if args.stage=="test":
        score_all(args.source,args.work,spec,args.device)


if __name__=="__main__":
    main()
