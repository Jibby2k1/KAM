"""Frozen FewRel descriptor ablation with matched train/test feature alternatives."""
import argparse
import importlib.util
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from diagnose_calibration import scale_on_development
from model import ARMS, PROTOCOL, Head, digest, evaluate, json_file, json_lines, query_feature, role_margin, write_json
from run import (ALL_FAMILIES, MAIN_FAMILIES, check_feature_lock, check_file, check_source,
                 conditional_interval, load_features, panel_dir)

ALT = ("semantic", "permuted", "constant")
DESIGN = HERE / "protocol.json"


def load_encoder_code(path):
    setup = importlib.util.spec_from_file_location("pinned_gtr_descriptor_encoder",path)
    module = importlib.util.module_from_spec(setup)
    setup.loader.exec_module(module)
    return module


class AssetReader:
    read=staticmethod(json_file)
    digest=staticmethod(digest)


def query_energy(query, fit_query):
    selected=np.unique(fit_query,axis=0).astype(np.float64)
    _, sing, v = np.linalg.svd(selected,full_matrices=False)
    good=v[sing>sing[0]*1e-12]
    query=np.asarray(query,dtype=np.float64)
    off=query-(query @ good.T) @ good
    coefficients=query @ np.linalg.pinv(selected)
    assert np.max(np.abs(coefficients @ selected - (query @ good.T)@good)) < 1e-9
    energy=np.sum(off**2,axis=-1)/np.sum(query**2,axis=-1)
    return {"fitting_rank":len(good),"uncovered_mean_energy":float(np.mean(energy)),
            "mean_l1_coefficient_leverage":float(np.mean(np.sum(np.abs(coefficients),axis=-1))),
            "mean_l2_coefficient_leverage":float(np.mean(np.linalg.norm(coefficients,axis=-1))),
            "singular_spectrum":sing.tolist()}


def feature_state(args):
    spec=json_file(PROTOCOL)
    experiment=json_file(DESIGN)
    source, base = args.source,args.original
    manifest, original_lock=check_feature_lock(source,base,spec)
    raw_by_family={}
    for family in ALL_FAMILIES:
        for variant in ("anonymized","literal"):
            source_file=panel_dir(source,family)/f"reader-{variant}-{family}.jsonl"
            check_file(source_file, source, manifest)
            rows=json_lines(source_file)
            key=tuple((r["relation_label"],r["relation_gloss"]) for r in rows)
            filename=f"{variant}-{family}.npz"
            path=base/"features"/filename
            assert digest(path)==original_lock["files"][filename]["features_sha256"]
            with np.load(path,allow_pickle=False) as f:
                features={k:f[k] for k in f.files}
            assert list(features["id"])==[r["id"] for r in rows]
            before=np.stack([query_feature(*relation) for relation in key])
            assert np.array_equal(features["query"],before)
            raw_by_family[filename]=(key,features)
    items=sorted({r for key,_ in raw_by_family.values() for r in key})
    assert len(items)==10
    code=load_encoder_code(args.encoder_code)
    assets=code.verify_assets(AssetReader,args.assets)
    start=perf_counter()
    model=code.GTR(args.assets/"model","cpu")
    vectors=model.encode([f"{label} {gloss}" for label,gloss in items]).numpy().astype(np.float64)
    assert vectors.shape==(len(items),768) and np.isfinite(vectors).all()
    J=np.random.default_rng(experiment["projection_seed"]).normal(size=(768,96))
    projected=vectors @ J
    projected/=np.linalg.norm(projected,axis=1,keepdims=True)
    difference=np.max(np.abs(projected@projected.T-vectors@vectors.T))
    assert difference<=.25,"Frozen Gaussian projection geometry gate missed"
    standard=np.concatenate((projected.astype(np.float32),np.ones((len(items),1),dtype=np.float32)),axis=1)
    zeroed=np.zeros_like(standard)
    zeroed[:,-1]=1.
    rotated=np.roll(standard,shift=3,axis=0)
    assert not np.any(np.all(standard==rotated,axis=1))
    mat={"semantic":standard, "permuted":rotated,"constant":zeroed}
    indexes={pair:i for i,pair in enumerate(items)}
    result={"projection_maximum_abs_cosine_change":float(difference),
            "descriptor_count":len(items),"asset_sha256":digest(args.assets/"assets.json"),
            "encoder_revision":assets["revision"],"encoding_seconds":perf_counter()-start,
            "encoder_code_sha256":digest(args.encoder_code),"geometry":{}}
    for variant in ALT:
        directory=args.work/variant/"features"
        directory.mkdir(parents=True)
        features={}
        for name,(descriptor,original) in raw_by_family.items():
            pos=np.asarray([indexes[label] for label in descriptor])
            raw=original | {"query":mat[variant][pos]}
            assert raw["query"].shape==original["query"].shape
            assert all(np.array_equal(raw[k],original[k]) for k in original if k!="query")
            out=directory/name
            with out.open("xb") as f:
                np.savez(f,**raw)
            features[name]=original_lock["files"][name]|{"features_sha256":digest(out)}
        lock=original_lock|{"files":features,"descriptor_variant":variant,"new_protocol_sha256":digest(DESIGN),
                            "unchanged_key_candidate_ids_and_role":True,"immutable_base_feature_lock":digest(base/"features/lock.json")}
        write_json(directory/"lock.json",lock)
    for variant in ("hash",*ALT):
        result["geometry"][variant]={}
        path=base if variant=="hash" else args.work/variant
        for fold in spec["split"]:
            fit,t=fold["fit"],fold["test"]
            al=path/"features"
            with np.load(al/f"anonymized-{fit}.npz",allow_pickle=False) as first,\
                 np.load(al/f"anonymized-{t}.npz",allow_pickle=False) as second:
                result["geometry"][variant][t]=query_energy(second["query"],first["query"])
    result["input_recipe_sha256"]=digest(DESIGN)
    result["new_code_sha256"]=digest(Path(__file__))
    write_json(args.work/"feature-qualification.json",result)
    print(float(difference),{v:[round(f["uncovered_mean_energy"],3) for f in fs.values()]
                             for v,fs in result["geometry"].items()})


@torch.inference_mode()
def score_matrix(args):
    spec=json_file(PROTOCOL)
    lock_path=args.work/"feature-qualification.json"
    data=json_file(lock_path)
    assert data["new_code_sha256"]==digest(Path(__file__)) and data["input_recipe_sha256"]==digest(DESIGN)
    production={}
    for variant in ALT:
        selection=args.work/variant/"all-selections-sealed.json"
        assert selection.is_file()
        production[variant]=digest(selection)
    master=args.work/"all-new-feature-fits-sealed.json"
    write_json(master,{"seals":production,"feature_qualification_sha256":digest(lock_path)})
    results, pairwise={},{}
    for variant in ("hash",*ALT):
        location=args.original if variant=="hash" else args.work/variant
        manifest, features = check_feature_lock(args.source,location,spec)
        features_lock_path=location/"features/lock.json"
        seal=json_file(location/"all-selections-sealed.json")
        assert seal["feature_lock_sha256"] == digest(features_lock_path)
        results[variant]={}
        pairwise[variant]={}
        for fold in spec["split"]:
            dev, test=fold["development"],fold["test"]
            selection=location/f"held-out-{test}"/"selection.json"
            assert digest(selection)==seal["folds"][test]["selection_sha256"]
            choice=json_file(selection)["choices"]
            features_by_family=load_features(location,features,"anonymized",(dev,test),"cpu")
            by_family={}
            for family in (dev,test):
                raw=panel_dir(args.source,family)/f"labels-{family}.jsonl"
                check_file(raw,args.source,manifest)
                by_family[family]=features_by_family[family].take(json_lines(raw),full=False)
            rows={}
            for arm in ARMS:
                rows[arm]={}
                flags=[]
                for seed in spec["training"]["paired_seeds"]:
                    receipt=choice[arm]["development"][str(seed)]
                    checkpoint=selection.parent/receipt["file"]
                    assert digest(checkpoint)==receipt["checkpoint_sha256"]
                    model=Head(arm)
                    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
                    model.eval()
                    scores,cases=evaluate(model,by_family[test])
                    flags.append(cases.numpy().astype(np.int8))
                    def margins(f):
                        q,k,r,g,_=by_family[f]
                        return role_margin(model(q,k),r,g).to(torch.float64).numpy()
                    d=margins(dev)
                    v=margins(test)
                    scale=scale_on_development(d)
                    assert np.array_equal(v>0,scale*v>0)
                    rows[arm][str(seed)]=scores|{"dev_calibration_scale":scale,
                                            "dev_scaled_test_nll":float(np.logaddexp(0.,-scale*v).mean())}
                pairwise[variant].setdefault(arm,{})[test]=np.asarray(flags)
            results[variant][test]=rows
    macro={}
    for variant, folds in results.items():
        macro[variant]={}
        for arm in ARMS:
            arm_rows=[v for f in folds.values() for v in f[arm].values()]
            macro[variant][arm]={k:mean(x[k] for x in arm_rows) for k in ("pair_em","view_accuracy","nll","dev_scaled_test_nll")}
    pair=pairwise["semantic"]["affine"]
    base=pairwise["hash"]["affine"]
    diff={family:pair[family]-base[family] for family in MAIN_FAMILIES}
    primary=mean(float(m.mean()) for m in diff.values())
    interval=conditional_interval(diff)
    seed_delta=np.mean([f.mean(axis=1) for f in diff.values()],axis=0).tolist()
    old=data["geometry"]["hash"]
    sem=data["geometry"]["semantic"]
    energy=mean(old[f]["uncovered_mean_energy"]-sem[f]["uncovered_mean_energy"] for f in MAIN_FAMILIES)
    pass_checks={"five_point_accuracy":primary>=.05,"positive_interval":interval[0]>0,
                 "four_positive_seeds":sum(v>0 for v in seed_delta)>=4,"reduced_uncovered_energy":energy>=.10}
    result={"macro":macro,"conditional_ci":interval,"paired_primary_effect":primary,
            "seed_effects":seed_delta,"uncovered_energy_drop":energy,"gates":pass_checks,
            "learned_transfer_gate_pass":all(pass_checks.values()),"folds":results,
            "feature_qualification_sha256":digest(lock_path),"all_new_seals_sha256":digest(master),
            "is_retrospective":True}
    write_json(args.result,result)
    print(primary,interval, energy, pass_checks, macro)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("encode","score"))
    for name in ("source","original","work","encoder-code","assets","result"):
        p.add_argument(f"--{name}",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.phase=="encode":
        feature_state(a)
    else:
        score_matrix(a)
