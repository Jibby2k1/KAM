"""Measured query-span interventions for the existing sealed FewRel fits."""
import argparse
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from model import ARMS, PROTOCOL, Head, digest, json_file, json_lines, metrics, role_margin, write_json
from run import check_feature_lock, check_file, load_features, panel_dir


def subspaces(query):
    vectors = np.unique(query.numpy().astype(np.float64), axis=0)
    _, sing, vt = np.linalg.svd(vectors, full_matrices=False)
    keep = sing > sing[0] * 1e-12
    p = vt[keep].T @ vt[keep]
    assert np.max(np.abs(p - p.T)) < 1e-12 and np.max(np.abs(p @ p - p)) < 1e-12
    assert np.max(np.abs(vectors @ p - vectors)) < 1e-12
    return p, np.eye(vectors.shape[1]) - p, len(vectors), int(keep.sum()), sing.tolist(), vectors


def apply(model, query, keys, query_map):
    q, k = F.linear(query, query_map), model.k_in(keys)
    q = F.silu(q) if model.arm[0] else q
    k = F.silu(k) if model.arm[1] else k
    q = F.normalize(model.q_out(q), dim=-1)
    k = F.normalize(model.k_out(k), dim=-1)
    return (k * q.unsqueeze(-2)).sum(-1) * model.log_temperature.clamp(0.,math.log(100.)).exp()


def discrepancy(lhs,rhs):
    return {"max_logit_abs":float(torch.max(torch.abs(lhs-rhs))),
            "changed_decisions":int(torch.count_nonzero(torch.sign(lhs[...,0]-lhs[...,1]) !=
                                                       torch.sign(rhs[...,0]-rhs[...,1])))}


@torch.inference_mode()
def interventions(model, panel, projector, learned, restored):
    query, keys, role, gold, _ = panel
    original = model(query,keys)
    restricted = torch.from_numpy((query.numpy().astype(np.float64) @ projector).astype(np.float32))
    norm_ratio = torch.linalg.vector_norm(query,dim=-1,keepdim=True) / torch.linalg.vector_norm(restricted,dim=-1,keepdim=True)
    assert torch.isfinite(norm_ratio).all()
    equal_norm = restricted * norm_ratio
    constant = torch.zeros_like(query)
    constant[..., -1] = query[..., -1]
    predictions = {
        "original": original,
        "span_projection": apply(model,restricted,keys,learned),
        "projection_norm_restored": apply(model,equal_norm,keys,learned),
        "first_layer_complement_restored": apply(model,query,keys,restored),
        "constant_only": apply(model,constant,keys,learned),
    }
    assert torch.equal(original,apply(model,query,keys,learned))
    check=discrepancy(predictions["span_projection"],predictions["projection_norm_restored"])
    if not model.arm[0]:
        assert check["max_logit_abs"] < 2e-5
    return {name:metrics(role_margin(scores,role,gold))[0] for name,scores in predictions.items()},check


def main(args):
    protocol_path = Path(__file__).with_name("query-span-protocol.json")
    protocol = json_file(protocol_path)
    spec = json_file(PROTOCOL)
    manifest,features = check_feature_lock(args.source,args.work,spec)
    seal_path = args.work/"all-selections-sealed.json"
    assert digest(seal_path)==(args.expected_seal_sha256 or protocol["seal_sha256"])
    seal = json_file(seal_path)
    payload={}
    for fold in spec["split"]:
        fit, dev, target = (fold[k] for k in ("fit","development","test"))
        parts = load_features(args.work,features,"anonymized",(fit,dev,target),"cpu")
        P, orth, unique, rank, singular, original_fit = subspaces(parts[fit].query)
        readout_key = {}
        directions = {}
        for family in (dev,target):
            path = panel_dir(args.source,family)/f"labels-{family}.jsonl"
            check_file(path,args.source,manifest)
            readout_key[family]=parts[family].take(json_lines(path),full=False)
            q=readout_key[family][0].numpy().astype(np.float64)
            vector_energy=np.sum(q*q,axis=-1)
            unobserved=q@orth
            directions[family]={"mean_outside_feature_energy_fraction":float(
                np.mean(np.sum(unobserved*unobserved,axis=-1)/vector_energy)),
                "maximum_outside_feature_norm":float(np.max(np.linalg.norm(unobserved,axis=-1))),
                "n_source_pairs":len(q)}
        directory=args.work/f"held-out-{target}"
        chosen=directory/"selection.json"
        assert digest(chosen)==seal["folds"][target]["selection_sha256"]
        choice=json_file(chosen)["choices"]
        outcomes={}
        for arm in ARMS:
            by_seed={}
            settings = choice[arm]
            updates = math.ceil(manifest["family_roster"][fit]["pairs"]/32)*settings["epoch"]
            decay = (1-.01*settings["rate"])**updates
            for seed, plan in settings["development"].items():
                torch.manual_seed(int(seed))
                model=Head(arm)
                initial=model.q_in.weight.detach().numpy().astype(np.float64)
                ckp=directory/plan["file"]
                assert digest(ckp)==plan["checkpoint_sha256"]
                model.load_state_dict(torch.load(ckp,weights_only=True,map_location="cpu"),strict=True)
                model.eval()
                learned=model.q_in.weight.detach()
                fitted=learned.numpy().astype(np.float64)
                adjusted=decay*initial
                restored=torch.from_numpy((fitted@P+adjusted@orth).astype(np.float32))
                fit_error=float(np.max(np.abs(original_fit@(fitted-restored.numpy().astype(np.float64)).T)))
                assert fit_error<1e-6
                delta=fitted-adjusted
                relative_drift=float((np.linalg.norm(delta@orth)/np.linalg.norm(delta))**2)
                metrics_by_phase={}
                for phase, family in (("development",dev),("test",target)):
                    panels=readout_key[family]
                    q=panels[0].double()
                    residual=(q.numpy()@orth).reshape(-1,orth.shape[0])
                    mapped = residual @ fitted.T
                    intervention, parity=interventions(model,panels,P,learned,restored)
                    metrics_by_phase[phase]={"scores":intervention,"projection_affine_score_parity":parity,
                                             "mean_first_layer_outside_activation_length":float(
                                                 np.mean(np.linalg.norm(mapped,axis=-1)))}
                by_seed[seed]={"fit_query_max_restore_error":fit_error,
                               "update_energy_in_complement":relative_drift,
                               "decoupled_weight_decay_factor":decay,"details":metrics_by_phase}
            outcomes[arm]=by_seed
        payload[target]={"fit":fit,"development":dev,"fit_query_rank":rank,"unique_fit_queries":unique,
                         "ambient_query_features":P.shape[0],"fit_singular_values":singular,
                         "directions":directions,"outcomes":outcomes}
    print({name:(p["fit_query_rank"],p["directions"][name]["mean_outside_feature_energy_fraction"])
           for name,p in payload.items()})
    aggregates={}
    for arm in ARMS:
        rows=[outcome for p in payload.values() for outcome in p["outcomes"][arm].values()]
        groups=[r["details"]["test"]["scores"] for r in rows]
        aggregates[arm]={"mean_outside_update_energy":mean(r["update_energy_in_complement"] for r in rows),
                         "mean_test_pair_em":{name:mean(g[name]["pair_em"] for g in groups) for name in groups[0]},
                         "mean_test_nll":{name:mean(g[name]["nll"] for g in groups) for name in groups[0]}}
    print(aggregates)
    write_json(args.output,{"protocol_sha256":digest(protocol_path),"sealed_fits_sha256":digest(seal_path),
                            "summary":aggregates,"folds":payload,"is_retrospective":True})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","work","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--expected-seal-sha256", help="Use the independently replayed selection seal.")
    torch.set_num_threads(1)
    main(parser.parse_args())
