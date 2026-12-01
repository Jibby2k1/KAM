#!/usr/bin/env python3
"""Attribute fixed Fed transfer decisions to affinity, key energy and typed scores."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median

import torch

from audit_kam_natural_data import digest
from eval_kam_revision_memory_fed_transfer import frozen_features, pack_rows, VARIANTS
from fit_kam_revision_memory_heads import ARMS, MemoryHead, SEEDS, VIEWS, WIDTH
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from score_kam_revision_memory_fed_transfer import target

PROTOCOL = "kam-ld12-fed-archive-component-diagnostic-v1"


def encode(directory, previous, encoder, model, batch):
    manifest = previous/"revision-fed-transfer-manifest.json"
    plan = previous/"revision-fed-transfer-inputs.json"
    lock = read(manifest)
    assert digest(plan) == lock["test_inputs_sha256"]
    texts = read(plan)["texts"]
    assert len(texts) == lock["unique_texts"]
    states, seconds, gpu = frozen_features(texts, model, encoder, lock, batch)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/"fed-diagnostic-features.pt"
    tmp = path.with_suffix(".pending")
    torch.save(states, tmp)
    tmp.replace(path)
    write_json(directory/"fed-diagnostic-encoding.json", {
        "protocol": PROTOCOL, "gpu": gpu, "encoding_seconds": seconds,
        "feature_sha256": digest(path), "transfer_manifest_sha256": digest(manifest),
        "script_sha256": digest(Path(__file__)), "numeric_oracle_loaded": False,
    })


def choices(scores, keep, refs):
    rows = scores.masked_fill(~keep, -torch.inf)
    assert rows.isfinite().any(dim=-1).all()
    indexes = rows.argmax(dim=-1,keepdim=True)
    return refs.gather(1,indexes).squeeze(-1)


def assess(selected, gold):
    equal = selected.reshape(-1,len(VIEWS)) == gold.reshape(-1,len(VIEWS))
    return {"joint_dated_record": float(equal[:,:2].all(dim=-1).float().mean()),
            "correct": dict(zip(VIEWS,equal.sum(0).tolist(),strict=True))}


def summarize_margin(x):
    return {"median": median(x), "mean": mean(x), "positive": sum(y>0 for y in x)} if x else None


@torch.inference_mode()
def summarize(directory, previous, heads, candidates, output):
    torch.set_num_threads(1)
    p, m = (previous/f"revision-fed-transfer-{kind}.json" for kind in ("inputs","manifest"))
    preds = previous/"revision-fed-transfer-predictions.json"
    receipt = directory/"fed-diagnostic-encoding.json"
    f = directory/"fed-diagnostic-features.pt"
    encoding, frozen, measured = read(receipt), read(m), read(preds)
    assert encoding["feature_sha256"] == digest(f) and encoding["script_sha256"] == digest(Path(__file__))
    assert digest(m) == measured["manifest_sha256"] == encoding["transfer_manifest_sha256"]
    assert digest(p) == frozen["test_inputs_sha256"]
    vectors = torch.load(f,map_location="cpu",weights_only=True)
    rows, cases = read(p)["variants"], read(candidates)
    case_pointers = read(previous/"revision-fed-transfer-addresses.json")
    assert [x["id"] for x in cases] == [x["id"] for x in case_pointers]
    identities = {x["id"]:x["row_identities"] for x in case_pointers}
    metadata = [(x["id"],v) for x in cases for v in VIEWS]
    gold = torch.tensor([target(x,v)[0] or 0 for x in cases for v in VIEWS])
    n = len(cases)
    analyses = {}
    for variant in VARIANTS:
        assert [x["id"] for x in rows[variant]] == [x["id"] for x in cases]
        q,e,visible,rel,refs,order = pack_rows(rows[variant],vectors)
        assert metadata == order == [tuple(row) for row in measured["raw_outputs"][variant]["order"]]
        is_null = torch.zeros_like(visible)
        is_null[:,0] = True
        same_address = rel[:,:,2].bool() & visible
        any_address = same_address.any(dim=-1,keepdim=True)
        address_filter = same_address | (is_null & ~any_address)
        # The first comparator uses the exact publication coordinates. The second uses
        # only the clipped numerical age already available to both fitted heads.
        dates = torch.tensor([[identities[cid][j-1][2] if j else 0 for j in pointers]
                              for (cid,_),pointers in zip(metadata,refs.tolist(),strict=True)])
        exact = choices(dates.float(),address_filter,refs)
        relative = -rel[:,:,5]
        clipped = choices(relative,address_filter,refs)
        closest = relative.masked_fill(~address_filter,-torch.inf).max(-1,keepdim=True).values
        ties = ((relative==closest) & address_filter).sum(-1)
        base = {"exact_address_then_publication":assess(exact,gold),
                "exact_address_then_clipped_age":assess(clipped,gold),
                "clipped_age_ties":dict(zip(VIEWS,(ties>1).reshape(n,-1).sum(0).tolist(),strict=True))}
        assert torch.equal(exact,gold)
        methods = {}
        for seed in SEEDS:
            for fitted in ARMS:
                mark = f"{fitted}-{seed}"
                path = heads/f"{mark}.pt"
                assert digest(path) == frozen["head_checkpoints"][str(seed)][fitted]
                head = MemoryHead(vectors.size(-1))
                head.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                head.eval()
                Q = head.project_queries(q)
                K = torch.cat((head.null[None,None].expand(len(q),1,-1),head.write(e[:,1:])),dim=1)
                A = (Q[:,None]*K).sum(-1) / WIDTH**.5
                N = -.5*K.square().sum(-1) / WIDTH**.5
                T = head.typed_score(rel).squeeze(-1)
                total = head(q,e,visible,rel,fitted)
                terms = {"affinity": A, "fitted_typed": T, "affinity_plus_typed": A+T,
                         "affinity_plus_typed_plus_norm": A+T+N, "as_fitted": total}
                assert torch.allclose(total[visible],
                                      terms["affinity_plus_typed_plus_norm" if fitted=="radial"
                                            else "affinity_plus_typed"][visible],atol=2e-5,rtol=2e-5)
                official = torch.tensor(measured["raw_outputs"][variant][mark]["chosen_record"])
                actual = choices(total,visible,refs)
                assert torch.equal(actual,official), (variant,mark,int((actual!=official).sum()))
                ablations = {name:assess(choices(score,visible,refs),gold) for name,score in terms.items()}
                ablations["as_fitted_exact_address"] = assess(choices(total,address_filter,refs),gold)
                margins, misses = {}, Counter()
                for i,(cid,view) in enumerate(metadata):
                    if view != "before" or actual[i] == gold[i]:
                        continue
                    select = (refs[i]==actual[i]).nonzero().flatten()[0]
                    label = (refs[i]==gold[i]).nonzero().flatten()
                    assert len(label)==1
                    correct = label[0]
                    if not actual[i]:
                        misses["null"] += 1
                    elif same_address[i,select]:
                        misses["same_address_stale"] += 1
                        for name,term in (("affinity",A),("fitted_typed",T),("raw_norm",N),("as_fitted",total)):
                            margins.setdefault(name,[]).append(float(term[i,correct]-term[i,select]))
                    else:
                        misses["wrong_address"] += 1
                methods[mark] = {"ablation":ablations,"before_errors":misses,
                                 "truth_minus_selected_stale_component_margin": {
                                     term:summarize_margin(diff) for term,diff in margins.items()}}
        analyses[variant] = {"typed_baselines":base,"learned_heads":methods}
    write_json(output, {"protocol":PROTOCOL,"preserved_original_model_choices":True,
                        "scope":"post-hoc component removals and additions on the opened transfer benchmark",
                        "cases":n,"seeds":SEEDS,"candidate_inputs_sha256":digest(candidates),
                        "raw_transfer_prediction_sha256":digest(preds),"encoding_receipt":encoding,
                        "findings":analyses})


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("phase",choices=("encode","summary"))
    a.add_argument("work",type=Path)
    for flag in ("previous","encoder","model","heads","candidates","output"):
        a.add_argument(f"--{flag}",type=Path)
    a.add_argument("--batch",type=int,default=96)
    args = a.parse_args()
    if args.phase == "encode":
        encode(args.work,args.previous,args.encoder,args.model,args.batch)
    else:
        summarize(args.work,args.previous,args.heads,args.candidates,args.output)
