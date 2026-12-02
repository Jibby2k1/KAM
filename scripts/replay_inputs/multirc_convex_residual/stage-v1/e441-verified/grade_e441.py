"""Owner-only MultiRC grade after exact fit and blind rank seals for all requested roles."""
from argparse import ArgumentParser
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
from pathlib import Path

import numpy as np

from custody_e441 import CAP, E437_LABELS, HELD, PROTOCOL, RANK_STUDY, ensure_dir, handoff, safe, token_metadata
from e424_features import Scope, lexical_arrays
from e424_io import Stop, digest, encode, fresh_owner, need, pin, read_bytes, stable_json, write_new
from model_e441 import FITTED, PLAIN, SCHEDULE, arms
from rank_stage_e441 import owner_labels, validate_selection, verify_stage


ROLES = ("official-development", "official-test")
DRAWS = 20_000
BOOTSTRAP_SEED = 441091
KS = (3, 5)
RANK_PINS = {"token_receipt_sha256", "encoding_receipt_sha256", "lexical_receipt_sha256", "tokens_sha256",
             "features_sha256", "lexical_scores_sha256", "source_safe_sha256", "blind_input_sha256"}


@dataclass(frozen=True)
class Rated:
    rank: dict
    scores: np.ndarray
    ranks: np.ndarray
    offsets: np.ndarray


def verify_arrays(scores, ranks, offsets, query_references, key_references, schedule=SCHEDULE):
    need(scores.dtype == np.float64 and ranks.dtype == np.int32 and scores.shape == ranks.shape
         and scores.shape == (len(arms(schedule)), len(key_references)) and np.isfinite(scores).all()
         and offsets.dtype == np.int64 and offsets.shape == (len(query_references)+1,)
         and len(query_references) % 2 == 0 and offsets[0] == 0 and offsets[-1] == len(key_references)
         and np.all(np.diff(offsets) > 0), "blind-score-full-geometry")
    prior = [i for i,row in enumerate(arms(schedule)) if row["arm"] == "query_blind"]
    for index in range(0, len(query_references), 2):
        a, b, c = offsets[index:index+3]
        need(np.array_equal(key_references[a:b], key_references[b:c]), "exact-twin-candidate-sequence")
        width = b-a
        idx = np.broadcast_to(np.arange(width, dtype=np.int32), (len(scores),width))
        for lo, hi in ((a,b),(b,c)):
            need(np.array_equal(ranks[:,lo:hi], np.lexsort((idx, -scores[:,lo:hi]), axis=1)),
                 "original-ordinal-tie-break-full-ranking-replay")
        need(np.array_equal(scores[prior,a:b].view(np.uint64), scores[prior,b:c].view(np.uint64)),
             "query-blind-literal-bit-invariance")
    return int(sum(query_references[::2] == query_references[1::2]))


def open_rated(role, opts, source, source_pin, stage, selection, selection_pin):
    folder = opts["rank"]
    ensure_dir(folder, {"rank.safe.json", "ranking.private.npz"})
    seal = safe(folder/"rank.safe.json",opts["rank_sha256"])
    shape = source["roles"][role]
    need(seal["study"] == RANK_STUDY and seal["protocol_sha256"] == PROTOCOL and seal["stage_sha256"] == stage
         and seal["selection_sha256"] == selection_pin and seal["e437_handoff_sha256"] == source_pin
         and seal["role"] == role and (seal["rows"],seal["candidates"]) == (shape["questions"],shape["candidate_instances"])
         and seal["native_gold_opened"] is False and seal["query_blind_bit_exact"] is True
         and seal["arms"] == arms() and seal["device_type"] == selection["device_type"], "sealed-rank-identity")
    scores_pin = seal["ranking_sha256"]
    verify_pins = seal["blind_artifacts"]
    need(set(verify_pins) == RANK_PINS and all(pin(v) for v in verify_pins.values())
         and verify_pins["source_safe_sha256"] == source_pin
         and verify_pins["blind_input_sha256"] == shape["blind_sha256"], "sealed-rank-was-only-blind-inputs")
    token = token_metadata(role, opts["tokens"], verify_pins["token_receipt_sha256"], source, source_pin)
    need(token["tokens_sha256"] == verify_pins["tokens_sha256"], "sealed-rank-actual-token-input")
    scope = Scope(role,source_pin,shape["blind_sha256"],shape["questions"],None,candidates=shape["candidate_instances"])
    qref, kref, kinds, offsets, _, _ = lexical_arrays(
        read_bytes(opts["tokens"]/"tokens.private.npz",token["tokens_sha256"],CAP),token,scope)
    need(not np.any(kinds), "text-only-original-ordinal-inventory")
    with np.load(BytesIO(read_bytes(folder/"ranking.private.npz",scores_pin,CAP)),allow_pickle=False) as n:
        need(set(n.files) == {"scores","ranked_ordinals","candidate_indptr"} and n["candidate_indptr"].dtype == np.int64
             and np.array_equal(n["candidate_indptr"],offsets), "rank-archive-exact-coordinate")
        scores,ranks = n["scores"],n["ranked_ordinals"]
    same = verify_arrays(scores,ranks,offsets,qref,kref)
    need(seal["same_query_token_twin_count"] == same,"same-token-twin-exact-verification")
    return Rated(seal,scores,ranks,offsets)


def verify_twins(entries, offsets, groups, supports):
    need(type(entries) is list and len(entries)*2 == len(groups) == len(supports), "all-and-only-fixed-twins")
    documents, components = set(), set()
    for index, entry in enumerate(entries):
        i = 2*index
        width = int(offsets[i+1]-offsets[i])
        need(type(entry) is dict and set(entry) == {"document","component","question_ordinals","candidate_width"}
             and pin(entry["document"]) and entry["document"] not in documents and entry["component"] not in components
             and entry["question_ordinals"] == [i,i+1] and type(entry["candidate_width"]) is int
             and entry["candidate_width"] == width == offsets[i+2]-offsets[i+1]
             and entry["component"] == groups[i] == groups[i+1], "owner-paired-component-rejoin")
        left, right = map(set,supports[i:i+2])
        need(left-right and right-left, "both-strict-exclusive-owner-supports")
        documents.add(entry["document"])
        components.add(entry["component"])
    return frozenset(components)


def open_key(role, opts, source, rated):
    shape = source["roles"][role]
    groups,supports,label_pin = owner_labels(role,opts["labels"],source,shape,rated.offsets)
    label = safe(opts["labels"]/"owner-labels.safe.json",label_pin)
    twin_pin = source["support_pins"][role]["held_twin_key_sha256"]
    twin = stable_json(read_bytes(opts["twins"],twin_pin,1024**2))
    need(set(twin) == {"study","role","blind_sha256","labels_sha256","twins"} and twin["study"] == E437_LABELS
         and twin["role"] == role and twin["blind_sha256"] == shape["blind_sha256"]
         and twin["labels_sha256"] == label["labels_sha256"], "owner-key-exact-source-coordinate")
    return supports, verify_twins(twin["twins"],rated.offsets,groups,supports), {"support_receipt_sha256":label_pin,"twin_key_sha256":twin_pin}


def vectors(rated, supports):
    """Every column is one original paired component; every row one matched model state."""
    scores,ranks,offsets = rated.scores,rated.ranks,rated.offsets
    names = ("macro_ap","strict_exclusive","exact_any_cross_exclusive_tie")
    out = {k: np.empty((len(scores), len(supports)//2), dtype=np.float64) for k in (
        *names,*(f"{kind}{k}" for k in KS for kind in ("macro_recall","macro_complete","both_complete","joint")))}
    union_sizes = []
    for i in range(0,len(supports),2):
        a,b,c = offsets[i:i+3]
        gold_left,gold_right = map(set,supports[i:i+2])
        consider_left, consider_right = list(sorted(gold_left-gold_right)),list(sorted(gold_right-gold_left))
        union_sizes.append(len(gold_left|gold_right))
        left,right = scores[:,a:b],scores[:,b:c]
        delta_left = left[:,consider_left,None] - left[:,None,consider_right]
        delta_right = right[:,consider_right,None] - right[:,None,consider_left]
        strict = np.all(delta_left>0,axis=(1,2)) & np.all(delta_right>0,axis=(1,2))
        out["strict_exclusive"][:,i//2] = strict
        out["exact_any_cross_exclusive_tie"][:,i//2] = (np.any(delta_left==0,axis=(1,2)) | np.any(delta_right==0,axis=(1,2)))
        left_at = np.isin(ranks[:,a:b], list(gold_left))
        right_at = np.isin(ranks[:,b:c], list(gold_right))
        aps = []
        for is_gold, gold in ((left_at,gold_left),(right_at,gold_right)):
            need(np.all(is_gold.sum(axis=1)==len(gold)),"every-reference-ordinal-in-full-ranking")
            rank1 = np.arange(1,1+is_gold.shape[1])
            aps.append(((np.cumsum(is_gold,axis=1)/rank1) * is_gold).sum(axis=1) / len(gold))
        out["macro_ap"][:,i//2] = (aps[0]+aps[1])/2
        for k in KS:
            nr_l,nr_r = left_at[:,:k].sum(axis=1),right_at[:,:k].sum(axis=1)
            done_l,done_r = nr_l==len(gold_left),nr_r==len(gold_right)
            both = done_l & done_r
            out[f"macro_recall{k}"][:,i//2] = (nr_l/len(gold_left)+nr_r/len(gold_right))/2
            out[f"macro_complete{k}"][:,i//2] = (done_l.astype(float)+done_r)/2
            out[f"both_complete{k}"][:,i//2] = both
            out[f"joint{k}"][:,i//2] = both & strict
    return out, np.asarray(union_sizes,dtype=np.int64)


def aggregate(vals, unions, scope, same_queries, *, draws=DRAWS, rng_seed=BOOTSTRAP_SEED, schedule=SCHEDULE):
    entries = arms(schedule)
    size = len(unions)
    n = len(schedule.seeds)
    need(size>0 and all(z.shape==(len(entries),size) and np.isfinite(z).all() for z in vals.values()),
         "complete-finite-matched-aggregate-membership")
    ordered = {name:[i for i,row in enumerate(entries) if row["arm"]==name] for name in (*PLAIN,*FITTED)}
    random = np.random.Generator(np.random.PCG64(rng_seed))
    groups = random.multinomial(size,np.full(size,1./size),size=draws) / size
    seeds = random.multinomial(n,np.full(n,1./n),size=draws) / n
    method_rows = {name:{"mean":{k:float(v[indices].mean()) for k,v in vals.items()},
                        "seeds":[{"seed":entries[i]["seed"],"means":{k:float(v[i].mean()) for k,v in vals.items()}}
                                 for i in indices if entries[i]["seed"]!=0]} for name,indices in ordered.items()}
    comparison = {}
    for other in ("frozen_cosine","bm25","hybrid","permuted","query_blind"):
        diffs = {}
        for name,v in vals.items():
            delta = v[ordered["true"]]-v[ordered[other]]
            sampled = groups @ delta.T
            crossed = (sampled*seeds).sum(axis=1)
            q = lambda x:[float(t) for t in np.quantile(x,[.025,.975])]
            diffs[name] = {"mean":float(delta.mean()),"component_only_95":q(sampled.mean(axis=1)),
                           "crossed_component_fit_seed_95":q(crossed),
                           "per_paired_fit_delta":[float(t) for t in delta.mean(axis=1)],
                           "positive_paired_seeds":int(sum(delta.mean(axis=1)>0))}
        comparison[f"true_minus_{other}"]=diffs
    primary = comparison["true_minus_hybrid"]["strict_exclusive"]
    return {"scope":scope,"components":size,"questions":2*size,"same_query_token_twin_count":int(same_queries),
            "reference_support_union_fits_both_topk":{str(k):int(np.count_nonzero(unions<=k)) for k in KS},
            "methods":method_rows,"paired_comparisons":comparison,"draws":draws,"bootstrap_seed":rng_seed,
            "exploratory_practical_check":bool(primary["mean"]>=.05 and primary["crossed_component_fit_seed_95"][0]>0
                                               and primary["positive_paired_seeds"]>=4),
            "independent_test_source_admission":False}


def get_opts(args, role):
    prefix = "dev" if role == ROLES[0] else "test"
    z={name:getattr(args,prefix+"_"+name) for name in ("rank","rank_sha256","labels","twins","tokens")}
    need(all(x is not None for x in z.values()),"named-evaluation-role-paths-complete")
    return z


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--scope",choices=("dev","test","pooled"),required=True)
    for flag in ("handoff","selection","output"):
        p.add_argument("--"+flag,type=Path,required=True)
    for flag in ("handoff-sha256","stage-sha256","selection-sha256"):
        p.add_argument("--"+flag,required=True)
    for prefix in ("dev","test"):
        for flag in ("rank","labels","twins","tokens"):
            p.add_argument(f"--{prefix}-{flag}",type=Path)
        p.add_argument(f"--{prefix}-rank-sha256")
    a = p.parse_args()
    try:
        verify_stage(a.stage_sha256)
        source = handoff(a.handoff,a.handoff_sha256)
        selection = safe(a.selection,a.selection_sha256)
        validate_selection(selection,source,a.handoff_sha256,a.stage_sha256)
        roles = ROLES if a.scope=="pooled" else (ROLES[0 if a.scope=="dev" else 1],)
        opts = {r:get_opts(a,r) for r in roles}
        sealed = {r:open_rated(r,opts[r],source,a.handoff_sha256,a.stage_sha256,selection,a.selection_sha256) for r in roles}
        with_key = {r:open_key(r,opts[r],source,sealed[r]) for r in roles}
        need(all(x[1].isdisjoint(y[1]) for x,y in combinations(with_key.values(),2)),"pooled-roles-source-component-disjoint")
        part = [vectors(sealed[r],with_key[r][0]) for r in roles]
        vals = {name:np.concatenate([z[0][name] for z in part],axis=1) for name in part[0][0]}
        unions = np.concatenate([z[1] for z in part])
        report = aggregate(vals,unions,a.scope,sum(sealed[r].rank["same_query_token_twin_count"] for r in roles))
        bind = {r:{"rank_receipt_sha256":opts[r]["rank_sha256"],"rank_arrays_sha256":sealed[r].rank["ranking_sha256"],
                   **with_key[r][2]} for r in roles}
        doc={"study":"kam-multirc-e441-owner-grade-v1","protocol_sha256":PROTOCOL,"stage_sha256":a.stage_sha256,
             "handoff_sha256":a.handoff_sha256,"selection_sha256":a.selection_sha256,"roles":bind,
             "sealed_all_requested_rank_arrays_before_gold":True,"exact_test_source_floor_components":80,
             "qualified_test_components":79,"only_complete_original_sentence_inventories":True,
             "held_roles_entered_fit_or_selection":False,"predictions_identifiers_or_sentence_text_emitted":False,
             **report}
        fresh_owner(a.output)
        print(write_new(a.output/"aggregate.safe.json",encode(doc)))
    except (Stop, ValueError, KeyError, TypeError, OverflowError, OSError, RuntimeError):
        raise SystemExit("e441-owner-grade-custody-or-complete-rank-verification") from None


if __name__=="__main__":
    main()
