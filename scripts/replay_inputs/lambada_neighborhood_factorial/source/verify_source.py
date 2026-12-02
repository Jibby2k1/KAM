"""Independent E180 blinded roster, causal geometry, and role slot verification."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest,sha256
from itertools import product
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ABC=("a","b")


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def check(x,why):
    if not x:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def json_fingerprint(x):
    data=json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
    return sha256(data).hexdigest()


def verify_row(obj,rule):
    names=("center_a","center_b","neighbors_a","neighbors_b")
    fields=tuple(n+"_key_positions" for n in names)
    check(set(obj)=={"id","context","target",*fields},"No exact private blinded row schema")
    C=tuple(obj["context"])
    Y=tuple(obj["target"])
    source_n=len(C)
    extent=len(C)+len(Y)-1
    check(C and Y and all(type(t) is int and 0<=t<128256 for t in C+Y) and extent<=rule["physical_width_max"],
          "Invalid pinned token carrier")
    width=next(w for w in rule["context_widths"] if w>=extent)
    pad=width-extent
    point=tuple(range(source_n-1,extent))
    make_lookup={n:obj[n+"_key_positions"] for n in names}
    vectors={f:tuple(v) for f,v in make_lookup.items()}
    all_spans=set()
    for name,position in vectors.items():
        check(list(position)==sorted(set(position)) and
            all(type(i) is int and 0<=i<source_n-32 for i in position),"Ineligible key, order, or duplicate")
        check(not all_spans.intersection(position),"Four nominal treatment components overlap")
        all_spans.update(position)
        expected=(1,2) if name.startswith("center") else (6,)
        check(len(position) in expected,"Wrong exact key count")
    centers=[vectors["center_"+p] for p in ABC]
    check(len(centers[0])==len(centers[1]) and
          all(c==tuple(range(c[0],c[-1]+1)) for c in centers),"Nonphysical exact lexical centers")
    bins=[(source_n-1-c[-1])//16 for c in centers]
    check(bins[0]==bins[1],"Matched lexical center distances changed")
    match={}
    for c in ABC:
        center=vectors["center_"+c]
        expected=tuple(range(center[0]-3,center[0]))+tuple(range(center[-1]+1,center[-1]+4))
        options=[p for p in ABC if vectors["neighbors_"+p]==expected]
        check(len(options)==1,"Exactly one true source neighborhood per blind center")
        match[c]=options[0]
    check(set(match.values())==set(ABC),"Centers and neighbors are not a bijection")

    active_early=[]
    inverse={i:(i-pad if i>=pad else None) for i in range(width)}
    keys={i for i,v in inverse.items() if v is not None}
    recent={i for i,v in inverse.items() if v is not None and v>=source_n-32}
    for c,h in product(ABC,repeat=2):
        # Work on physical padded coordinates via the inverse positional map rather
        # than using the builder's closed form for causal term assembly.
        active={i for i in inverse if inverse[i] in set(vectors["center_"+c])|set(vectors["neighbors_"+h])}
        check(len(active)==6+len(centers[0]) and not recent.intersection(active),"Bad equal-count protected-key union")
        active_early.append(tuple(sorted(active)))
        for q_logical in point:
            q=pad+q_logical
            pivot={k for k in keys if (k<=q and k in active|recent)}
            check(q in pivot and (pivot-active)==(set(range(pad+source_n-32,q+1))) and
                     not any(k>=q+1 for k in pivot) and active<=pivot,
                  "Padding, old mask or future teacher-forcing leak")
    check(len(set(active_early))==4,"Active masks duplicate")
    return width,len(Y),match,len(centers[0]),bins[0]


def verify_objects(observations,truth,allow,receipt,rule):
    n=receipt["rows"]
    check(n==len(observations)==len(allow)==len(truth)==receipt["groups"],"Wrong exact source denominator")
    check(rule["minimum_fresh_groups"]<=n<=rule["maximum_fresh_groups"],"No frozen source admission")
    widths=Counter()
    maxes=Counter()
    counts=Counter()
    source_groups=set()
    bins=Counter()
    centers=Counter()
    roles=Counter()
    for i,(row,pin) in enumerate(zip(observations,allow,strict=True)):
        check(type(row["id"]) is int and row["id"]==i and json_fingerprint(row)==pin,"Unblinded or uncommitted wire row")
        w,t,match,ce,bi=verify_row(row,rule)
        item=truth[str(i)]
        check(set(item)=={"group","target_center","target_neighbors"} and type(item["group"]) is int and
              item["group"] not in source_groups and item["target_center"] in ABC and
              match[item["target_center"]]==item["target_neighbors"],"Private original source or geometry role mismatched")
        source_groups.add(item["group"])
        widths[w]+=1
        maxes[w]=max(maxes[w],t)
        counts[str(t)]+=1
        bins[str(bi)]+=1
        centers[str(ce)]+=1
        roles[(item["target_center"],item["target_neighbors"])]+=1
    width_summary=[{"ceiling":w,"rows":ct,"max_target_tokens":maxes[w]} for w,ct in sorted(widths.items())]
    batches=sum((ct+7)//8 for ct in widths.values())
    check(width_summary==receipt["width_buckets"] and dict(counts)==receipt["target_token_histogram"] and
          dict(bins)==receipt["center_distance_bin_counts"] and dict(centers)==receipt["center_width_counts"] and
          batches==receipt["b8_batches_per_mode"] and sum(int(t)*ct for t,ct in counts.items())==receipt["target_tokens"],
          "Source census and actual six-way wire diverge")
    return {"rows":n,"physical_b8_batches_per_mode":batches,"total_same_carrier_modes":6,
            "exact_four_distinct_equal_added_cardinality_masks_per_row":True,
            "teacher_forced_target_positions_and_causality_verified":True,
            "source_role_sidecar_and_components_exact":True,
            "blind_actual_records_by_role":{a+b:n for (a,b),n in sorted(roles.items())},
            "no_inference_or_scores_consumed":True,"raw_source_identifiers_and_tokens_exported":False}


def fixtures(rule):
    scores=[]
    for size,c0 in ((1,18),(2,17)):
        c1=c0+8
        b0=c0+size
        b1=c1+size
        a={"id":0,"context":list(range(75)),"target":[85,86,87],
           "center_a_key_positions":list(range(c0,b0)),"center_b_key_positions":list(range(c1,b1)),
           "neighbors_a_key_positions":list(range(c1-3,c1))+list(range(b1,b1+3)),
           "neighbors_b_key_positions":list(range(c0-3,c0))+list(range(b0,b0+3))}
        width,t,role,cs,bins=verify_row(a,rule)
        check((width,t,role,cs,bins)==(96,3,{"a":"b","b":"a"},size,3),"Generated balanced geometry shifted")
        for bad in (
            {**a,"neighbors_a_key_positions":[*a["neighbors_a_key_positions"][:-1],44]},
            {**a,"neighbors_b_key_positions":a["neighbors_a_key_positions"]},
            {**a,"center_b_key_positions":list(range(1,1+size))},
        ):
            try:
                verify_row(bad,rule)
            except ValueError:
                pass
            else:
                raise AssertionError("Generated bad late, unequal, or range mask passed")
        scores.append(size)
    return {"generated_center_widths":scores,"generated_scoped_negative_checks":6}


def main(args):
    rule=read(HERE/"protocol.json")
    demo=fixtures(rule)
    audit={**demo,"model_scores_opened":0,"HPG_calls":0}
    if args.source:
        source=args.source
        infer=source/"inference"
        scorer=source/"scorer"
        m=read(infer/"source-receipt.json")
        check(sha(infer/"source-receipt.json")==sha(scorer/"source-receipt.json") and
              m["source_census_sha256"]==sha(source/"source-census.json") and
              m["design_sha256"]==sha(HERE/"protocol.json"),"Frozen source stage receipt changed")
        for path,key in ((infer/"private-held.json","held_wire_sha256"),
                         (infer/"private-allowlist.json","allowlist_sha256"),
                         (scorer/"private-groups.json","group_map_sha256")):
            check(sha(path)==m[key],"Exact role or blinded source commitment differs")
        audit.update(verify_objects(read(infer/"private-held.json"),read(scorer/"private-groups.json"),
                                    read(infer/"private-allowlist.json"),m,rule))
        audit["source_receipt_sha256"]=sha(infer/"source-receipt.json")
    with args.output.open("x") as f:
        json.dump(audit,f,indent=2,sort_keys=True)
        f.write("\n")
    print("E180 independent source-only geometry verification passed.")


if __name__=="__main__":
    from argparse import ArgumentParser
    p=ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--output",type=Path,required=True)
    main(p.parse_args())
