"""Independent aggregate-only disjoint-cover and witness arithmetic checks."""

from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json


FLOORS=("0","1/10")
BUDGETS=("1/2","253/200","2")
COVERS={"hash8":8,"hash32":32,"cancellation8":8}


def require(x):
    if not x:
        raise ValueError("e621-invalid-disjoint-safe-receipt")


def verify(x, expected=None):
    ng=x["pairs"]
    require(ng>0 and x["endpoints"]==2*ng and set(x["covers"])==set(COVERS))
    if expected is not None:
        require((ng,x["full_comparison_count"],x["source_signed_key_rows"],x["dimensions"])==expected)
    checked={}
    for name,cover in x["covers"].items():
        width=COVERS[name]
        require(cover["disjoint_full_cover_passed"] and
                cover["block_count"]==(ng+width-1)//width and cover["blocks_with_exact_direction"]<=cover["block_count"])
        for f in FLOORS:
            for b in BUDGETS:
                cell=cover["floors"][f][b]
                tab=cell["block_size_lower_histogram"]
                require(all(type(s) is type(low) is type(n) is int and 0<=low<=s<=width and s>0 and n>0
                            for s,low,n in tab))
                require(len({(s,l) for s,l,count in tab})==len(tab) and sum(s*n for s,_,n in tab)==ng
                        and sum(n for _,_,n in tab)==cover["block_count"])
                result=sum(low*n for _,low,n in tab)
                require(result==cell["cap_sum_lower"])
                checked[name,f,b]=result
    for f in FLOORS:
        nested=0
        for b in reversed(BUDGETS):
            v=x["floors"][f][b]
            l0,u0=v["inherited_e617_error_lower"],v["inherited_e617_error_upper"]
            strongest=max(checked[name,f,b] for name in COVERS)
            require(v["disjoint_cover_error_lowers"]=={name:checked[name,f,b] for name in COVERS}
                    and v["largest_cover_lower"]==strongest and v["combined_error_lower"]==max(l0,strongest))
            require(v["strictly_improved_lower"]==(strongest>l0))
            nested=max(nested,v["combined_error_lower"])
            best=v["new_primal_candidate_error_upper"]
            name=v["new_primal_witness"]
            options=[]
            for id_,row in x["exact_shared_candidate_checks"].items():
                if row["status"]!="exact_shared_single_candidate_original_comparisons":
                    continue
                require(row["original_endpoints_verified"]==2*ng and F(row["norm_squared_exact"])<=F(row["budget"])**2
                        and 0<F(row["rational_shrink_exact"])<=1
                        and all(0<=j<=ng for j in row["whole_twin_errors_both_floors"].values()))
                if F(row["budget"])<=F(b):
                    options.append((row["whole_twin_errors_both_floors"][f],id_))
            if options:
                require(best==min(z for z,_ in options) and (best,name) in options)
            else:
                require(name is None and best is None)
            upper=min(c for c in (u0,best,ng) if c is not None)
            require(v["combined_error_upper"]==upper and v["combined_nested_budget_error_lower"]==nested<=upper
                    and v["strictly_improved_upper"]==(u0 is None or upper<u0))
    return {"independent_aggregate_replay_passed":True,"pairs":ng,"covers":len(COVERS),
            "fixed_budget_margin_cells":len(BUDGETS)*len(FLOORS),"no_native_rows_read":True}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("safe",type=Path)
    p.add_argument("--sha256",required=True)
    a=p.parse_args()
    body=a.safe.read_bytes()
    require(sha256(body).hexdigest()==a.sha256)
    value=json.loads(body)
    require(value["study"]=="kam-e621-conditionalqa-disjoint-partial-capacity-v1"
            and value["status"]=="complete_fixed_label_conditioned_brackets"
            and value["e617_aggregate_sha256"]=="c888b265e2b4513b12f6558d95321e9edbc36c2ff963777a2741da4efd194dba"
            and value["protocol_sha256"]=="afecacd7a6dfead1bf3280789803822ac61e1c8b8f49673ffbcdcb523dcf36b0"
            and value["no_rows_features_matrices_scores_or_partitions_emitted"] is True)
    print(json.dumps(verify(value,(401,13140,6436,384)),sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
