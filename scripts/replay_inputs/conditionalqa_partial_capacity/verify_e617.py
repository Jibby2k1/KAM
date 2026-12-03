"""Read only a completed safe E617 receipt and verify its exact report arithmetic."""

from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path


BUDGETS=(F(0),F(2,5),F(1,2),F(3,4),F(253,200),F(2),F(3))
FLOORS=(F(0),F(1,10))


def verify(ok):
    if not ok:
        raise ValueError("inconsistent-e617-aggregate")


def prefix(deficit, count, endpoints):
    prev,at=map(F,endpoints)
    verify(0<=prev<=at and ((prev<deficit<=at) if count else deficit<=0 and prev==at==0))


def compare(result,expected=None):
    n=result["pairs"]
    verify(type(n) is int and n>0 and result["endpoints"]==2*n)
    if expected is not None:
        verify((n,result["exclusive_comparisons"],result["original_signed_key_rows"])==expected)
    verify(set(result["floors"])=={str(x) for x in FLOORS})
    admissible={label for label,t in result["trials"].items()
                if t["status"]=="outward_enclosed_nonnegative_integer_direction"}
    for floor in FLOORS:
        previous=n
        old_upper=n
        level=result["floors"][str(floor)]
        verify(set(level)=={str(x) for x in BUDGETS})
        for budget in BUDGETS:
            row=level[str(budget)]
            lower=row["certified_error_lower_after_budget_nesting"]
            upper=row["constructive_error_upper"]
            verify(0<=lower<=previous and (upper is None or lower<=upper<=old_upper))
            if upper is not None:
                old_upper=upper
            previous=lower
            verify(F(row["lower_certificate_budget"])>=budget and
                   level[row["lower_certificate_budget"]]["combined_error_lower"]==lower)
            if row["identity_unique_zero_residual_exact"]:
                verify(budget==0 and upper==lower==result["identity_strict_whole_twin_errors"][str(floor)])
            if row["upper_witness"]=="identity":
                verify(upper==result["identity_strict_whole_twin_errors"][str(floor)])
            elif row["upper_witness"] is not None:
                ray=result["exact_ray_witnesses"][row["upper_witness"]]["budgets"][row["upper_witness_budget"]]
                verify(F(row["upper_witness_budget"])<=budget and F(ray["certified_squared_norm_exact"])<=budget**2
                       and upper==ray["strict_whole_twin_errors"][str(floor)])
            trial=row["trial_count_lower"]
            verify(set(trial)==admissible)
            forced=row["individually_forced_union"]
            bounds=[forced]
            for name,x in trial.items():
                plain,aware,extra=x["plain_lower"],x["forced_aware_lower"],x["remaining_twins_lower"]
                d=F(x["global_deficit_lower_exact"])
                prefix(d,plain,x["plain_prefix_at_one_fewer_and_required_exact"])
                prefix(d-F(x["sum_known_failures_signed_upper_exact"]),extra,
                       x["remaining_prefix_at_one_fewer_and_required_exact"])
                verify(max(plain,forced)<=aware==forced+extra<=n and x["individually_forced_twins"]<=forced)
                bounds.append(aware)
            proposed=row["certified_minimum_error_lower"]
            verify(proposed==max(bounds) and row["combined_error_lower"]>=proposed)
    return {"exact_prefix_and_capacity_report_verified":True,"pairs":n,"budgets":len(BUDGETS),"floors":len(FLOORS),
            "enclosed_trials":len(admissible),"no_rows_or_scores_read":True}


def main():
    args=ArgumentParser(description=__doc__)
    args.add_argument("receipt",type=Path)
    args.add_argument("--sha256",required=True)
    a=args.parse_args()
    raw=a.receipt.read_bytes()
    verify(sha256(raw).hexdigest()==a.sha256)
    value=json.loads(raw)
    verify(value["study"]=="kam-e617-conditionalqa-whole-twin-norm-errors-v1"
           and value["status"]=="complete_scoped_count_bounds"
           and value["e612_aggregate_sha256"]=="d6f316ed48ab797d485b5a49efcb5c54f22a1f91b5d4715722318f4f26432cba"
           and value["protocol_sha256"]=="a472d6afbed3b736dc8ded4c347defbb72f31f56341dec83a8b93f6b68b4fc83"
           and value["rank_unconstrained_label_conditioned_only"] is True)
    print(json.dumps(compare(value,(401,13140,6436)),sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
