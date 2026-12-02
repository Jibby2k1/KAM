"""Count observable Q2 provenance reasons using only authenticated metadata envelopes."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json


ORIGINAL="e63bffb63d944a66abc3b4efa0781dcf282f47cb2f28ab9d37364ed54d0ae499"


def execute(root):
    registry=(root/"mature-metadata-identity.json").read_bytes()
    assert sha256(registry).hexdigest()==ORIGINAL
    archive=json.loads(registry)
    rules=archive["metadata_funnel_by_quarter"]
    prior_dates={}
    visible=[]
    for request in archive["individual_request_receipts"]:
        phase=request["phase"]
        if phase not in ("one-page-two-earliest-historical-revisions","one-page-identity-log-chain"):
            continue
        saved=(root/"metadata-private"/f"response-{request['attempt']:03d}.json").read_bytes()
        assert sha256(saved).hexdigest()==request["response_sha256"]
        row=json.loads(saved)["query"]
        if phase=="one-page-identity-log-chain":
            visible.append(row["logevents"])
        else:
            for page in row["pages"]:
                if page.get("revisions"):
                    prior_dates[page["title"]]=page["revisions"][0]["timestamp"][:10]
    # Execution checks all qualifying Q1 controls before Q2 and does not
    # skip any of these age+size cases before the visible title-log check.
    status_keys=("current_title_history_visible_pass","earliest_root_and_editorial_creation_log_mismatch",
                 "public_log_move_restore_or_import")
    first,rules_q2=rules["Q1"],rules["Q2"]
    q1=sum(first.get(k,0) for k in status_keys)
    q2=sum(rules_q2.get(k,0) for k in status_keys)
    assert q1==16 and q2==14 and archive["first_two_historical_and_cutoff_size_pass_by_quarter"]["Q2"]==q2
    assert rules_q2["fixed_history_priority_probed"]==archive["post_canonical_and_known_prior_local_upper_bound"]["Q2"]==54
    assert archive["unexamined_fixed_pool_counts"]["Q2"]==0
    cases=Counter()
    for logs in visible[q1:q1+q2]:
        creates=[r for r in logs if r.get("type")==r.get("action")=="create"]
        if not creates:
            cases["missing_public_creation_event"]+=1
        elif len(creates)>1:
            cases["multiple_public_creation_events"]+=1
        else:
            e=creates[0]
            if e["timestamp"][:10]==prior_dates[e["title"]]:
                cases["day_matches_earliest_root"]+=1
            else:
                cases["creation_day_disagrees_with_earliest_root"]+=1
    assert sum(cases.values())==14 and cases["day_matches_earliest_root"]==5
    return {"bound_scope":"all 54 Q2 post-canonical and known-prior groups and all 14 age+size survivors",
            "Q2_optimistic_final_group_ceiling":5,"Q2_minimum_final_groups":6,"Q2_minimum_metadata_groups":12,
            "reason_counts":dict(+cases),"observational_gate_is_not_a_claim_of_false_publisher_history":True,
            "receipt_sha256":ORIGINAL,"new_metadata_requests":0,"candidate_article_text_or_archive_loaded":False}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--original",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    with args.output.open("x") as f:
        f.write(json.dumps(execute(args.original),indent=2,sort_keys=True)+"\n")
