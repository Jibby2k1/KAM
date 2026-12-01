#!/usr/bin/env python3
"""Verify exact aggregate scope, arithmetic and signed-metadata scheduling."""
from datetime import datetime
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results/general_benchmarks_evidence_loss"
KNOWN = {
    HERE / "cap-two-plan.json": "3e6a7dc91c5fac8570e3a00981d42ad8ff74e86389cd671533384b0ff9b9321e",
    HERE / "release-only-plan.json": "1542d79d8092e4b028668ffca7e3b0f70f608863fddf1f1f7943765011996a0e",
    RESULTS / "ld-debian-auxiliary-alternatives.json": "46d406e4abf0d52b089dc06ee5610c5a62e834c76c4568ced683119e2fa6ae14",
    RESULTS / "ld-debian-later-release-only-unconditional.json": "7a76183412eb5acb9f2a25a1ed1b3e52e15bd8de3b438450cfe609927f4e7f5b",
    RESULTS / "ld-debian-snapshot-main-source-expansion.json": "16cea9afecc1c16f0c93b9acaf209192405fb53dca2cd3d0290c6e7a38b0cba9",
}
RAW_FIELDS = {"case_id","target_group_id","sham_group_id","examples","common_query","common_prefill",
              "version_literals","labels","outcomes","predictions","query_rows","rows","raw_path"}
INDEX_PATHS = {"main/binary-amd64/Packages.xz","main/source/Sources.xz"}


def scope(value):
    if isinstance(value, dict):
        assert not RAW_FIELDS & set(value)
        for leaf in value.values():
            scope(leaf)
    elif isinstance(value,list):
        for leaf in value:
            scope(leaf)
    elif isinstance(value,str):
        assert not any(word in value for word in ("/private/","/Users/","/blue/"))
        assert not re.search(r"(?:^|\n)(Package|Version|Architecture):\s",value)


def load(path, *, audit=True):
    content=path.read_bytes()
    assert sha256(content).hexdigest()==KNOWN[path]
    value=json.loads(content)
    if audit:
        scope(value)
    return value


def controls(row):
    return {"envelope:"+row["inrelease_sha256"]} | {"index:"+item["sha256"] for item in row["indexes"].values()}


def check_cap_two(plan, receipt):
    setup=plan["same_capture_multirecord_option"]
    result=receipt["same_capture_multirecord_option"]
    assert receipt["original_gate_preserved"] and receipt["additional_source_bytes_downloaded"]==0
    assert receipt["plan_sha256"]==KNOWN[HERE/"cap-two-plan.json"]
    assert setup["fixed_edges"]==[1,3,5,7,9,11] and setup["maximum_records_per_group"]==2
    assert result["verified_double_capable_family_hall_checks"]==2**6-1
    assert result["exact_uniform_double_family_allocation_verified"]
    assert result["exact_disjoint_double_capable_family_ceiling_per_block"]==16
    assert result["double_capable_uniform_witness_typed_records_per_block"]==32
    assert result["binding_subset_maximum_record_supply"]==504
    assert result["mixed_one_or_two_record_necessary_uniform_upper_bound"]==504//6
    assert 504<6*setup["total_distinct_stable_typed_background_records_per_block"]
    assert not result["certified_sufficient_for_128_distinct_records"]


def cost(names,pairs,pins,inventory):
    chosen={}
    for key in names:
        for time in pairs[key]:
            for code in ("sid","trixie"):
                for item in pins[time,code]["indexes"].values():
                    digest,value=item["sha256"],item["bytes"]
                    assert chosen.get(digest,value)==value
                    chosen[digest]=value
    kept={digest:value for digest,value in chosen.items() if digest not in inventory}
    return len(kept),sum(kept.values()),len(chosen)-len(kept)


def check_release_only(plan, receipt, main):
    assert receipt["plan_sha256"]==KNOWN[HERE/"release-only-plan.json"]
    assert receipt["retained_old_edges_one_based"]==[1,7]==plan["retained_old_edges_one_based"]
    known=main["authentication_and_acquisition"]["capture_import_and_signed_release_pins"]
    old={(item["requested_import"],item["codename"]):item for item in known}
    inventory={pin["sha256"] for row in known for pin in row["indexes"].values()}
    allowance=receipt["official_authority_keys_sha256_and_fingerprints"]
    fingerprints={key["fingerprint"] for key in allowance.values()}
    raw=receipt["signed_release_pins"]
    pins={(row["requested_import"],row["codename"]):row for row in raw}
    assert len(raw)==len(pins)
    for row in raw:
        assert row["signers"] and all(item["primary_fingerprint"] in fingerprints for item in row["signers"])
        assert datetime.fromisoformat(row["signed_release_date"]).strftime("%Y%m%dT%H%M%SZ")<=row["effective_import"]
        assert set(row["indexes"])==INDEX_PATHS
    timeline=main["plan"]["plan_time_groups"]["evaluation"]
    disallowed,old_imports,old_dates=set(),set(),set()
    for n in (1,7):
        first,second=[old[time,"trixie"] for time in timeline[n-1:n+1]]
        control=controls(first)
        assert control==controls(second) and not control & disallowed
        disallowed.update(control)
        for time in timeline[n-1:n+1]:
            old_imports.add(old[time,"sid"]["effective_import"])
            old_dates.add(old[time,"sid"]["signed_release_date"])
    pairs=plan["primary_candidate_utc_cutoff_pairs"]|plan["reserve_candidate_utc_cutoff_pairs"]
    dispositions={}
    accepted=[]
    for name,(left,right) in pairs.items():
        a,b=pins[left,"trixie"],pins[right,"trixie"]
        if controls(a)!=controls(b):
            dispositions[name]="trixie_evidence_changes_within_pair"
            continue
        assert not controls(a)&disallowed
        a0,a1=pins[left,"sid"],pins[right,"sid"]
        assert a0["effective_import"]==a["effective_import"] and a1["effective_import"]==b["effective_import"]
        assert a0["effective_import"]<a1["effective_import"] and a0["signed_release_date"]<a1["signed_release_date"]
        assert not {a0["effective_import"],a1["effective_import"]}&old_imports
        assert not {a0["signed_release_date"],a1["signed_release_date"]}&old_dates
        accepted.append(name)
        dispositions[name]="passes_individual_authenticated_checks"
    assert dispositions==receipt["fixed_candidate_pair_disposition"]
    outcomes=[]
    for n in range(5):
        for chosen in combinations(sorted(accepted),n):
            used,sid_dates,latest=set(),set(),None
            for pair in sorted(chosen,key=lambda name:pairs[name][0]):
                left,right=pairs[pair]
                group=controls(pins[left,"trixie"])
                a0,a1=pins[left,"sid"],pins[right,"sid"]
                dates={a0["signed_release_date"],a1["signed_release_date"]}
                if used&group or dates&sid_dates or latest and a0["effective_import"]<=latest:
                    break
                used.update(group)
                sid_dates.update(dates)
                latest=a1["effective_import"]
            else:
                objects,burden,shared=cost(chosen,pairs,pins,inventory)
                outcomes.append((chosen,objects,burden,shared))
    for key,cap in (
        ("exact_identity_compatible_maximum",4_000_000_000),
        ("original_budget_choice",plan["original_remaining_index_cap_bytes"]),
        ("description_charged_choice",plan["description_pilot_charged_conservative_index_cap_bytes"]),
    ):
        names,n,size,dedup=min((row for row in outcomes if row[2]<=cap),
                               key=lambda row:(-len(row[0]),sum(i.startswith("R") for i in row[0]),row[2],row[0]))
        result=receipt["schedule_budget_results"][key]
        assert (list(names),n,size,dedup)==(result["planned_ids"],result["new_signed_indexes"],
                                         result["new_signed_index_bytes"],result["index_identities_reused_from_verified_inventory"])
        assert len(names)==3 and not result["full_four_pair_schedule_passed"]
        assert result["full_four_pair_schedule_new_signed_bytes"] is None
    actual=receipt["signed_metadata_transfer"]
    assert actual["index_catalog_download_bytes"]==0
    assert actual["actual_body_bytes"]<=actual["total_response_header_and_body_bytes"]<=4_000_000
    assert not receipt["actual_full_schedule_index_cost_available"]


def main():
    cap=load(RESULTS/"ld-debian-auxiliary-alternatives.json")
    release=load(RESULTS/"ld-debian-later-release-only-unconditional.json")
    check_cap_two(load(HERE/"cap-two-plan.json"),cap)
    check_release_only(load(HERE/"release-only-plan.json"),release,
                       load(RESULTS/"ld-debian-snapshot-main-source-expansion.json",audit=False))
    print(json.dumps({
        "protocol":"kam-debian-release-negative-public-verification-v1",
        "exact_immutable_plan_and_receipt_digests_verified":True,
        "cap_two_record_supply_bound_reproduced":504,
        "release_only_signed_index_schedule_reproduced":True,
        "release_only_later_pairs_matching_all_original_identity_rules":3,
        "raw_cases_or_model_outcomes_in_public_receipts":0,
    },sort_keys=True,indent=2))


if __name__=="__main__":
    main()
