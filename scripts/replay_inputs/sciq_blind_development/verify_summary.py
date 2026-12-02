"""Recompute the public qualification decision from safe contingency counts."""

from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
raw = (HERE/"aggregate.safe.json").read_bytes()
assert sha256(raw).hexdigest() == "2be3774eb9490821d90bdadc14ae43e16a1a755e0c7c57a499a3b17475d5fef6"
result = json.loads(raw)
assert result["role"] == "validation" and result["pairs"] == 48
assert not any(result[k] for k in ("test_responses_or_truth_reads","model_calls","cluster_transfers","new_native_answer_reads"))
assert result["both_blind_packet_mappings_verified"] and result["existing_validation_truth_role_reads"] == 1
for condition, table in result["gate_contingency_reviewer_a_b"].items():
    assert sum(table.values()) == result["pairs"]
    for reviewer, position in (("a",0),("b",1)):
        assert sum(n for flags,n in table.items() if flags[position] == "1") == result["accepted_counts_by_reviewer"][reviewer][condition]
    if condition == "pair":
        assert table["11"] == result["joint_accepted_pairs"]
for condition, flags in result["boolean_contingency_by_condition_and_field"].items():
    for name, table in flags.items():
        assert sum(table.values()) == result["pairs"]
        assert sum(table.get(k,0) for k in ("00","11")) == result["field_agreement_counts"][condition][name]
decision = "development_semantic_capacity_qualified" if result["joint_accepted_pairs"] >= result["joint_acceptance_floor"] else "development_semantic_capacity_stop"
assert decision == result["status"]
print(f"{result['joint_accepted_pairs']}/{result['pairs']}, floor {result['joint_acceptance_floor']}, {decision}")
