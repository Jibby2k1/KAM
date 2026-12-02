"""Verify generated-only source/outcome custody and the aligned first drift."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent


def digest(name):
    return sha256((ROOT/name).read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT/name).read_bytes())


def verify():
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        pin, rel=line.split("  ",1)
        assert digest(rel)==pin, rel
    source="source"
    path="receipts"
    t=read(path+"/terminal.json")
    assert t["status"]=="generated-only-complete" and t["previous_e182_protocol_stop_unchanged"]
    assert not t["held_wire_opened"] and not t["native_input_interface"] and not t["default_dispatch_observed"]
    assert t["protocol_sha256"]==digest(source+"/DIAGNOSTIC_PROTOCOL.md")
    assert t["cpu_fixture_sha256"]==digest(source+"/diagnostic-cpu.json")
    early={}
    for item in t["early_uninstrumented_receipts"]:
        name=path+"/"+item["file"]
        assert digest(name)==item["sha256"]
        result=read(name)
        early[result["assignment"][-1],result["lane"],result["mode"]]=result["uninstrumented"]
    assert len(early)==18
    totals=Counter()
    for item in t["receipts"]:
        name=path+"/"+item["file"]
        assert digest(name)==item["sha256"]
        trace=read(name); lane=trace["lane"]
        assert len(trace["result"]["views"])==3
        for mode,case in trace["result"]["views"].items():
            assert case["attribution_usable"] and case["logical_alignment_exact"] and case["original_visible_support_order_and_positions_exact"]
            assert case["physical_shape"]==[4,64] and case["compact_shape"]==[4,40]
            flags=("compact_repeat_raw_exact","physical_repeat_raw_exact","compact_traced_logits_raw_exact",
                   "physical_traced_logits_raw_exact","masked_input_keys_mutation_raw_exact")
            assert all(case[k] for k in flags)
            first=next(x for x in case["sites"] if x["changed_numeric_coordinates"])
            assert first["site"]==case["first_numeric_observed_drift"]=="layer.00.k_projection"
            assert first["max_abs"]==.0625 and .250<first["changed_raw_bits"]/first["coordinates"]<.252
            here=early[trace["assignment"][-1],lane,mode]
            assert here==case["original_outcome"]
            totals[lane,"argmax"]+=here["argmax_disagreements"]
            totals[lane,"failure"]+=int(not here["original_combined_pass"])
            totals[lane,"targets"]+=here["target_count"]
    assert totals["default_sdpa","argmax"]==8 and totals["forced_math_sdpa","argmax"]==9
    assert all(totals[l,"failure"]==7 and totals[l,"targets"]==90 for l in ("default_sdpa","forced_math_sdpa"))
    print("Verified 24 sealed receipts, 18 matched traces, both GPU lane diagnostics, and first K-projection drift.")


if __name__=="__main__":
    verify()
