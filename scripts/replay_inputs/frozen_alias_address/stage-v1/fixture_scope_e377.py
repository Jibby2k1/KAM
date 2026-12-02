"""Generated-only source validation and exact finite development decision fixtures."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile

import numpy as np

from development_e377 import calibration_gate, private_array
from source_e377 import (array_pin, glossary_controls, literal_role, parse_row,
                         project_development, row_digests, write_array)


def fail(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("expected a bounded control to stop")


def roster_fixture():
    names = [(i,f"k{k}") for i in range(5) for k in range(4)]
    def cells(true,sham):
        def one(n):
            return {"rows":2304,"base_contexts":144,"strict_complete_16":n/144}
        return [dict(seed=i,family=k,status="development_complete",results={
            "ancestor_parameters_raw_exact":True,"final_wire_materialized":False,
            "old_ancestor_held_touched":False,"symbolic_source_oracle_exact":1.,
            "answer_calibration":{"true_address_nativeV":one(t),"nonrequested_address_nativeV":one(s)}})
                for (i,k),t,s in zip(names,true,sham,strict=True)]
    good=cells([130]*20,[29]*20)
    result=calibration_gate(good,names)
    assert result["native_value_calibration_gate_passed"]
    assert result["final_materialization_authorized"] is False and result["passing_seed_count"]==5
    assert not calibration_gate(cells([130]*20,[30]*20),names)["native_value_calibration_gate_passed"]
    bad=deepcopy(good)
    bad[0]["results"]["answer_calibration"]["true_address_nativeV"]["strict_complete_16"]=0.95
    fail(lambda:calibration_gate(bad,names))
    fail(lambda:calibration_gate(good[1:],names))
    fail(lambda:calibration_gate(good[1:]+good[:1],names))
    fail(lambda:calibration_gate(good[:10]+good[9:19],names))
    assert not calibration_gate(cells([144]*12+[125]*8,[0]*20),names)["native_value_calibration_gate_passed"]
    return {"complete_gate_accepts_only_paired_integer_counts":True,"insufficient_gap_rejected":True,
            "insufficient_favorable_seeds_rejected":True,"no_gate_can_unlock_final_carriers":True,
            "missing_reordered_and_duplicated_grid_rejected":True}


def main():
    fail(lambda:literal_role("final_literal"))
    fail(lambda:literal_role("held"))
    canary=literal_role("canary")
    a,b=glossary_controls(canary)
    row=a.wire.reshape(-1,48)[0].copy()
    row[39]=row[38]
    fail(lambda:parse_row(row,glossary=True))
    assert not row_digests(a.wire)&row_digests(b.wire)
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)
        fit=literal_role("probe_fit")
        fail(lambda:project_development(path/"rejected",{},{"injected_ancestor":row_digests(fit.wire[:1])}))
        assert not (path/"rejected").exists()
        sample=np.arange(8,dtype=np.int16)
        write_array(path/"probe.npy",sample)
        assert np.array_equal(private_array(path/"probe.npy",array_pin(sample)),sample)
        fail(lambda:private_array(path/"probe.npy","0"*64))
    result={"study":"kam-e377-generated-independent-custody-fixture",
            "no_input_parent_or_checkpoint_file_opened":True,
            "refused_old_held_and_own_final_factory":True,"symmetric_gloss_no_duplicate_rows":True,
            "glossary_bad_delimiter_rejected":True,"injected_prior_overlap_refused_prewrite":True,
            "private_array_sha_mismatch_rejected":True,**roster_fixture()}
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
