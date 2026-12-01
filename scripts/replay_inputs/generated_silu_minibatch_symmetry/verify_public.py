#!/usr/bin/env python3
"""Verify all generated composition results and exact binary-rational first-step evidence."""
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULT=ROOT.parents[2]/"results/general_benchmarks_evidence_loss/ld-generated-silu-minibatch-symmetry.json.gz"
PRIOR=ROOT.parent/"generated_silu_binding_signal"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    publication=read(ROOT/"publication-manifest.json")
    assert publication["byte_exact_repeat"]
    for name,expected in publication["manifests_and_programs"].items():
        assert digest(ROOT/name)==expected
    compressed=RESULT.read_bytes()
    assert sha256(compressed).hexdigest()==publication["compressed_public_aggregate_sha256"]
    raw=gzip.decompress(compressed)
    assert sha256(raw).hexdigest()==publication["exact_generated_raw_aggregate_sha256"]
    a=json.loads(raw)
    lock=read(ROOT/"lock.json")
    assert a["lock_sha256"]==digest(ROOT/"lock.json")
    assert lock["runner_sha256"]==digest(ROOT/"run.py") and lock["protocol_sha256"]==digest(ROOT/"protocol.json")
    assert lock["source_deps_sha256"]=={"binding":digest(PRIOR/"gradient_scale/run.py"),"zero":digest(PRIOR/"zero_symmetry/run.py")}
    assert a["exact_zero_whole_quartet_controls_all_pass"] and a["generated_only"] and lock["generated_only"]
    assert a["nonzero_manual_autograd_max_absolute_discrepancy"]<1e-13
    assert lock["epochs"]==24 and lock["steps"]==96 and lock["views_per_epoch"]==192 and lock["views_per_update"]==48
    assert len(a["first_step"])==18 and len(a["learning_cells"])==48
    for row in a["first_step"]:
        moments=list(map(Fraction,row["exact_signed_moment"]))
        expected=sqrt(sum(float(value)**2 for value in moments))
        assert isclose(row["signed_linear_moment_l2"],expected)
        assert row["actual_grouped_readout_gradient_l2"]==0 and row["exact_moment_nonzero"]==any(moments)
        assert row["positive_count"]+row["negative_count"]==48
        if row["mode"] in ("whole_quartets","equal_class_shuffle"):
            assert row["positive_count"]==row["negative_count"]==24
        assert row["actual_grouped_input_gradient_l2"]==0 if row["mode"]=="whole_quartets" else row["actual_grouped_input_gradient_l2"]>0
        assert row["grouped_minus_mathematical_gradient_max_abs"]<1e-13
    for row in a["learning_cells"]:
        if row["mode"]=="whole_quartets" and row["scale"]==0:
            assert row["largest_gradient_seen"]==0 and set(row["input_weight_norm_by_age"].values())=={0.0}
            assert all(c["complete"]==c["multiview_parity_positive"]==0 for age in row["curves"].values() for c in age.values())
    for optimizer,results in a["by_optimizer"].items():
        for mode,panels in results.items():
            for panel,status in panels.items():
                exact_mode="whole_quartets" if mode=="whole_quartets_tiny_perturbation" else mode
                scale=1e-16 if mode=="whole_quartets_tiny_perturbation" else 0
                rows=[cell["curves"]["96"][panel] for cell in a["learning_cells"] if cell["optimizer"]==optimizer and cell["mode"]==exact_mode and cell["scale"]==scale]
                assert len(rows)==6
                for key in ("complete","multiview_parity_positive","multiview_parity_sign_above_readout_roundoff"):
                    assert [row[key] for row in rows]==status[key] and sum(status[key])==status[key+"_total"]
    print("Generated minicurriculum, exact zero gradient and separate projected vs raw endpoints verified.")


if __name__=="__main__":
    assert __debug__
    main()
