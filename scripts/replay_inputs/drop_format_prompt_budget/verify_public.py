"""Verify the completed E153 count-only package and generated scoring fixture."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parent


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def main():
    m=read(ROOT/"publication-manifest.json")
    paths={str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()}
    assert paths==set(m["sha256"])|{"publication-manifest.json"}
    assert all(sha(ROOT/p)==v for p,v in m["sha256"].items())
    s=ROOT/"source"
    stage=s/"stage-v1"
    r=ROOT/"receipts"
    p=read(stage/"protocol.json")
    seal=read(stage/"source-seal.json")
    ack=read(r/"provenance.json")
    indep=read(r/"independent-prep.json")
    tracing=read(r/"trace-fixture.json")
    stage_sha=r/"stage-SHA256SUMS"
    assert sha(stage_sha)==ack["internal_sha256sums"] and sha(stage/"source-seal.json")==ack["source_seal_sha256"]
    assert sha(s/"preparation-lock.json")==ack["preparation_lock_sha256"] and sha(r/"independent-prep.json")==ack["independent_prep_sha256"]
    assert not ack["remote_stage_written"] and not ack["gpu_runs_started"]
    assert set(p["wording"])=={"short","numeric"} and (p["prefix"],p["decode"],p["batch"])==(32,96,8)
    assert p["gates"]["base_numeric96_official_floor"]==.25 and p["gates"]["base_numeric96_signed_floor"]==.2
    assert seal["full_E144_components_excluded"]==280 and not seal["timing_benchmark_component_overlap"]
    assert not seal["new_rows_overlapping_previous_normalized_question"] and not seal["hidden_publisher_test_opened"]
    assert not seal["gold_present_in_inference_stage"] and not seal["sealed_model_output_rows"]
    assert p["official_scorer_sha256"]==sha(stage/"official_drop.py")
    assert p["signed_parser_sha256"]==sha(s/"numeric_diagnostic.py")
    assert indep["benchmark_and_timing_B8_batches_identical_across_wordings"] and indep["number_only_length_increment_tokens"]==21
    assert tracing["legacy_exact_generation_parity_by_cap"]=={"32":8,"96":8}
    assert tracing["both_eos_id_identities_verified"] and tracing["synthetic_eos_steps_cover_32_and_96_boundaries"]
    for line in stage_sha.read_text().splitlines():
        pin,name=line.split()
        if name in ("timing-prompts.json","benchmark-prompts.json"):
            prefix=name.split("-",1)[0]
            assert not(stage/name).exists() and pin==seal["panels"][prefix]["sha256"]
            assert pin==indep["source_and_local_gold_reproduced_bytewise"][name]
        else:
            assert sha(stage/name)==pin
    assert seal["scorer_gold_sha256"]==indep["source_and_local_gold_reproduced_bytewise"]["local_only_gold"]
    assert not(stage/"gold.json").exists()
    assert m["status"] == "verified-complete-count-only"
    aggregate = read(r/"aggregate.json")
    terminal = read(r/"terminal.json")
    timing = read(r/"timing-admission.json")
    completed = read(r/"completion-audit.json")
    pins = completed["commitments"]
    assert pins["aggregate"] == sha(r/"aggregate.json")
    assert pins["terminal"] == sha(r/"terminal.json") == aggregate["raw_terminal_sha256"]
    assert pins["timing"] == sha(r/"timing-admission.json") == terminal["timing_admission_sha256"]
    assert pins["outputs"] == terminal["private_output_sha256"]
    assert pins["source_seal"] == sha(stage/"source-seal.json")
    assert aggregate["protocol_sha256"] == terminal["protocol_sha256"] == seal["protocol_sha256"]
    assert completed["independent_official_evaluate_json_per_cell"]
    assert completed["matched_aggregate_architecture_cell_means"]
    assert completed["private_rows_exported"] == aggregate["private_rows_exported"] == 0
    assert aggregate["held_components"] == 128
    assert completed["checkpoint_cells_checked"] == dict.fromkeys(("short32","short96","numeric32","numeric96"), 7)
    assert completed["whole_prompt_token_fingerprints"] == {"benchmark":256,"timing":48}
    assert completed["numeric_caps_exact"] == dict.fromkeys(("by_tokens","by_decoded_text","stopped_by_eos_at_both_caps"), 896)
    assert completed["aggregate_stops"]["short32"]["budget"] == 424
    assert completed["aggregate_stops"]["short96"]["budget"] == 6
    assert len(timing["checkpoints"]) == completed["checkpoint_count"] == terminal["completed_benchmark_checkpoints"] == 7
    assert completed["accounting"] == {"job":53725583,"state":"COMPLETED","exit_code":"0:0",
                                        "elapsed_s":385,"limit_min":60,"gpus":1,"partition":"hpg-rtx6000"}
    assert timing["go"] and completed["timing"]["passed"] and timing["projected_all_in_s"] <= p["timing"]["allow_max_s"]
    assert timing["main_b8_batches"] == completed["timing"]["held_b8_batches"] == 224
    cfg = completed["common_effective_stop_config"]
    assert cfg["effective_eos_ids"] == [128001,128009] and cfg["pad_token_id"] == 128001
    assert all(row["effective_stop_config"] == cfg for row in timing["checkpoints"].values())
    assert set(pins["outputs"]) == set(timing["checkpoints"]) == set(aggregate["checkpoint_results"])
    a = aggregate["paired_summary"]
    for arm in a["arms"].values():
        assert arm["cells"]["numeric32"] == arm["cells"]["numeric96"]
        assert all(v == 0 for v in arm["contrasts"]["numeric_extension"]["mean"].values())
        assert arm["contrasts"]["short_extension"]["mean"]["official_em"] == 0
        assert arm["contrasts"]["short_extension"]["mean"]["official_f1"] > 0
    assert a["untouched_competence_passed"] and a["untouched_wording96_passed"]
    assert not a["untouched_numeric_extension_passed"] and a["fixed_architecture_decision"] == "inconclusive"
    gap = a["fixed_numeric96_kam_minus_dot"]
    bound = p["gates"]["fixed_architecture_effect_margin"]
    lo,hi = gap["intervals"]["official_em"]
    assert lo < -bound < gap["mean"]["official_em"] < bound < hi
    if "--scorer-fixture" in sys.argv:
        with TemporaryDirectory() as d:
            artifact=Path(d)/"check.json"
            subprocess.run([sys.executable,"-B",str(s/"score_local.py"),"--fixture","--output",str(artifact)],check=True)
            assert sha(artifact)==sha(r/"scorer-fixture.json")
    print("Verified E153 source pins, 28 score cells, EOS parity and final gate receipts.")


if __name__=="__main__":
    main()
