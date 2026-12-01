"""Verify the sealed E144 source and terminal result without reading any dataset row."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def main():
    pub=load(HERE/"publication-manifest.json")
    known=pub["sha256"]
    seen={str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file()}
    assert seen==set(known)|{"publication-manifest.json"}
    assert all(digest(HERE/x)==value for x,value in known.items())
    assert pub["experiment"]=="E144" and pub["status"]=="completed"
    stage=HERE/"source"/"stage-v1"
    r=HERE/"receipts"
    prep=load(r/"stage-attestation.json")
    p=load(stage/"protocol.json")
    seal=load(stage/"source-seal.json")
    t=load(r/"hpg-cpu-readiness-v2.json")
    overlap=load(r/"fit-overlap-hpg.json")
    assert digest(r/"stage-SHA256SUMS")==prep["staged_sha256sums"]
    assert digest(stage/"source-seal.json")==prep["source_seal_sha256"]
    assert digest(r/"hpg-cpu-readiness-v2.json")==prep["cpu_readiness_sha256"]
    assert digest(r/"fit-overlap-hpg.json")==prep["fit_overlap_sha256"]
    assert seal["scorer_gold_sha256"]==prep["private_gold_sha256"]
    assert prep["independent_materialization_byte_matches"]==5
    assert not t["gpu_execution"] and not t["model_load_called"] and not t["gold_present"]
    assert t["adapter_shas_attested"]==6
    assert not overlap["gold_and_model_outputs_opened"] and not overlap["gpu_invocations"]
    assert all(n==0 for x in overlap["sources"].values() for m in x["exact_complete_matches"].values()
               for n in m.values())
    assert t["exact_prompt_token_parity"]==overlap["rows_checked"]=={"timing":24,"benchmark":256}
    assert seal["receipts"]["excluded_prior_components"]==256 and seal["receipts"]["timing_benchmark_components_overlap"]==0
    assert not seal["receipts"]["held_answers_present_in_inference_stage"]
    stage_files={}
    for line in (r/"stage-SHA256SUMS").read_text().splitlines():
        pin,path=line.split()
        stage_files[path]=pin
        if path not in ("timing-prompts.json","benchmark-prompts.json"):
            assert digest(stage/path)==pin
    assert len(stage_files)==16
    for phase in ("timing","benchmark"):
        assert stage_files[f"{phase}-prompts.json"]==seal["panels"][phase]["sha256"]
        assert not(stage/f"{phase}-prompts.json").exists()
        assert seal["panels"][phase]["size"]==sum(p["sample"][phase].values())
    assert digest(stage/"official_drop.py")==p["numeric_scoring"]["sha256"]
    assert digest(stage/"ALLENNLP-LICENSE")=="c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
    assert digest(stage/"selection.json")==p["selection_sha256"]
    assert digest(HERE/"source"/"DESIGN.md")==p["approved_design_sha256"]
    assert digest(HERE/"source"/"eligibility-census.json")==p["eligible_capacity_census_sha256"]
    o=r/"official-scorer-fixture.json"
    assert digest(o)==prep["local_scorer_fixture_sha256"]
    v=load(o)
    assert v["full_author_evaluate_json_parity"] and v["fixture_examples"]==8
    assert v["negative_sign_control_official"]==1.0 and not v["negative_sign_control_strict_decimal"]
    final=load(r/"terminal-public.json")
    assert final["source_seal_sha256"]==digest(stage/"source-seal.json")
    job=final["scheduler"]
    terminal=final["task_terminal"]
    assert job["job_id"]=="53711530" and job["state"]=="COMPLETED" and job["elapsed_seconds"]==332
    assert job["account"]=="joel.harley" and job["gpu_count"]==1
    assert final["timing"]["go"] and final["timing"]["projected_all_in_s"]<3000
    assert terminal["complete_models"]==7 and terminal["status"]=="all-models-complete"
    measured=terminal["official_scores"]
    assert measured["official_evaluate_json_crosscheck_all_models"] and measured["held_source_components"]==256
    assert measured["mean_kam"][0]==measured["mean_dot"][0]==2/768 and measured["baseline_untouched"][0]==0
    assert measured["paired_95pct_by_em_f1"][0]==[-8/768,8/768]
    assert measured["benchmark_decision_em"]=="inconclusive" and measured["KAM_equivalence"]
    if "--scorer-fixture" in sys.argv:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            out=Path(d)/"fixture.json"
            subprocess.run([sys.executable,"-B",str(HERE/"source"/"score_local.py"),"--fixture","--output",str(out)],check=True)
            assert digest(out)==digest(o)
    print("Verified E144 source/stage commitments, scorer fixture, masked labels and final GPU scores.")


if __name__=="__main__":
    main()
