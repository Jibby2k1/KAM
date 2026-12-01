"""Verify E149 source qualification, runner skeleton and count-only archive."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def main():
    m=read(ROOT/"publication-manifest.json")
    assert m["status"]=="completed-profiled"
    actual={str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()}
    assert actual==set(m["sha256"])|{"publication-manifest.json"}
    assert all(sha(ROOT/p)==v for p,v in m["sha256"].items())
    src=ROOT/"source"/"stage-v1"
    r=ROOT/"receipts"
    a=read(r/"aggregate.json")
    q=read(r/"exact-author-loader.json")
    lock=read(src/"source-seal.json")
    ack=read(r/"stage-attestation.json")
    p=read(src/"protocol.json")
    assert ack["source_route_sha256"]=="9d7472941f81b47f901aa3f0b4473bebf435b4769cc5977df7604d7d70592509"
    assert a["all_298_tables_present_in_both"] and q["all_tables"]==298
    assert q["registered_legacy_rows"]==a["historical_scored_rows"]==p["official"]["legacy_n"]==1997
    assert q["full_released_rows"]==a["official_author_tsv_rows"]==p["official"]["released_n"]==1998
    assert a["native_filter"]["raw_claims"]-a["native_filter"]["equals_skipped"]==1998
    assert a["append_only_author_metadata_small_totals"]==[2007,None,2032,1998]
    assert a["over_4096_in_either_order"]==a["paired_width_changes"]==0 and a["whole_source_feasible"]
    assert a["components"]["analysis_components"]==292
    assert a["components"]["known_publisher_article_crossing"]==143 and a["components"]["article_key_missing"]==17
    assert a["duplicates"]["extra_same_table_verbatim_rows"]==5
    assert not a["author_hidden_test_files_opened"] and not a["gpu_forwards"] and not a["model_scores"]
    copy=dict(a)
    del copy["private_locks"]
    assert copy==read(r/"independent-qualify-counts.json")
    fit=read(r/"fit-overlap-counts.json")
    assert all(x==0 for b in fit["fit_domains"].values() for x in b["full_salted_phrase_match_counts"].values())
    assert not fit["raw_benchmark_source_transferred"] and not fit["remote_writes"]
    assert fit["rows_by_type"]=={"claim":1998,"table":298} and not fit["rows_below_three_words_separately_unchecked"]
    assert not lock["labels_in_inference_wire"] and lock["gold_sha256"]==a["private_locks"]["gold.json"]
    assert sha(r/"majority-val.json")==lock["majority_control_sha256"]
    majority=read(r/"majority-val.json")
    assert majority["classes"]=={"0":6314,"1":6478} and majority["fixed_decision"]==1
    assert sha(r/"stage-SHA256SUMS")==ack["stage_manifest_sha256"]
    for line in (r/"stage-SHA256SUMS").read_text().splitlines():
        pin,key=line.split()
        if key in lock["private_prompt_files"]:
            assert pin==lock["private_prompt_files"][key] and not (src/key).exists()
        else:
            assert sha(src/key)==pin
    assert not (src/"gold.json").exists()
    h=read(r/"hpg-cpu-readiness.json")
    d=read(r/"hpg-dispatch.json")
    assert d["job_id"]=="53722023" and d["stage_manifest_sha256"]==ack["stage_manifest_sha256"]
    assert d["stage_cpu_readiness_sha256"]==sha(r/"hpg-cpu-readiness.json")
    assert h["checkpoint_files_verified_on_hpg"]==6 and h["rendered_prompt_token_checks"]==3996
    assert not h["gpu_forwards"] and not h["labels_in_stage"]
    assert h["historical_runtime_digest"]["next_logits"]==sha(src/"eval_kam_pretrained.py")
    from timing_profile import check_profile
    old=read(r/"timing-first-attempt.json")
    assert old["scheduler"]["id"]=="53722023" and old["terminal"]["state"]=="timing-stop"
    assert old["terminal"]["completed_models"]==0 and not old["timing"]["go"]
    completed=read(r/"profiled-terminal.json")
    assert completed["scheduler"]["id"]=="53724679" and completed["scheduler"]["elapsed_seconds"]==923
    assert completed["terminal"]["status"]=="complete" and completed["terminal"]["completed_models"]==7
    check_profile(completed["timing"],p)
    assert completed["timing"]["go"]
    assert completed["official_scores"]["task_terminal_sha256"]==completed["terminal_sha256"]
    assert completed["official_scores"]["author_legacy_denominator"]==1997
    assert completed["official_scores"]["author_release_denominator"]==1998
    assert not completed["official_scores"]["legacy_paired_kam_minus_dot"]["superiority"]
    if "--scorer-fixture" in sys.argv:
        with TemporaryDirectory() as tmp:
            dst=Path(tmp)/"out.json"
            subprocess.run([sys.executable,"-B",str(ROOT/"source"/"score_local.py"),"--fixture",
                            "--output",str(dst)],check=True)
            assert sha(dst)==sha(r/"scorer-fixture.json")
    print("Verified E149 source roster, independent loader, 3,996 whole prompt checks and GPU stage pins.")


if __name__=="__main__":
    main()
