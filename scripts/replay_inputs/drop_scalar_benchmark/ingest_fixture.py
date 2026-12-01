"""Validate E144 public ingestion with artificial counts only."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from ingest_public import digest, get

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/"source"/"stage-v1"


def write(p,v):
    p.write_text(json.dumps(v,sort_keys=True)+"\n")


def main():
    spec=get(STAGE/"protocol.json")
    names=get(STAGE/"checkpoints.json")["models"]
    job=get(ROOT/"receipts"/"stage-attestation.json")["job_id"]
    with TemporaryDirectory() as d:
        wd=Path(d)
        account=wd/"sacct.tsv"
        account.write_text(f"{job}|COMPLETED|0:0|660|60|cpu=4,gres/gpu=1|joel.harley|hpg-rtx6000\n")
        adm,ter,agg=(wd/f for f in ("timing-admission.json","terminal.json","aggregate.json"))
        b=32
        row={"model_load_s":2.,"model_unload_s":1.,"peak_allocated_mib":22000.,
             "independent_timing_batch_s":[1.0,1.1,1.4],
             "forced_32_full_batch_s":{"434":[1.5,1.6],"868":[1.7,1.8]},
             "inherited_cache_fixture":{"mean_abs":0.05,"max_abs":0.5,"same_argmax":2,"cases":2}}
        def timing(go):
            value=1.8 if go else 20.
            row["forced_32_full_batch_s"]["868"][-1]=value
            runtime=7*1.2*(b*value+3)
            return {"checkpoints":{k:row for k in names},"benchmark_batches":224,
                    "used_timing_prompt_roster_only":True,"forced_widths":[434,868],"preflight_elapsed_s":100.,
                    "timing_loop_s":90.,"projected_main_s":runtime,"projected_all_in_s":100+runtime+120,
                    "go":go,"limit_projection_s":3000,"allocation_ceiling_s":3600,
                    "benchmark_prompts_deserialized_before_timing_pass":False}
        write(adm,timing(True))
        write(ter,{"status":"all-models-complete","complete_models":7,"benchmark_prompt_opened":True,
                   "output_sha256":{k:"1"*64 for k in names},"benchmark_s":199.,"program_s":299.,
                   "admission_sha256":digest(adm),"protocol_sha256":digest(STAGE/"protocol.json")})
        ref=[.5,.5]
        values={"official_em_f1":ref,"strict_signed_decimal_sensitivity":.48,"official_no_cap_credit_em_f1":[.45,.47],
                "no_response":0,"cap_hits":10,"per_domain":{"history":[86/173,86/173],"nfl":[42/83,42/83]},
                "batches":32,"p50_batch_s":.8,"peak_allocated_mib":22000.}
        stats={"models":{k:values for k in names},"baseline_untouched":ref,"mean_kam":ref,"mean_dot":ref,
               "paired_delta_em_f1":[0.,0.],"paired_95pct_by_em_f1":[[-.02,.02],[-.02,.02]],
               "per_seed_delta_em_f1":[[0.,0.]]*3,"official_evaluate_json_crosscheck_all_models":True,
               "held_source_components":256,"benchmark_decision_em":"inconclusive","KAM_noninferiority":True,
               "KAM_equivalence":True,"protocol_sha256":digest(STAGE/"protocol.json"),"terminal_sha256":digest(ter)}
        write(agg,stats)
        run=[sys.executable,"-B",str(ROOT/"ingest_public.py"),"--run",str(wd),"--sacct",str(account)]
        subprocess.run(run+["--aggregate",str(agg),"--output",str(wd/"complete.json")],check=True)
        assert get(wd/"complete.json")["task_terminal"]["official_scores"]["KAM_equivalence"]
        stats["models"][next(iter(names))]["private_completion"]="bad fixture"
        write(agg,stats)
        bad=subprocess.run(run+["--aggregate",str(agg),"--output",str(wd/"invalid.json")],
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        assert bad.returncode!=0 and not(wd/"invalid.json").exists()
        write(adm,timing(False))
        write(ter,{"status":"preflight-stop","complete_models":0,"benchmark_prompt_opened":False})
        subprocess.run(run+["--output",str(wd/"no-go.json")],check=True)
        assert not get(wd/"no-go.json")["task_terminal"]["timing_go"]
    print("Generated ingestion fixture passed on complete, timing-stop and forbidden-raw-field cases.")


if __name__=="__main__":
    main()
