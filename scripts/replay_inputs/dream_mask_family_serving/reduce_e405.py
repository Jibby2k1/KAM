"""Verify the seven complete DREAM mask-family receipts and derive matched statistics."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median


STUDY="kam-e405-dream-preserve-mask-family-v1"
STAGE="f3a226f263a1c20c572a95b1d001d6cc81eb8f2f25a847342b261a12460df823"
PRE="651c0844223a40017d018e9a534ee7ee50874f57265d1a75d5a7af41c3ab28f9"
E401="d3ce50cb88454e72d4635006d58d03f8feb52cc781dea57b1ccdac6ee782230f"
POLICY="79c388591b6bc526713d6d32a516cae144886aa77ee625f8e2e5b0283d68f049"
FROZEN="d6fb928881ceedf88c93b1fc22e19722ec0450908e4c899b8a364d1be8ecee92"
NAMES=("0-untouched-pretrained",*(f"{seed}-lower_lr_kl05-{variant}"
         for seed in (731201,731211,731221) for variant in ("kam","dot")))
MATCH=("reference_action_mismatches","baseline_choice_mismatches","baseline_archived_bit_mismatches",
       "staged_archived_bit_mismatches","staged_baseline_bit_mismatches")


def check(value,message):
    if not value:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def prepare(root,terminal_list,slots):
    expected={f"slot-{i}.safe.json" for i in slots}
    check(set(terminal_list)==expected,"terminal manifest scope mismatch")
    check({p.name for p in root.iterdir() if p.is_file()}==expected,"stray or missing terminal case")
    values=[]
    for slot in slots:
        path=root/f"slot-{slot}.safe.json"
        raw=path.read_bytes()
        pin=sha(raw)
        check(pin==terminal_list[path.name],"physical terminal not exact")
        val=json.loads(raw)
        check(val["study"]==STUDY and val["stage_manifest_sha256"]==STAGE and
              val["parent_E384_stage_sha256"]==PRE and val["E401_terminal_sha256"]==E401 and
              val["policy_sha256"]==POLICY and val["original_qualification_sha256"]==FROZEN and
              val["slot"]==slot and val["reader"]==NAMES[slot] and val["questions"]==2040
              and val["physical_generated_admission_passes"] is True
              and val["native_key_opened_or_any_per_row_results_written"] is False,"terminal scope differs")
        census=val["fidelity_counts"]
        timing=val["wall_time_pair"]
        plan=val["planning"]
        check(plan["rows"]==12240 and plan["all_visible_rows"]==48 and 0<plan["seconds"]<10.,
              "unexpected prediction-only plan sizes")
        for k in ("six","staged"):
            win=timing[k]
            check(win["window_rows"]==2040 and win["physical_slots"]==8*win["forwards"] and
                  0<win["all_windows_wall_s"]<1200 and 0<win["p95_window_wall_s"]<win["all_windows_wall_s"],
                  "ready-window clock or slot roster differs")
        check(census["baseline_logit_triplets_checked"]==12240==timing["six"]["active_layouts"] and
              census["staged_logit_triplets_checked"]==timing["staged"]["active_layouts"]==
              sum(length*census[f"layout_count_{length}"] for length in (3,4,5,6)) and 2040==sum(
              census[f"layout_count_{length}"] for length in (3,4,5,6)),"active score counters differ")
        clock=1-(timing["staged"]["all_windows_wall_s"]+plan["seconds"])/timing["six"]["all_windows_wall_s"]
        tail=1-timing["staged"]["p95_window_wall_s"]/timing["six"]["p95_window_wall_s"]
        check(all(isfinite(t) for t in (clock,tail)) and
              abs(clock-val["adjusted_wall_saving"])<=1e-12 and abs(tail-val["p95_window_saving"])<=1e-12,
              "adjusted physical clock mismatch")
        exact=all(census[m]==0 for m in MATCH)
        joint=exact and clock>=.2 and tail>0
        check(exact is val["all_prespecified_fidelity_checks_pass"] and joint is val["passes_joint_exactness_and_timing"],
              "fidelity and timing decision mismatch")
        values.append({"slot":slot,"model_key":val["reader"],"terminal_sha256":pin,"timing":timing,"census":census,
                       "plan_setup_s":plan["seconds"],"charged_ready_wall_saving":clock,"p95_window_saving":tail,
                       "matches_archived_numeric_and_actions":exact,"combined_gate_passes":joint})
    return values


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--cells",type=Path,required=True)
    parser.add_argument("--terminal-manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--scout",action="store_true")
    args=parser.parse_args()
    manifest={}
    for line in args.terminal_manifest.read_text().splitlines():
        pin,name=line.split()
        check(len(pin)==64 and all(c in "0123456789abcdef" for c in pin) and name not in manifest,
              "invalid exact terminal manifest")
        manifest[name]=pin
    slots=(0,2) if args.scout else range(7)
    confirmed=prepare(args.cells,manifest,slots)
    summed={key:sum(row["census"][key] for row in confirmed) for key in (
        *MATCH,"baseline_logit_triplets_checked","staged_logit_triplets_checked","any_stage_vs_full_choice_mismatches")}
    record={"study":STUDY,"stage_sha256":STAGE,"all_seven_complete":not args.scout,"scout_only":args.scout,
            "native_benchmark_answers_used":False,"cells":confirmed,"total_score_and_action_census":summed,
            "all_observed_exactness_and_timing_gates_pass":all(r["combined_gate_passes"] for r in confirmed),
            "median_charged_wall_saving":median(r["charged_ready_wall_saving"] for r in confirmed),
            "wall_saving_range": [min(r["charged_ready_wall_saving"] for r in confirmed),
                                  max(r["charged_ready_wall_saving"] for r in confirmed)],
            "median_p95_window_saving":median(r["p95_window_saving"] for r in confirmed)}
    raw=(json.dumps(record,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    with args.output.open("xb") as output:
        output.write(raw)
    print(sha(raw))


if __name__=="__main__":
    main()
