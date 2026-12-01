"""Check count-only TabFact admission and failure receipts with synthetic values."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from verify_terminal import ROOT,STAGE,fixed_pairs,read,replay,sha


def write(path,value):
    path.write_text(json.dumps(value,sort_keys=True)+"\n")


def main():
    cfg=read(STAGE/"protocol.json")
    ids=fixed_pairs(cfg)
    groups=read(ROOT/"receipts"/"scorer-seal.json")["strata_counts_legacy"]
    with TemporaryDirectory() as w:
        d=Path(w)
        ac=d/"sacct.tsv"
        ac.write_text("53722023|COMPLETED|0:0|1500|60|cpu=4,gres/gpu=1|joel.harley|hpg-rtx6000\n")
        source,timing,agg=(d/n for n in ("terminal.json","timing-admission.json","score.json"))
        def admission(dt):
            main=1.2*7*(999*dt+3)
            return {"go":main+220<=3000,"projected_all_in_s":main+220,"projected_main_s":main,
                    "preflight_elapsed_s":100,"batch_size":4,"timed_width":1768,"benchmark_batches_per_model":999,
                    "checkpoints":{k:{"measured_b4_batch_s":[dt]*9,"load_s":2,"unload_s":1,
                                      "peak_allocated_mib":20000} for k in ids},
                    "benchmark_prompts_deserialized_before_timing_pass":False}
        write(timing,admission(.1))
        write(source,{"status":"complete","completed_models":7,"benchmark_prompts_deserialized":True,
                      "protocol_sha256":sha(STAGE/"protocol.json"),"admission_sha256":sha(timing),
                      "outputs":{i:"1"*64 for i in ids}})
        zeros={"legacy_correct":0,"released_correct":0,"legacy_per_label":{
                 "0":{"correct":0,"statements":1009},"1":{"correct":0,"statements":988}},
               "legacy_order0_correct":0,"legacy_order1_correct":0,"legacy_both_orders_correct":0,"legacy_ties":1997,
               "legacy_metadata_categories":{a:{k:{"correct":0,"statements":v} for k,v in b.items()} for a,b in groups.items()},
               "batch_p50_s":.1,"peak_allocated_mib":20000.}
        s={"experiment":"E149","author_legacy_denominator":1997,"author_release_denominator":1998,
           "cluster_count":292,"whole_table_matched_models":{k:zeros for k in ids},
           "fixed_validation_majority":{"decision":1,"legacy_correct":988,"released_correct":989,
                                      "validation_class_counts":{"0":6314,"1":6478}},
           "legacy_paired_kam_minus_dot":{"point":0.,"paired_95pct":[0.,0.],"per_seed":[0.]*3,"superiority":False},
           "pair_semantic_score_invariant_to_view_evaluation_order":True,"stage_protocol_sha256":sha(STAGE/"protocol.json"),
           "task_terminal_sha256":sha(source)}
        write(agg,s)
        x=SimpleNamespace(run=d,aggregate=agg,sacct=ac,output=d/"summary.json")
        replay(x)
        assert read(x.output)["terminal"]["scores"]["author_legacy_denominator"]==1997
        s["whole_table_matched_models"][next(iter(ids))]["raw_logits"]=[1.,0.]
        write(agg,s)
        x.output=d/"forbidden.json"
        try:
            replay(x)
        except AssertionError:
            assert not x.output.exists()
        else:
            raise AssertionError("Raw field was accepted")
        write(timing,admission(.7))
        write(source,{"status":"timing-stop","completed_models":0,"benchmark_prompts_deserialized":False})
        x.aggregate=None
        x.output=d/"timed.json"
        replay(x)
        assert read(x.output)["terminal"]["state"]=="timing-stop"
    print("Synthetic complete, timing-stop, and raw-field rejection fixtures passed.")


if __name__=="__main__":
    main()
