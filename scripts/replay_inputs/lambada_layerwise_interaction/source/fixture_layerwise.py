"""Generated Llama, exact energy arithmetic and fail-closed custody checks for E214."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from common import HERE, digest, read, require, write
from crossover import Decoder, MODES
from decomposition import GRID
from distal_geometry import build
from grade_layerwise import check_trace, oriented, parity
import grade_layerwise as grader
from layerwise import TargetTrace, suite, summarize_center, topology
from probe import full_fixture_rows
from run_layerwise import generated_canary, locked


def exact_examples(torch, lock):
    stages, _, edges = topology((0,))
    source = {mode: {stage: torch.zeros((2,2),dtype=torch.bfloat16) for stage in stages} for mode in GRID}
    v = torch.tensor([[2,-2],[2,-2]],dtype=torch.bfloat16)
    source["bb"]["layer_00.attention_output"] = v
    source["bb"]["layer_00.post_attention"] = v
    rows, err = summarize_center(torch,source,(0,),(2,),lock)
    s = rows[0]["stages"]
    e = rows[0]["edges"]
    require(s[stages.index("layer_00.post_attention")][:2] == [4.,2.] and err == 0., "Known exact factorial drift")
    require(e[1] == [4.,0.,4.,0.] and e[2] == [4.,-8.,-4.,0.], "Known attention creation or MLP cancellation changed")
    record = [{"id":0,"centers":{"a":rows[0],"b":rows[0]}}]
    sidecar = {"0":{"target_center":"a","target_neighbors":"a"}}
    result, inc = oriented(record,sidecar,lock)
    i = stages.index("layer_00.post_attention")
    require(result[0,0,i].tolist() == [2.,2.,2.,0.,2.,0.,2.,1.] and inc[0,0,2,1] == -8.,
            "Sham anchor, simple effects or signed cancellation orientation changed")
    sidecar["0"]["target_neighbors"] = "b"
    other,_ = oriented(record,sidecar,lock)
    require(other[0,0,i].tolist() == [2.,2.,0.,2.,0.,2.,0.,2e6],"Opposite sham anchor not preserved")
    copied = [{"id":j,"centers":{"a":rows[0],"b":rows[0]}} for j in range(4)]
    zero = {g:{stage:torch.zeros((2,2),dtype=torch.bfloat16) for stage in stages} for g in GRID}
    empty = summarize_center(torch,zero,(0,),(2,),lock)[0][0]
    without = [{"id":j,"centers":{"a":empty,"b":empty}} for j in range(4)]
    tags = [grader.key(a) for a in lock["checkpoints"]]
    aggregate = grader.report_metrics({tags[0]:{"blind":copied},tags[1]:{"blind":copied},tags[2]:{"blind":without}},
        {str(j):sidecar["0"] for j in range(4)},
        {**lock,"layers":[0],"conditional_bootstrap":{"draws":64,"seed":214731}})
    named = aggregate["models"][tags[1]]["true_center"]
    require(named["first_observed_practical_residual_stream_stage"] == "layer_00.post_attention"
            and named["stages"]["layer_00.post_attention"]["fraction_conditional_95"] == [1.,1.]
            and aggregate["matched_seed_731201_descriptive"]["true_center"]["layer_00.post_attention"]["conditional_95_by_paired_word"] == [2.,2.],
            "First-stage selection, aggregate prevalence or paired bootstrap changed")
    return True


def tiny_replay(torch, lock):
    from generated_fixture import TinyCpuStack
    from transformers import LlamaConfig,LlamaForCausalLM

    config = LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=4,
                         num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    config._attn_implementation = "sdpa"
    torch.manual_seed(lock["generated_seed"])
    torch.set_num_threads(1)
    model = LlamaForCausalLM(config).eval().to(torch.bfloat16)
    b = build(torch,full_fixture_rows(lock["generated_seed"]),64,0,"cpu")
    tiny = {**lock,"layers":[0,1,3]}
    data = {}
    for arm in ("pretrained","dot","kam"):
        adapters = TinyCpuStack(model,arm)
        try:
            dec = Decoder(torch,model,adapters,lambda:torch.autocast("cpu",dtype=torch.bfloat16))
            equality = generated_canary(dec,b,tiny["layers"],arm)
            with TargetTrace(dec,tiny["layers"]) as trace:
                old, stats, closure = suite(dec,b,trace,tiny)
            require(all(old[m] == dec.evaluate(b,m) for m in MODES),"Tagged hook changes historical reductions")
            changed = equality["native_vs_post_hook_different_at_selected_layers"]
            require(bool(changed) == (arm!="pretrained"),"Pre/post registered adapters not distinguished in fixture")
            check_trace([dict(s,id=i) for i,s in enumerate(stats)],list(zip(b.contexts,b.counts,strict=True)),tiny)
            data[arm] = {**equality,"exact_reduced_rows":len(b.counts)*len(MODES),"energy_closure":closure}
        finally:
            adapters.close()
    return data


def custody(cfg,parent,lock,source,models):
    def make(nll):
        return {m:[{"id":0,"context_tokens":48,"target_tokens":1,"word_nll":nll,
                    "greedy_tokens":0,"greedy_word":0}] for m in MODES}
    tag = "fixture"
    previous = {tag:make(0.)}
    current = {tag:{"by_mode":make(0.)}}
    require(parity(current,previous)["passed"],"Exact original historical scalar rejected")
    current[tag]["by_mode"][MODES[-1]][0]["word_nll"] = -0.
    require(not parity(current,previous)["passed"],"Bitwise scalar gate accepts signed-zero drift")
    with TemporaryDirectory(prefix="e214-check-") as directory:
        root = Path(directory)
        args = SimpleNamespace(e200_run=root/"prior",run=root/"now",roles=root/"must-not-open",seal="a"*64,output=root/"only-aggregate")
        with patch.object(grader,"locked",return_value=(cfg,parent,{**lock,"checkpoints":[0]},
                          {**source,"rows":1,"target_tokens":1},None,models)), \
             patch.object(grader,"parent_records",return_value=previous), \
             patch.object(grader,"current_records",return_value=current), \
             patch.object(grader,"checked",side_effect=AssertionError("Roles read before scalar parity")):
            try:
                grader.grade(args)
            except SystemExit as stop:
                require(stop.code==2,"Raw mismatch did not hard stop")
            else:
                raise AssertionError("Raw mismatch did not hard stop")
        result = read(args.output)
        require(not result["roles_opened"] and result["historical_scalar_parity"]["rows"] == 10,
                "Grader failed closed or wrote the wrong parity scope")
    return True


def main(path):
    import torch
    cfg,parent,lock,source,_,models = locked()
    result = {"passed":True,"device":"CPU","native_wire_opened":False,"native_weights_opened":False,
              "raw_vectors_persisted":False,"exact_synthetic_energy_and_orientation":exact_examples(torch, lock),
              "tiny_bf16_generated_lanes":tiny_replay(torch,lock),"raw_parity_hard_stop_before_roles":custody(cfg,parent,lock,source,models),
              "measurement_sha256":digest(HERE/"MEASUREMENT.md"),"lock_sha256":digest(HERE/"LAYERWISE_LOCK.json")}
    print(write(path,result,sync=True))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
