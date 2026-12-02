"""Generated-only exact BF16 output-head geometry experiment for one CUDA device."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from head_e355 import (
    HEAD_SHAPE, MODEL_ID, PARENT_E314_STAGE_SHA, REGISTRY_SHA, REVISION,
    is_sha, load_head, parse, pin_metadata, require, verify_registry,
)
from projection_e355 import (
    BATCHES, CANDIDATE_COUNTS, CANDIDATE_IDS, CLOSE_MARGIN, FAMILIES, LANES, MAX_GPU_BYTES,
    MAX_RUN_S, ROUND_CALLS, SEED, WARM_CALLS, binary64_fixture, check_case, make_states,
    pack, qualify, same_bits, timed, timing_summary,
)


HERE=Path(__file__).resolve().parent
STUDY="kam-e355-restricted-choice-vocabulary-projection-v1"
PROTOCOL="423221c1119a698d3686363fb097600a2df8f064fa3284b95c3292215a13679e"
RUNTIMES={"l4":"NVIDIA L4", "rtx":"NVIDIA RTX PRO 6000 Blackwell Server Edition"}
TOKENIZER="tokenizer.json"


def canonical(obj):
    return (json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()


def fingerprint(x,torch):
    cpu=x.contiguous().view(torch.int16).cpu()
    return sha256(cpu.numpy().tobytes(order="C")).hexdigest()


def verify_token_vocabulary(path,pin):
    vocabulary=parse(pin_metadata(path,pin,cap=16*1024**2)).get("model",{})
    require(vocabulary.get("type") == "BPE" and type(vocabulary.get("vocab")) is dict,
            "frozen_tokenizer_choice_vocabulary_changed")
    ids=[vocabulary["vocab"].get("Ġ"+ch) for ch in "ABCD"]
    require(ids == list(CANDIDATE_IDS) and all(type(x) is int for x in ids),
            "frozen_displayed_A_B_C_D_token_ids_changed")
    return ids


def authenticate_runtime(torch, device_tag):
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name() == RUNTIMES[device_tag]
            and torch.cuda.is_bf16_supported(including_emulation=False)
            and torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8",
            "expected_single_exact_BF16_HPG_runtime")
    reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    require(type(reduction) is bool or (isinstance(reduction,tuple) and all(type(x) is bool for x in reduction)),
            "cannot_record_FROZEN_BF16_GEMM_reduction_modes")
    return {
        "device":device_tag, "gpu":torch.cuda.get_device_name(), "torch":torch.__version__,
        "cuda":torch.version.cuda, "capability":list(torch.cuda.get_device_capability()),
        "bf16_autocast":True, "TF32_matmul_setting":torch.backends.cuda.matmul.allow_tf32,
        "BF16_reduced_precision_reduction_setting":reduction,
        "stock_reference_layout":"B,1,hidden with stock BF16 F.linear and output gather",
    }


def memory(torch):
    return {
        "peak_allocated_bytes":int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes":int(torch.cuda.max_memory_reserved()),
    }


def check_envelope(torch,start):
    peak=memory(torch)
    require(0 < peak["peak_allocated_bytes"] <= peak["peak_reserved_bytes"] <= MAX_GPU_BYTES
            and perf_counter()-start <= MAX_RUN_S, "generated_application_time_or_memory_exceeds_scope")
    return peak


def authenticate_fixture(path,pin):
    receipt=parse(pin_metadata(path,pin))
    require(receipt.get("study") == STUDY and receipt.get("protocol_sha256") == PROTOCOL
            and receipt.get("generated_only") is True and receipt.get("all_tests_passed") is True
            and receipt.get("tests_run") == 7
            and receipt.get("candidate_ids") == list(CANDIDATE_IDS)
            and receipt.get("tested_stage_only_no_native_tensor") is True,
            "generated_CPU_reviewer_fixture_missing_or_changed")
    return receipt


def run(args,torch,start):
    require(sha256((HERE/"PROSPECTIVE_E355.md").read_bytes()).hexdigest() == PROTOCOL,
            "frozen_protocol_changed")
    authenticate_fixture(HERE/"GENERATED_E355.safe.json",args.fixture_sha256)
    rt=authenticate_runtime(torch,args.device)
    pins=verify_registry(args.e314_stage)
    base=args.model_root/"model"
    token_ids=verify_token_vocabulary(base/TOKENIZER,pins[TOKENIZER])
    torch.cuda.reset_peak_memory_stats()
    weight, provenance=load_head(torch,base,pins,device="cuda",shape=HEAD_SHAPE)
    torch.cuda.synchronize()
    check_envelope(torch,start)
    cpu_seed_rows=weight.index_select(0,torch.tensor(CANDIDATE_IDS[:2],device="cuda")).cpu()
    cpu_panel={b:make_states(torch,b,weight.shape[1],cpu_seed_rows) for b in BATCHES}
    input_hashes={str(b): [fingerprint(t,torch) for t in group.values()] for b,group in cpu_panel.items()}
    panel={b:{key:t.to("cuda",non_blocking=False) for key,t in group.items()} for b,group in cpu_panel.items()}
    require(all(same_bits(torch, panel[b][k].cpu(),t) for b,group in cpu_panel.items() for k,t in group.items()),
            "generated_hidden_input_bits_changed_in_transfer")
    outputs={}
    packs_by_count={}
    exact_math=None
    with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
        for count in CANDIDATE_COUNTS:
            ids = CANDIDATE_IDS[:count]
            packers,receipt=pack(torch,weight,ids,synchronize=torch.cuda.synchronize)
            packs_by_count[str(count)]=receipt
            outputs[count] = {}
            for batch in BATCHES:
                check_envelope(torch,start)
                rows=[]
                states = panel[batch]
                for (family,scale),x in states.items():
                    rows.append({"family":family,"scale":scale,**check_case(torch,x,weight,packers,ids,family)})
                raw_timing=timed(torch,weight,packers,states)
                outputs[count][batch] = {
                    "physical_input_shape":[batch,1,HEAD_SHAPE[1]], "numerics":rows,
                    "timing":timing_summary(raw_timing,receipt),
                    "logical_output_bytes_before_gather":{
                        "stock_full":batch*HEAD_SHAPE[0]*2,
                        "contiguous_candidates":batch*count*2,
                        "zero_padded_128":batch*128*2,
                    },
                }
                if count == 4 and batch == 2:
                    exact_math=binary64_fixture(torch,states["random",1.],weight,packers)
            del packers
    final_peak=check_envelope(torch,start)
    decisions=qualify(outputs)
    require(exact_math is not None, "independent_numerical_reference_was_not_read")
    return {
        "study":STUDY, "protocol_sha256":PROTOCOL,
        "cpu_fixture_sha256":args.fixture_sha256, "checkpoint_registry_sha256":REGISTRY_SHA,
        "parent_E314_stage_sha256":PARENT_E314_STAGE_SHA,
        "pinned_model":{"id":MODEL_ID,"revision":REVISION,"tokenizer_sha256":pins[TOKENIZER]},
        "weight_provenance":provenance, "runtime":rt, "candidate_token_ids_ABCD":token_ids,
        "generated_only":True, "benchmark_text_activations_or_labels_opened":False,
        "generated_input_hashes_in_family_order_by_batch":input_hashes,
        "generated_family_order":[list(x) for x in FAMILIES], "generated_base_seed":SEED,
        "batch_sizes":list(BATCHES),"candidate_counts":list(CANDIDATE_COUNTS),
        "input_tensors_per_candidate_count":len(BATCHES)*len(FAMILIES),
        "baseline_candidates_finite_all_cells":True,"small_margin_registry_threshold":CLOSE_MARGIN,
        "timing":{"warmed_calls_each_path":WARM_CALLS,"synchronize_outside_timed_repeated_group":True,
                  "rotates_path_order_each_round":True,"calls_per_timed_group":ROUND_CALLS,
                  "resident_weight_and_input":True,"selection_output_in_each_clock":True,
                  "serving_or_full_model_timing":False},
        "one_time_packing_by_candidate_count":packs_by_count,
        "candidate_count_and_batch":{"%d"%k:{"%d"%b:v for b,v in groups.items()} for k,groups in outputs.items()},
        "independent_binary64_B2_K4_random1":exact_math,
        "allocator_high_water":final_peak,"application_wall_s":perf_counter()-start,
        "application_wall_limit_s":MAX_RUN_S,"allocator_high_water_limit_bytes":MAX_GPU_BYTES,
        "qualification":decisions, "only_operator_path_measured":True,
        "conclusion_applies_to_native_quality_or_full_vocabulary_likelihood":False,
    }


def main():
    import torch

    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--e314-stage",type=Path,required=True)
    parser.add_argument("--model-root",type=Path,required=True)
    parser.add_argument("--device",choices=tuple(RUNTIMES),required=True)
    parser.add_argument("--fixture-sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    require(is_sha(args.fixture_sha256) and args.output.parent.is_dir()
            and not args.output.exists() and not args.output.is_symlink(), "unsafe_output_or_fixture_pin")
    torch.set_num_threads(1)
    begin=perf_counter()
    report=run(args,torch,begin)
    with args.output.open("xb") as fp:
        fp.write(canonical(report))


if __name__=="__main__":
    main()
