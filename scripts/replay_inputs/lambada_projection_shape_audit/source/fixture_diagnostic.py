"""Generated-only tiny CPU replay for E186."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from common import HERE, digest, read, require, write
from diagnose import BACKENDS, compare_outputs, differences, run_lane
from distal_geometry import Decoder
from generated_fixture import TinyCpuStack
from geometry import Decoder as CompactDecoder


def main(output):
    torch.set_num_threads(1)
    torch.manual_seed(548167)
    cfg = LlamaConfig(vocab_size=160, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, pad_token_id=0)
    cfg._attn_implementation = "sdpa"
    model = LlamaForCausalLM(cfg).eval()
    original = read(HERE/"original-cpu-replay.json")
    require(digest(HERE/"original-cpu-replay.json") == digest(HERE/"fixture-receipt.json") and original["all_pass"],
            "E182 exact original replay changed")
    signed_zero = differences(torch, torch.tensor([[0.0,1.0]]), torch.tensor([[-0.0,1.5]]))
    require(signed_zero["changed_raw_bits"]==2 and signed_zero["changed_numeric_coordinates"]==1,
            "Exact-bit trace does not distinguish signed zero and numeric changes")
    tiny = CompactDecoder(torch, model, None)
    target = SimpleNamespace(gold=torch.tensor([2]), counts=[1])
    a = torch.tensor([[0.0, 0.01, 0.0]])
    flips = compare_outputs(tiny, tiny, target, target, a, torch.tensor([[0.01, 0.0, 0.0]]))
    nll = compare_outputs(tiny, tiny, target, target, a, torch.tensor([[0.0, 15.0, 0.0]]))
    require(flips["max_word_nll_pass"] and not flips["zero_argmax_changes_pass"]
            and flips["argmax_disagreements"]==1 and flips["max_word_nll_delta"]==0.0
            and nll["zero_argmax_changes_pass"] and not nll["max_word_nll_pass"],
            "Original joint gate components cannot be distinguished")

    checked = {}
    for arm in ("pretrained", "kam", "dot"):
        stack = TinyCpuStack(model, arm)
        try:
            masked = Decoder(torch, model, stack, nullcontext)
            compact = CompactDecoder(torch, model, stack, nullcontext)
            for name in BACKENDS:
                early = {}
                lane = run_lane(torch, name, masked, compact, 0, "cpu", lambda: None, early.__setitem__)
                require(lane["status"]=="complete", "Registered math context unavailable in CPU fixture")
                require(early=={mode:view["original_outcome"] for mode,view in lane["views"].items()},
                        "Early uninstrumented receipt differs from later trace outcome")
                for mode, view in lane["views"].items():
                    require(view["attribution_usable"] and view["physical_model_and_layer_mask_checks"]==5
                            and view["compact_model_and_layer_mask_checks"]==5
                            and len(view["sites"])==49 and view["original_outcome"]["original_combined_pass"],
                            "CPU control violates trace geometry, bitwise checks or E182 canary")
                    require(view["renumbering_positive_control_changes_raw_bits"] is (True if mode=="keep_a" else None),
                            "Position control missing or failed")
                    if name=="default_sdpa":
                        old = original["actual_tiny_cpu_execution"][arm][mode]
                        new = view["original_outcome"]
                        require(old["different_raw_bits"]==new["logits"]["changed_raw_bits"]
                                and old["max_abs_logit_delta"]==new["logits"]["max_abs"]
                                and old["max_word_nll_delta"]==new["max_word_nll_delta"]
                                and old["argmax_label_disagreements"]==new["argmax_disagreements"],
                                "E186 uninstrumented outcome deviates from original E182")
                checked[arm+"/"+name] = {v: {"first_numeric_observed_drift":r["first_numeric_observed_drift"],
                    "logits_raw_difference_count":r["original_outcome"]["logits"]["changed_raw_bits"],
                    "max_word_nll_delta":r["original_outcome"]["max_word_nll_delta"],
                    "argmax_disagreements":r["original_outcome"]["argmax_disagreements"],
                    "physical_model_and_layer_mask_checks":r["physical_model_and_layer_mask_checks"],
                    "compact_model_and_layer_mask_checks":r["compact_model_and_layer_mask_checks"],
                    "attribution_usable":r["attribution_usable"]} for v,r in lane["views"].items()}
        finally:
            stack.close()
    print("E186 fixture SHA-256", write(output, {"all_pass":True, "unchanged_e182_replay_sha256":digest(HERE/"original-cpu-replay.json"),
                                         "signed_zero_and_drift_fixture_pass":True, "separate_gate_and_early_receipt_fixture_pass":True,
                                         "native_input_opened":False, "tiny_cpu":checked}))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    main(parser.parse_args().out)
