"""Read only a generated technical receipt after independent Slurm completion."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path


STUDY = "kam-same-rank-native-generated-commission-v1"
PROTOCOL = "cb8eeda3d5c32aec8089de2f04f03b5b1b7a865953e9899d7ee1121175c82249"
WORKER = "6150342f3fea8ad1f91197decf690d63098aeccb2e4149434ddea062a4cc1f0e"
NATIVE = "5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4"
MODEL = "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab"
CHECKPOINT = "bf254dc6381d1903c6865af3e675ee1c0a77cdfe2a27f95ebc9cd915d6558265"
TRAINING = "1f90bf5392d837824a631da8abda8849d0810340729a57bb60aca9786cd6a932"
AUTHORITY = "e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477"
ROUTES = ("soft-odd", "top4-odd", "top4-silu")
PRECISION = {"torch":"2.8.0+cu128", "cuda":"12.8", "gpu":"NVIDIA RTX PRO 6000 Blackwell Server Edition",
             "float32_matmul_precision":"highest", "matmul_allow_tf32":False}
PIN_FILES = {
    "route_control": "scripts/replay_inputs/same_rank_write_descent/route_control.py",
    "same_rank_core": "scripts/replay_inputs/same_rank_write_descent/same_rank_core.py",
    "kam_live_token_factorial": "scripts/kam_live_token_factorial.py",
    "live_operator_shape": "scripts/replay_inputs/live_operator_shape/live_operator_shape.py",
    "fit_probe_layout": "scripts/replay_inputs/live_token_fit_loss/fit_probe_layout.py",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(receipt, *, phase, route, job, stage):
    source_pins = {name: sha256((stage / path).read_bytes()).hexdigest() for name, path in PIN_FILES.items()}
    expected = {"study":STUDY,"phase":phase,"protocol_sha256":PROTOCOL,"worker_sha256":WORKER,
                "source_pins":source_pins,"native_helper_sha256":NATIVE,"model_receipt_sha256":MODEL,
                "native_precision":PRECISION,"generated_tokens_only":True,"real_source_opened":False,
                "model_quality_measured":False,"job_id":job}
    require(set(receipt) == set(expected) | {"identity","routes"} and
            all(type(receipt[k]) is type(v) and receipt[k] == v for k,v in expected.items()),
            "receipt does not identify the frozen study, literal job and native environment")
    identity = receipt["identity"]
    stamps = {"seed":731201,"arm":"top4-silu","update":256,"one_based_block":16,"checkpoint_sha256":CHECKPOINT,
              "training_receipt_sha256":TRAINING,"fit_authority_sha256":AUTHORITY}
    require(set(identity) == set(stamps) | {"represented_up_min_over_max"} and
            all(identity[k] == v for k,v in stamps.items()) and 0 < identity["represented_up_min_over_max"] <= 1,
            "receipt does not identify the registered frozen adapter and resolved basis")
    schedule = ([(r,w,n) for w,n in ((32,1),(64,2)) for r in ROUTES] if phase == "small" else
                [(route,{"2k":2048,"8k":8192}[phase],1)])
    require(len(receipt["routes"]) == len(schedule), "incomplete generated run")
    out = []
    for row,(r,w,n) in zip(receipt["routes"],schedule):
        require((row["route"],row["prompt_width"],len(row["steps"])) == (r,w,n) and
                row["coefficient_count"] == 4096 and
                all(row[f] is True for f in ("zero_coefficient_stock_up_words_exact",
                                              "zero_coefficient_stock_final_vocab_words_exact",
                                              "frozen_model_versions_and_adapter_words_preserved")) and
                0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"] and
                all(math.isfinite(row[k]) for k in ("initial_generated_ce","final_generated_ce")),
                "generated route did not pass the native parity or gradient schedule")
        for index, step in enumerate(row["steps"],1):
            norm, clip, update = [step[k] for k in ("gradient_frobenius","clip_multiplier","update_frobenius")]
            require(step["step"] == index and math.isfinite(norm) and norm > 0 and
                    clip == min(1.,1./norm) and math.isfinite(update) and update == (.01*clip)*norm and
                    0 <= step["changed_bf16_weight_words"] <= 4096*64 and math.isfinite(step["generated_ce"]),
                    "invalid finite coefficient update summary")
        require(0 <= row["final_bf16_weight_words_different_from_stock"] <= 4096*64 and
                type(row["native_final_vocab_words_changed"]) is bool,
                "invalid represented write summary")
        out.append({"route":r,"width":w,
                    "peak_gib":round(row["peak_allocated_bytes"]/(1024**3),3),
                    "reserved_gib":round(row["peak_reserved_bytes"]/(1024**3),3),
                    "gradient":[step["gradient_frobenius"] for step in row["steps"]],
                    "changed_write_words":row["final_bf16_weight_words_different_from_stock"],
                    "changed_logits":row["native_final_vocab_words_changed"]})
    return out


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("receipt",type=Path)
    cli.add_argument("sha")
    cli.add_argument("job")
    cli.add_argument("phase",choices=("small","2k","8k"))
    cli.add_argument("route",choices=("all",*ROUTES))
    cli.add_argument("--stage",type=Path,default=Path(__file__).parent / "deploy")
    args = cli.parse_args()
    require((args.phase == "small") == (args.route == "all") and args.job.isdecimal(),
            "singleton job ID and compatible phase/route required")
    payload = args.receipt.read_bytes()
    require(sha256(payload).hexdigest() == args.sha,"generated receipt bytes changed")
    rows = check(json.loads(payload),phase=args.phase,route=args.route,job=args.job,stage=args.stage)
    print(json.dumps({"phase":args.phase,"job":args.job,"sha":args.sha,"routes":rows},allow_nan=False))


if __name__ == "__main__":
    main()
