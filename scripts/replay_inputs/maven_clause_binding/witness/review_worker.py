"""Preflight or run one blinded pretrained MAVEN witness reviewer."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
from pathlib import Path
import os

import witness_common as common
from witness_grammar import Grammar, tokenizer_bytes

PREFLIGHT = "kam-maven-witness-reviewer-preflight-v1"


def model_identity(name):
    spec = common.MODELS[name]
    return {"id": spec["id"], "revision": spec["revision"], "pinned_files_sha256": spec["weights"]}


def verify_bundle(root, name, *, weights):
    spec = common.MODELS[name]
    if spec["model_root"]:
        common.need(root.resolve() == Path(spec["model_root"]), "wrong-uf-llama-model-root")
    for item, expected in spec["weights"].items():
        if not weights and item not in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            continue
        file = root / item
        before = file.stat()
        with file.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        after = file.stat()
        common.need(actual == expected and (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                    "model-file-fingerprint")
    if weights:
        primary = {item for item in spec["weights"] if item.endswith('.safetensors')}
        common.need({path.name for path in root.glob('*.safetensors')} == primary, "model-weight-shard-roster")
        common.need(not any(root.glob('*.bin')), "unexpected-pickle-model-weights")
        common.need(not (root / 'adapter_config.json').exists(), "unexpected-model-adapter")


def admit_tokenizer(root, model_name):
    from transformers import AutoTokenizer

    verify_bundle(root, model_name, weights=False)
    config = common.parse((root / "config.json").read_bytes())
    common.need(config["max_position_embeddings"] >= common.INPUT_CAP + common.OUTPUT_CAP,
                "pinned-model-context-insufficient-for-cap")
    token_config = common.parse((root / "tokenizer_config.json").read_bytes())
    template = token_config["chat_template"]
    common.need(type(template) is str and bool(template.strip()), "registered-native-chat-template")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, use_fast=True, trust_remote_code=False)
    tokenizer.chat_template = template
    common.need(tokenizer.is_fast and type(tokenizer.eos_token_id) is int and tokenizer.eos_token == token_config["eos_token"],
                "pinned-fast-chat-tokenizer")
    vocabulary = tokenizer_bytes((root / "tokenizer.json").read_bytes())
    grammar = Grammar(vocabulary, tokenizer.eos_token_id)
    for sample in ('{"answer":"ABSTAIN","trigger":"","entity":""}',
                   '{"answer":"A","trigger":"Café","entity":"a \\"quote\\""}'):
        ids = tokenizer.encode(sample, add_special_tokens=False)
        common.need(all(index in vocabulary for index in ids)
                    and b"".join(vocabulary[index] for index in ids).decode() == sample,
                    "bytelevel-runtime-tokenizer-parity")
        common.need(grammar.finish(ids + [grammar.eos]) == sample, "fixture-grammar-replay")
    return tokenizer, grammar


def encode_request(tokenizer, row):
    plain = common.prompt(row)
    if plain is None:
        return "reserved_marker", []
    chat = tokenizer.apply_chat_template([{"role": "user", "content": plain}], tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(chat, add_special_tokens=False, truncation=False)
    common.need(type(ids) is list and ids and all(type(token) is int and token >= 0 for token in ids),
                "invalid-untruncated-token-roster")
    common.need(tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) == chat,
                "untruncated-chat-byte-decode-mismatch")
    return ("input_over_cap" if len(ids) > common.INPUT_CAP else "eligible"), ids


def preflight(tokenizer, rows, reviewer, wire_pin):
    displays = [encode_request(tokenizer, row) for row in rows]
    census = Counter(status for status, _ in displays)
    lengths = Counter(str(len(ids)) for _, ids in displays if ids)
    commits = [[item["request_id"], status, ids] for item, (status, ids) in zip(rows, displays, strict=True)]
    return displays, {"study": PREFLIGHT, "protocol_sha256": common.PROTOCOL, "reviewer": reviewer, "wire_sha256": wire_pin,
                      "model": model_identity(reviewer), "reviewer_rows": len(displays), "prompts_sha256": common.digest(common.canonical(commits)),
                      "status_counts": dict(census), "untruncated_token_lengths": dict(lengths), "input_cap": common.INPUT_CAP,
                      "prompt_definition_sha256": common.digest(common.TASK.encode()), "output_cap": common.OUTPUT_CAP,
                      "base_token_only": True, "owner_key_opened": False, "checkpoint_weights_loaded": False}


def inference(args, rows, prepared, grammar, tokenizer, preflight_sha):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, GenerationConfig

    common.need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "single-hpg-cuda-device-required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(731814)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    verify_bundle(args.model_root, args.reviewer, weights=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_root, local_files_only=True, use_safetensors=True,
                                                trust_remote_code=False, dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to("cuda").eval()
    model.requires_grad_(False)
    common.need(model.config.model_type == "llama" and model.config.max_position_embeddings >= common.INPUT_CAP + common.OUTPUT_CAP,
                "native-context-insufficient-for-frozen-cap")
    generation = GenerationConfig(max_new_tokens=common.OUTPUT_CAP, do_sample=False, num_beams=1,
                                  pad_token_id=grammar.eos, eos_token_id=grammar.eos, use_cache=True,
                                  return_dict_in_generate=False)
    result = []
    with torch.inference_mode():
        for request, (status, prompt_ids) in zip(rows, prepared, strict=True):
            completion = None
            output_tokens = 0
            if status == "eligible":
                width = len(prompt_ids)
                words = torch.tensor([prompt_ids], device="cuda", dtype=torch.long)
                def prefix(_, current):
                    state = grammar.state(current[width:].tolist())
                    common.need(state is not None, "invalid-generation-prefix")
                    allowed = grammar.transitions(state)
                    common.need(bool(allowed), "empty-generation-grammar")
                    return allowed

                whole = model.generate(input_ids=words, attention_mask=torch.ones_like(words),
                                       prefix_allowed_tokens_fn=prefix, generation_config=generation)
                generated = whole[0, width:].cpu().tolist()
                output_tokens = len(generated)
                if not generated or generated[-1] != grammar.eos:
                    status = "output_limit"
                else:
                    try:
                        completion = grammar.finish(generated)
                    except UnicodeDecodeError:
                        status = "invalid_utf8"
                    else:
                        common.need(tokenizer.decode(generated[:-1], skip_special_tokens=False,
                                                     clean_up_tokenization_spaces=False) == completion,
                                    "runtime-completion-byte-mismatch")
                        status = "generated"
            result.append({"request_id": request["request_id"], "status": status, "completion": completion,
                           "untruncated_input_tokens": len(prompt_ids), "generated_tokens": output_tokens})
    torch.cuda.synchronize()
    raw = {"study": common.REVIEW, "reviewer": args.reviewer, "protocol_sha256": common.PROTOCOL,
           "wire_sha256": args.wire_sha256, "reviewer_preflight_sha256": preflight_sha, "records": result}
    args.output.mkdir(mode=0o700)
    prediction = common.write_private(args.output / "predictions.private.json", raw)
    safe = {"study": common.REVIEW, "reviewer": args.reviewer, "protocol_sha256": common.PROTOCOL,
            "wire_sha256": args.wire_sha256, "reviewer_preflight_sha256": preflight_sha, "model": model_identity(args.reviewer),
            "predictions_sha256": prediction, "reviewer_rows": len(result),
            "status_counts": dict(Counter(cell["status"] for cell in result)), "prompt_definition_sha256": common.digest(common.TASK.encode()),
            "input_cap": common.INPUT_CAP, "output_cap": common.OUTPUT_CAP, "deterministic_greedy": True,
            "checkpoint_full_bytes_verified": True, "owner_key_opened": False,
            "runtime": {"torch": str(torch.__version__), "transformers": transformers.__version__, "device": torch.cuda.get_device_name(0),
                        "dtype": "bfloat16", "attention": "sdpa", "job": os.environ.get("SLURM_JOB_ID")}}
    return common.write_private(args.output / "reviewer.safe.json", safe)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "run"))
    parser.add_argument("--wire", type=Path, required=True)
    parser.add_argument("--wire-sha256", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--reviewer", choices=common.REVIEWERS, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--preflight-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        common.need(common.digest(args.protocol.read_bytes()) == common.PROTOCOL and not args.output.exists(), "protocol-or-fresh-output")
        rows = common.wire_rows(common.read_private(args.wire, args.wire_sha256))
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        tokenizer, grammar = admit_tokenizer(args.model_root, args.reviewer)
        prepared, note = preflight(tokenizer, rows, args.reviewer, args.wire_sha256)
        if args.phase == "preflight":
            common.need(args.preflight is None and args.preflight_sha256 is None, "unexpected-preflight-inputs")
            print(common.write_private(args.output, note))
        else:
            common.need(args.preflight is not None and args.preflight_sha256 is not None, "need-independent-preflight")
            sealed = common.read_private(args.preflight, args.preflight_sha256)
            common.need(sealed == common.canonical(note), "preflight-replay-differs")
            print(inference(args, rows, prepared, grammar, tokenizer, args.preflight_sha256))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as failure:
        msg = str(failure)
        safe = msg if type(failure) is ValueError and msg and all(c in "abcdefghijklmnopqrstuvwxyz-0123456789" for c in msg) else "reviewer-technical-stop"
        raise SystemExit(safe) from None


if __name__ == "__main__":
    main()
