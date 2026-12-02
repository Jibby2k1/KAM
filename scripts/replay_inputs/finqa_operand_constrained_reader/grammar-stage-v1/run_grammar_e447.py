"""Prepare label-blind vocabulary coverage or run optional E447-constrained generation."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter
import os

import grammar_e447 as grammar
import shape_e447 as source
import run_reader_e436 as parent
import fingerprint_model_e436 as model_bundle


ROOT = Path(__file__).resolve().parent
MANIFEST = "E447_GRAMMAR.sha256"
PINS = {
    'program_readout.py': source.PARENT_PARSER_PIN,
    'shape_e447.py': '1a3cb7f245ec008e73fd8e5e603d3d7a1590e8ae044f75f0de66fd32fde61f4b',
    'run_reader_e436.py': '4141dbecde93e2b6bf0e53e59116dc439c95809ab60c5dbd01075012c060cf93',
    'fingerprint_model_e436.py': '2fb23362db28a3f94acd92d923ddd8267e770a016d23b329606fadcc0d66573c',
    'qualify_e425_source.py': grammar.PARENT_RENDERER,
}
OTHER = {"PROSPECTIVE_GRAMMAR_E447.md", "GUIDE_GRAMMAR_E447.md", "grammar_e447.py", "run_grammar_e447.py",
         "fixture_grammar_e447.py", "GENERATED_GRAMMAR_E447.safe.json"}
need = source.need


def stage(expected):
    raw = (ROOT / MANIFEST).read_bytes()
    need(source.pin(expected) and source.digest(raw) == expected, "e447-grammar-source-stage")
    members = {}
    for line in raw.decode("ascii").splitlines():
        pin, name = line.split(maxsplit=1)
        path = ROOT / name
        need(name in PINS.keys() | OTHER and name not in members and source.pin(pin)
             and path.is_file() and not path.is_symlink() and source.digest(path.read_bytes()) == pin,
             "e447-grammar-stage-file")
        members[name] = pin
    need(set(members) == PINS.keys() | OTHER and all(members[k] == v for k,v in PINS.items()),
         "e447-grammar-original-source-binding")
    return members["PROSPECTIVE_GRAMMAR_E447.md"]


class Restrict:
    """Hugging Face generation hook. A completed row allows only registered EOS."""
    def __init__(self, torch, grammars, prompt_width):
        self.torch = torch
        self.grammars = grammars
        self.prompt_width = prompt_width

    def __call__(self, input_ids, scores):
        torch = self.torch
        permitted = torch.full_like(scores, -float("inf"))
        step = input_ids[:, self.prompt_width:].tolist()
        maxima = []
        for i, (language, already) in enumerate(zip(self.grammars, step, strict=True)):
            state = language.state(already)
            ids = tuple(language.transitions(state))
            positions = torch.tensor(ids, dtype=torch.long, device=scores.device)
            kept = scores[i].index_select(0, positions)
            maxima.append(kept.max())
            permitted[i].index_copy_(0, positions, kept)
        need(bool(torch.isfinite(torch.stack(maxima)).all().item()), "e447-nonfinite-best-eligible-logit")
        return permitted


def prepare(args, protocol):
    raw = source.read(args.blind_input, source.SOURCE_INPUT, 4_000_000)
    vocab = grammar.Vocabulary(args.tokenizer_file, args.tokenizer_config)
    entries, report = grammar.census(raw, vocab)
    complete = {"study": grammar.STUDY, "protocol_sha256": protocol, "stage_sha256": args.stage_sha256,
                "original_blind_input_sha256": source.SOURCE_INPUT, "parent_renderer_sha256": grammar.PARENT_RENDERER,
                "tokenizer_sha256": grammar.TOKENIZER_PIN, "tokenizer_config_sha256": grammar.CONFIG_PIN,
                "safe_aggregate_only": True, "candidate_vocabulary_is_visible_payload_only_plus_registered_constants": True,
                **report}
    return entries, vocab, complete


def write_private(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())


def generated_records(model, tokenizer, entries, vocab, generation, torch):
    original = [{"id": e.opaque_id, "input_ids": list(e.input_ids)} for e in entries]
    by_id = {e.opaque_id: e for e in entries}
    # Verify model decode agrees on the exact original prompt byte tape at all rows.
    for entry in entries:
        ids = list(entry.input_ids)
        need(tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) == vocab.decode(ids)
             and tokenizer.encode(vocab.decode(ids), add_special_tokens=False) == ids,
             "e447-model-and-byte-prompt-decode-parity")
    from transformers import LogitsProcessorList
    results, batches = [], Counter()
    start = perf_counter()
    with torch.inference_mode():
        for width, rows in parent.plan_batches(original):
            ids, masks = parent.carrier(rows, width)
            panels = [by_id[row["id"]].grammar for row in rows]
            generated = model.generate(input_ids=torch.tensor(ids, device="cuda", dtype=torch.long),
                                       attention_mask=torch.tensor(masks, device="cuda", dtype=torch.long),
                                       generation_config=generation,
                                       logits_processor=LogitsProcessorList([Restrict(torch, panels, width)]))
            for row, allowed, whole in zip(rows, panels, generated[:,width:].cpu().tolist(), strict=True):
                need(grammar.EOS in whole, "e447-incomplete-grammar-rollout")
                n = whole.index(grammar.EOS) + 1
                need(all(token == grammar.PAD for token in whole[n:]), "e447-only-pad-after-grammar-eos")
                selected = allowed.validate(whole[:n])
                readback = tokenizer.decode(whole[:n-1], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                need(selected == readback, "e447-model-and-byte-output-decode-parity")
                results.append({"id": row["id"], "completion": selected, "generated_tokens": n, "stop_reason": "eos"})
            batches[str(width)] += 1
    torch.cuda.synchronize()
    duration = perf_counter() - start
    results.sort(key=lambda row: row["id"])
    need([r["id"] for r in results] == [e.opaque_id for e in entries], "e447-exact-generated-opaque-roster")
    return results, batches, duration


def run_model(args, protocol):
    entries, vocab, coverage = prepare(args, protocol)
    need(source.digest(source.canonical(coverage)) == args.preflight_sha256,
         "e447-require-independent-blind-preflight-replay")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "e447-one-cuda")
    device = torch.cuda.get_device_properties(0)
    need(device.name == parent.GPU and str(torch.__version__) == "2.8.0+cu128", "e447-exact-parent-runtime")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(436013)
    torch.set_num_threads(1)
    model_bundle.verify_receipt(args.model_receipt, args.model_receipt_sha256)
    begin = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_bundle.MODEL, local_files_only=True)
    need(tokenizer.bos_token_id == 128000 and tokenizer.eos_token_id in parent.EOS,
         "e447-parent-tokenizer-runtime")
    model = AutoModelForCausalLM.from_pretrained(model_bundle.MODEL, dtype=torch.bfloat16,
                                                local_files_only=True, attn_implementation="sdpa").cuda().eval()
    model.requires_grad_(False)
    need(model.config.model_type == "llama" and model.config.vocab_size == 128256, "e447-parent-model-runtime")
    generator = GenerationConfig(max_new_tokens=grammar.CAP, do_sample=False, num_beams=1, pad_token_id=grammar.PAD,
                                 eos_token_id=grammar.EOS, bos_token_id=128000, use_cache=True,
                                 return_dict_in_generate=False)
    torch.cuda.synchronize()
    loading = perf_counter() - begin
    torch.cuda.reset_peak_memory_stats()
    results, batches, elapsed = generated_records(model, tokenizer, entries, vocab, generator, torch)
    need(dict(batches) == coverage["batches_by_width"], "e447-complete-registered-batches")
    prediction_rows = b"".join(source.canonical(r) for r in results)
    receipt = {"study": grammar.STUDY, "protocol_sha256": protocol, "stage_sha256": args.stage_sha256,
               "preflight_sha256": args.preflight_sha256, "original_blind_input_sha256": source.SOURCE_INPUT,
               "reader_parent_stage_sha256": source.PARENT_STAGE, "model_receipt_sha256": args.model_receipt_sha256,
               "predictions_sha256": source.digest(prediction_rows), "views": len(results), "batch_size": parent.BATCH_SIZE,
               "no_owner_key_opened": True, "complete_finite_grammar_replay_passed": True, "max_new_tokens": grammar.CAP,
               "runtime": {"torch": str(torch.__version__), "transformers": transformers.__version__, "gpu": device.name,
                           "dtype": "bfloat16", "tf32": False, "attention": "sdpa", "cuda": torch.version.cuda},
               "generation": {"batches_by_width": dict(batches), "stop_counts": {"eos": len(results)},
                              "selected_eos": grammar.EOS, "model_load_s": loading, "timed_wall_s": elapsed,
                              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                              "generated_tokens": sum(r["generated_tokens"] for r in results)}}
    out = args.output
    need(out.is_absolute() and out.parent.resolve() == out.parent and not out.exists() and not out.is_symlink(),
         "e447-fresh-output-absolute-directory")
    out.mkdir(mode=0o700)
    raw = source.canonical(receipt)
    write_private(out / "predictions.private.jsonl", prediction_rows)
    write_private(out / "predictions.safe.json", raw)
    return source.digest(raw)


def main():
    parser = ArgumentParser(description=__doc__)
    for value in ("blind-input", "tokenizer-file", "tokenizer-config", "output"):
        parser.add_argument("--" + value, required=True, type=Path)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--mode", choices=("preflight", "run"), required=True)
    parser.add_argument("--preflight-sha256")
    parser.add_argument("--model-receipt", type=Path)
    parser.add_argument("--model-receipt-sha256")
    args = parser.parse_args()
    try:
        protocol = stage(args.stage_sha256)
        if args.mode == "preflight":
            need(all(x is None for x in (args.preflight_sha256, args.model_receipt, args.model_receipt_sha256)),
                 "e447-preflight-prohibits-model-inputs")
            _, _, result = prepare(args, protocol)
            print(source.output(args.output, result))
        else:
            need(args.model_receipt is not None and source.pin(args.model_receipt_sha256)
                 and source.pin(args.preflight_sha256), "e447-require-model-and-coverage-pins")
            print(run_model(args, protocol))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError, OverflowError) as error:
        reason = str(error)
        if type(error) is ValueError and reason.startswith("e447-"):
            raise SystemExit(reason) from None
        raise SystemExit("e447-finite-decoder-input-or-computation") from None


if __name__ == "__main__":
    main()
