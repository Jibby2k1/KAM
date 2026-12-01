"""Compare matched explicit causal/key-validity masks on sealed SemEval quartets."""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
from importlib.metadata import version
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FAMILIES = ("cause-effect", "instrument-agency", "component-whole", "message-topic")
ARMS = ("stock_ordinary", "explicit_ordinary", "explicit_hidden", "explicit_hidden_mutated")
MARKERS = ("Span One", "Span Two")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump_new(path, payload):
    with path.open("x") as f:
        json.dump(payload, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def load(path):
    return json.loads(path.read_bytes())


def blind_context_bounds(prompt, chat):
    assert chat.count(prompt) == 1
    start = prompt.index("\nSentence: ") + len("\nSentence: ")
    end = prompt.index("\nRelation: ", start)
    raw = prompt[start:end]
    steps = []
    for name in MARKERS:
        match = list(re.finditer(r"\[" + name + r": [^\[\]\n]+\]", raw))
        assert len(match) == 1
        steps.append(match[0].span())
    (s0, e0), (s1, e1) = steps
    assert 0 <= s0 < e0 <= s1 < e1 <= len(raw)
    offset = chat.index(prompt) + start
    blank = [(offset+a, offset+b) for a, b in ((0, s0), (e0, s1), (e1, len(raw))) if a < b]
    protected = [(offset+s0, offset+e0), (offset+s1, offset+e1)]
    return blank, protected


def hidden_keys(offsets, blank, protected):
    removed = []
    boundary = 0
    for j, (lo, hi) in enumerate(offsets):
        if hi <= lo:
            continue
        if any(a <= lo and hi <= b for a, b in blank):
            assert all(hi <= a or b <= lo for a, b in protected)
            removed.append(j)
        elif any(lo < b and a < hi for a, b in blank):
            boundary += 1
    assert removed
    return removed, boundary


def read_construction(codec, sample, ids):
    chat = codec.apply_chat_template([{"role": "user", "content": sample["prompt"]}],
                                     tokenize=False, add_generation_prompt=True)
    packed = codec(chat, add_special_tokens=False, return_offsets_mapping=True)
    assert packed["input_ids"] == ids and len(ids) == len(packed["offset_mapping"])
    blank, protected = blind_context_bounds(sample["prompt"], chat)
    hidden, boundary = hidden_keys(packed["offset_mapping"], blank, protected)
    assert min(hidden) > 0 and max(hidden) < len(ids)-1
    return hidden, boundary


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_upstream(protocol):
    import transformers

    require(version("transformers") == protocol["runtime"]["transformers"],
            "Unexpected Transformers version")
    directory = Path(transformers.__file__).resolve().parent
    pins = protocol["transformers_source_sha256"]
    observed = {name: digest(directory / name) for name in pins}
    require(observed == pins, "Transformers causal-mask or SDPA source differs")
    return observed


def causal_boolean(torch, valid):
    width = valid.shape[1]
    position = torch.arange(width, device=valid.device)
    causal = position[None, :] <= position[:, None]
    return (causal[None, None, :, :] & valid[:, None, None, :]).contiguous()


def geometry(torch, ids, blocked_keys, pad, labels, device):
    lengths = [len(row) for row in ids]
    width = max(lengths)
    data = torch.tensor([row + [pad] * (width-len(row)) for row in ids],
                        dtype=torch.long, device=device)
    physical = torch.arange(width, device=device)
    valid = physical[None, :] < torch.tensor(lengths, device=device)[:, None]
    allowed = valid.clone()
    changes = data.clone()
    for batch, (hidden, length) in enumerate(zip(blocked_keys, lengths, strict=True)):
        require(bool(hidden) and 0 < min(hidden) and max(hidden) < length - 1,
                "Hidden set would include framing or final readout")
        allowed[batch, hidden] = False
        old = changes[batch, hidden]
        changes[batch, hidden] = torch.where(old == labels[0], labels[1], labels[0])
    require(torch.equal(valid & ~allowed, changes != data),
            "The exact mutated IDs differ from blocked real keys")
    ordinary, hidden = causal_boolean(torch, valid), causal_boolean(torch, allowed)
    require(ordinary.shape == hidden.shape == (len(ids), 1, width, width)
            and ordinary.dtype == hidden.dtype == torch.bool
            and ordinary.stride() == hidden.stride() and ordinary.is_contiguous() and hidden.is_contiguous(),
            "Explicit mask shapes or strides differ")
    return data, ordinary, hidden, changes, physical.unsqueeze(0), lengths


def explicit_logits(reader, ids, mask, position_ids, real_lengths):
    torch = reader.torch
    read_at = (torch.arange(ids.shape[0], device=ids.device),
               torch.tensor(real_lengths, device=ids.device) - 1)
    with torch.inference_mode():
        out = reader.model.model(input_ids=ids, attention_mask=mask, position_ids=position_ids,
                                 use_cache=False).last_hidden_state[read_at]
        raw = reader.model.lm_head(out)[:, reader.labels]
        require(raw.dtype == torch.bfloat16, "Explicit A/B logits are not BF16")
        values = raw.float().cpu().numpy()
    require(values.shape == (ids.shape[0], 2) and np.isfinite(values).all(),
            "Invalid explicit A/B output")
    return values


def ordinary_bridge(stock, explicit):
    stock_bits, explicit_bits = stock.view(np.uint32), explicit.view(np.uint32)
    require(np.all((stock_bits & 0xFFFF) == 0) and np.all((explicit_bits & 0xFFFF) == 0),
            "Ordinary bridge logits are not exact BF16 widenings")
    old_logits, new_logits = stock.astype(np.float64), explicit.astype(np.float64)
    difference = new_logits - old_logits
    old, new = (value[:, 0] - value[:, 1] for value in (old_logits, new_logits))
    old_sign, new_sign = np.sign(old), np.sign(new)
    return {
        "bf16_bit_matches": int((stock_bits == explicit_bits).sum()),
        "ab_logit_values": int(stock.size),
        "max_absolute_logit_delta": float(np.max(abs(difference))),
        "max_absolute_margin_delta": float(np.max(abs(new-old))),
        "view_choice_or_tie_changes": int((old_sign != new_sign).sum()),
        "view_tie_status_changes": int(((old_sign == 0) != (new_sign == 0)).sum()),
    }


def compare(reader, rows):
    ids = [reader.tokens(row) for row in rows]
    keys, boundary = zip(*(read_construction(reader.codec, row, tokens)
                           for row, tokens in zip(rows, ids, strict=True)))
    data, visible, blocked, changed, positions, lengths = geometry(
        reader.torch, ids, keys, reader.codec.pad_token_id, reader.labels, "cuda")
    stock, stock_lengths = reader.forward(rows)
    require(stock_lengths == lengths, "Stock and explicit paths differ in token lengths")
    original = explicit_logits(reader, data, visible, positions, lengths)
    hidden = explicit_logits(reader, data, blocked, positions, lengths)
    mutated = explicit_logits(reader, changed, blocked, positions, lengths)
    require(np.array_equal(hidden.view(np.uint32), mutated.view(np.uint32)),
            "Explicit hidden/mutated isolation changes raw BF16 A/B bits")
    logits = dict(zip(ARMS, (stock, original, hidden, mutated), strict=True))
    return logits, lengths, list(map(len, keys)), list(boundary), ordinary_bridge(stock, original)


def generated_rows():
    rows = []
    for question, role_sign in (("is the cause?", 1), ("is the effect of that cause?", -1)):
        for reverse in (False, True):
            markers = MARKERS[::-1] if reverse else MARKERS
            prompt = ("Find the marked mention that fills the given role.\n"
                      "Sentence: The [Span One: wind] blew the [Span Two: umbrella] away.\n"
                      f"Relation: cause-effect. The cause produces the effect.\nWhich marked mention {question}\n"
                      f"A. {markers[0]}\nB. {markers[1]}\nAnswer with exactly A or B.")
            rows.append({"prompt": prompt, "alignment": role_sign * (-1 if reverse else 1)})
    return rows


def fixture(protocol):
    import torch
    from transformers import LlamaConfig
    from transformers.masking_utils import create_causal_mask

    observed = verify_upstream(protocol)
    prompt = generated_rows()[0]["prompt"]
    chat = "user:" + prompt + "\nassistant:"
    blanks, protected = blind_context_bounds(prompt, chat)
    hidden, boundary = hidden_keys([(i, i+1) for i in range(len(chat))], blanks, protected)
    require("".join(chat[index] for index in hidden) == "The  blew the  away." and boundary == 0,
            "Character-gap generated fixture differs")
    crossing = [(hidden[0], protected[0][0]+1)] + [(i, i+1) for i in range(protected[0][1], len(chat))]
    require(hidden_keys(crossing, blanks, protected)[1] == 1, "Boundary-crossing token must remain visible")

    data, full, blocked, changed, positions, lengths = geometry(
        torch, [[4, 5, 6, 7, 8], [4, 5, 7], [4, 6, 8, 10], [4, 7, 8, 9, 10]],
        ([1, 3], [1], [2], [1, 3]), 0, (5, 13), "cpu")
    require(lengths == [5, 3, 4, 5] and positions.tolist() == [[0, 1, 2, 3, 4]],
            "Physical positions or unequal padded widths differ")
    hidden_keys_by_row = ({1, 3}, {1}, {2}, {1, 3})
    for row, length in enumerate(lengths):
        for query in range(full.shape[-2]):
            for key in range(full.shape[-1]):
                ordinary_allowed = key <= query and key < length
                blocked_allowed = ordinary_allowed and key not in hidden_keys_by_row[row]
                require(bool(full[row, 0, query, key]) == ordinary_allowed
                        and bool(blocked[row, 0, query, key]) == blocked_allowed,
                        "A causal, padding, or key-visibility fixture cell differs")
    require(bool(blocked.any(dim=-1).all()), "An explicit mask has an empty causal query")
    config = LlamaConfig()
    config._attn_implementation = "sdpa"
    embs = torch.zeros((4, 5, 4))
    for mask in (full, blocked):
        require(create_causal_mask(config, embs, mask, None, positions) is mask,
                "Pinned Transformers did not return the explicit 4D mask unchanged")
    # Test scaled dot-product access directly on finite, generated CPU tensors.
    query = (data + 1).float()[:, None, :, None]
    hidden_value = data.float()[:, None, :, None]
    changed_value = changed.float()[:, None, :, None]
    sdpa = torch.nn.functional.scaled_dot_product_attention
    original = sdpa(query, hidden_value, hidden_value, attn_mask=full)
    masked = sdpa(query, hidden_value, hidden_value, attn_mask=blocked)
    mutated = sdpa(query, changed_value, changed_value, attn_mask=blocked)
    require(torch.equal(masked, mutated) and not torch.equal(original, masked),
            "Synthetic SDPA isolation or efficacy fixture failed")
    return {"passes": True, "transformers_source_sha256": observed, "torch": torch.__version__,
            "mask_shape": list(full.shape), "mask_strides": list(full.stride()),
            "ordinary_and_hidden_entries_checked": 2 * full.numel(),
            "explicit_mask_tensor_returned_unchanged": True, "synthetic_sdpa_isolation_passes": True,
            "no_natural_data_or_model_read": True}


def scoring(root, work, model_path, loader, protocol):
    require(verify_upstream(protocol), "Upstream source receipt missing")
    require(digest(loader) == protocol["stock_reader_sha256"], "Inherited Reader code differs")
    source = root/"private-reader.json"
    require(digest(source) == protocol["reader_input_sha256"], "Frozen SemEval source differs")
    trial_lock = root/"trial-lock.json"
    original = load(trial_lock)
    require(original["backbone_loaders_sha256"]["cuda"] == protocol["stock_reader_sha256"]
            and original["reader_sha256"] == protocol["reader_input_sha256"], "Inherited trial lock differs")
    spec = importlib.util.spec_from_file_location("frozen_llama_role", loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reader = module.Reader(model_path)
    require(all(reader.runtime[key] == value for key, value in protocol["runtime"].items())
            and reader.runtime["model"] == protocol["model"]
            and reader.runtime["revision"] == protocol["model_revision"]
            and reader.runtime["registered_model_pin"] == protocol["registered_model_pin_sha256"]
            and reader.model.config._attn_implementation == "sdpa"
            and next(reader.model.parameters()).dtype == reader.torch.bfloat16
            and not reader.model.training, "Registered SDPA runtime or model differs")
    require(load(work/"cpu-fixture.json")["passes"], "CPU mask fixture missing")
    generated, widths, blocked, boundaries, bridge = compare(reader, generated_rows())
    dump_new(work/"generated-fixture.json", {"passes": True, "four_view_geometry": len(widths),
             "hidden_mutated_bits_exact": int(generated["explicit_hidden"].size),
             "blocked_tokens_per_prompt": blocked, "retained_boundary_tokens_per_prompt": boundaries,
             "stock_bridge": bridge})
    del generated

    private = load(source)
    details, values_checked = {}, 0
    require(set(private) == set(FAMILIES), "Unexpected natural family set")
    for family in FAMILIES:
        pairs = private[family]["literal"]
        require(len(pairs) == 12 and all(len(pair) == 2 for pair in pairs), "Natural pairing differs")
        details[family] = []
        for pair in pairs:
            sources = []
            for rows in pair:
                require(len(rows) == 4 and sorted(row["alignment"] for row in rows) == [-1, -1, 1, 1],
                        "Invalid role/layout quartet")
                logits, n, k, b, bridge = compare(reader, rows)
                values_checked += int(logits["explicit_hidden"].size)
                sources.append({"widths": n, "blocked": k, "boundary_visible": b, "stock_bridge": bridge,
                    "scores": {arm: [(float(a)-float(z))*row["alignment"]
                                     for row, (a, z) in zip(rows, logits[arm], strict=True)] for arm in ARMS}})
            details[family].append(sources)
        print("Scored", family, flush=True)
    require(values_checked == 768, "Incomplete natural isolation parity coverage")
    scores_file = work/"private-scores.json"
    dump_new(scores_file, details)
    dump_new(work/"score-seal.json", {"score_sha256": digest(scores_file),
             "protocol_sha256": digest(HERE/"protocol.json"), "source_input_sha256": digest(source),
             "source_trial_lock_sha256": digest(trial_lock), "runtime": reader.runtime,
             "generated_fixture_sha256": digest(work/"generated-fixture.json"),
             "cpu_fixture_sha256": digest(work/"cpu-fixture.json"), "preopened_gold": False,
             "hidden_mutated_bits_exact": values_checked})


def grade(root, work, protocol):
    labels = root/"private-gold.json"
    new = work/"private-scores.json"
    old = root/"private-scores.json"
    old_seal = load(root/"score-seal.json")
    seal = load(work/"score-seal.json")
    trial_lock = root/"trial-lock.json"
    require(digest(old) == old_seal["private_scores_sha256"]
            and digest(trial_lock) == old_seal["trial_lock_sha256"] == seal["source_trial_lock_sha256"]
            and not old_seal["gold_read"] and old_seal["runtime"] == seal["runtime"], "Prior stock score seal differs")
    require(digest(new) == seal["score_sha256"] and not seal["preopened_gold"]
            and seal["source_input_sha256"] == protocol["reader_input_sha256"]
            and seal["protocol_sha256"] == digest(HERE/"protocol.json")
            and seal["generated_fixture_sha256"] == digest(work/"generated-fixture.json")
            and seal["cpu_fixture_sha256"] == digest(work/"cpu-fixture.json")
            and seal["hidden_mutated_bits_exact"] == 768, "New matched-mask scoring seal differs")
    scores, previous = load(new), load(old)
    margins = {arm: [] for arm in ARMS}
    widths, masked, boundary, ordinary_count = [], [], [], 0
    bridge = {}
    for family in FAMILIES:
        require(len(scores[family]) == len(previous[family]["literal"]) == 12, "Scored family size differs")
        for pair, previous_pair in zip(scores[family], previous[family]["literal"], strict=True):
            require(len(pair) == len(previous_pair) == 2, "Scored pair size differs")
            for source, prior in zip(pair, previous_pair, strict=True):
                require(source["widths"] == prior["tokens"]
                        and source["scores"]["stock_ordinary"] == prior["signed"], "Stock margin readback differs")
                require(len(source["scores"]["stock_ordinary"]) == 4
                        and source["scores"]["explicit_hidden"] == source["scores"]["explicit_hidden_mutated"],
                        "New scores lost quartet or isolation shape")
                ordinary_count += 4
                widths.extend(source["widths"])
                masked.extend(source["blocked"])
                boundary.extend(source["boundary_visible"])
                for key, value in source["stock_bridge"].items():
                    if key.startswith("max_"):
                        bridge[key] = max(value, bridge.get(key, 0.0))
                    else:
                        bridge[key] = bridge.get(key, 0) + value
            for arm in ARMS:
                margins[arm].append([source["scores"][arm] for source in pair])
    require(ordinary_count == len(widths) == len(masked) == len(boundary) == 384
            and bridge["ab_logit_values"] == 768, "Natural readback coverage differs")
    require(digest(labels) == protocol["labels_sha256"], "SemEval label commitment differs")
    gold = load(labels)
    truth = np.asarray([row for family in FAMILIES for row in gold[family]], dtype=np.int8)
    require(truth.shape == (48, 2) and set(truth.flat) == {-1, 1} and np.all(truth.sum(axis=-1) == 0),
            "Unexpected SemEval gold shape")
    metrics, flags, pooled = {}, {}, {}
    for arm, raw in margins.items():
        signed = np.asarray(raw) * truth[:, :, None]
        require(signed.shape == (48, 2, 4), "Natural scores missing views")
        averages = signed.mean(-1)
        pooled[arm] = np.sign(averages)
        flags[arm] = (averages > 0).all(-1).astype(np.int8).reshape(4, 12)
        metrics[arm] = {"pooled_pair_em": float(flags[arm].mean()),
                        "family_complete_pairs": dict(zip(FAMILIES, flags[arm].sum(-1).tolist(), strict=True)),
                        "source_em": float((averages > 0).mean()), "ties": int((averages == 0).sum()),
                        "raw_point_accuracy": float((signed > 0).mean()),
                        "binary_nll": float(np.logaddexp(0, -signed).mean())}
    stock, explicit = (pooled[name] for name in ("stock_ordinary", "explicit_ordinary"))
    bridge.update({
        "source_pooled_choice_or_tie_changes": int((stock != explicit).sum()),
        "source_pooled_tie_status_changes": int(((stock == 0) != (explicit == 0)).sum()),
        "pairs_with_any_source_choice_or_tie_change": int((stock != explicit).any(-1).sum()),
        "pair_correctness_changes": int((flags["stock_ordinary"] != flags["explicit_ordinary"]).sum()),
        "pair_any_tie_status_changes": int(((stock == 0).any(-1) != (explicit == 0).any(-1)).sum()),
    })
    delta = flags["explicit_ordinary"] - flags["explicit_hidden"]
    rng = np.random.default_rng(911461)
    draws = rng.integers(0, 12, size=(8192, 4, 12))
    bounds = np.quantile(np.take_along_axis(delta[None], draws, axis=-1).mean((1, 2)), [.025, .975]).tolist()
    point = float(delta.mean())
    report = {"runtime": seal["runtime"], "score_seal_sha256": digest(work/"score-seal.json"),
              "pairs": 48, "arms": metrics, "primary_delta": point, "paired_95pct": bounds,
              "gate": metrics["explicit_ordinary"]["pooled_pair_em"] >= .40 and point >= .10 and bounds[0] > 0,
              "stock_signed_margins_exact": ordinary_count, "stock_to_explicit_ordinary_bridge": bridge,
              "explicit_hidden_mutated_bits_exact": seal["hidden_mutated_bits_exact"],
              "mask": {"total_hidden": sum(masked), "minimum_per_prompt": min(masked),
                       "maximum_per_prompt": max(masked), "total_hidden_fraction": sum(masked)/sum(widths),
                       "boundary_crossing_still_visible": sum(boundary)}}
    dump_new(work/"aggregate.json", report)
    print({"delta": point, "paired_95pct": bounds, "passed": report["gate"]}, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage, parameters in (("fixture", ("work",)), ("score", ("root", "work", "model", "loader")),
                              ("grade", ("root", "work"))):
        command = stages.add_parser(stage)
        for parameter in parameters:
            command.add_argument(f"--{parameter}", required=True, type=Path)
    args = parser.parse_args()
    protocol = load(HERE/"protocol.json")
    if args.stage == "fixture":
        receipt = fixture(protocol)
        dump_new(args.work/"cpu-fixture.json", receipt)
        print("Explicit 4D causal and padding mask, upstream passthrough, and toy SDPA fixtures passed.")
    elif args.stage == "score":
        scoring(args.root, args.work, args.model, args.loader, protocol)
    else:
        grade(args.root, args.work, protocol)


if __name__ == "__main__":
    main()
