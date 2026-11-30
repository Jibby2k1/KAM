#!/usr/bin/env python3
"""Test contextual assignment resolution on frozen mirrored binding quartets."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from audit_kam_natural_data import digest, stable
from eval_kam_binding_language_shift import CONDITIONS, CORPORA
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_binding import WIDTH, tokens
from run_kam_evidence_binding import DIM, GPU, read

PROTOCOL = "kam-binding-contextual-control-v1"
READERS = ("full-llama", "no-note", "names-only", "names-then-e5", "oracle-name-then-e5")
BATCH = 16
LIMIT = 768
INSTRUCTION = "Select the candidate that the request refers to. Use the assignment note if it is present. Reply with A or B.\n\n"
NAME_QUERY = "Passage about {}."


def messages(row, condition, reader):
    keys = row["keys"]
    payload = [k["name" if reader == "names-only" else "passage"] for k in keys]
    for view in row["surface"][condition]:
        task = view["request"] if reader == "no-note" else view["query"]
        for reverse in (0, 1):
            a, b = payload[reverse], payload[1 - reverse]
            yield f"{INSTRUCTION}{task}\n\nCandidate A:\n{a}\n\nCandidate B:\n{b}\n\nChoice:"


def checked_rows(language, corpus, codec):
    import json

    manifest_path = language / "language-manifest.json"
    manifest = read(manifest_path)
    assert tuple(manifest["conditions"]) == CONDITIONS
    pin = manifest["panels"][corpus]
    path = language / f"language-{corpus}.json"
    assert digest(path) == pin["fixture_sha256"]
    rows = read(path)
    assert [r["id"] for r in rows] == pin["group_ids"] and len(rows) == 256
    for expected, row in zip(pin["group_token_sha256"], rows, strict=True):
        ids = [tokens(codec, "passage", k["passage"]) for k in row["keys"]]
        for condition in CONDITIONS:
            ids.extend(tokens(codec, "query", view["query"]) for view in row["surface"][condition])
            gold = [v["gold"] for v in row["surface"][condition]]
            assert len(gold) == 4 and gold[0] == gold[3] != gold[1] == gold[2]
            a,b,c,d,e,f,g,h = messages(row, condition, "no-note")
            assert a == c and b == d and e == g and f == h
        assert max(map(len, ids)) <= WIDTH and stable(json.dumps(ids, separators=(",", ":"))) == expected
    return manifest_path, rows


def run(work, language, binding, assets, model_root, corpus):
    import torch
    from tokenizers import Tokenizer

    from eval_kam_pretrained import pad
    from kam_adapter_preservation import LLAMA_ID, load_registered_model, model_identity
    from run_kam_natural_feasibility import Encoder

    assert torch.cuda.get_device_name() == GPU
    manifest = read(binding / "frozen" / "binding-manifest.json")
    weights = assets / "encoder"
    assert all(digest(weights / name) == value for name, value in manifest["encoder"]["files"].items())
    source, records = checked_rows(language, corpus, Tokenizer.from_file(str(weights / "tokenizer.json")))
    assert read(source)["parent_manifest_sha256"] == digest(binding / "frozen" / "binding-manifest.json")
    model_id, commit, _ = model_identity(model_root)
    assert model_id == LLAMA_ID
    model, tokenizer = load_registered_model(model_root)
    e5 = Encoder(weights, batch=64)
    letter_ids = [tokenizer.encode(token, add_special_tokens=False) for token in ("A", "B")]
    assert all(len(ids) == 1 for ids in letter_ids) and letter_ids[0] != letter_ids[1]
    projection = model.lm_head.weight[[i[0] for i in letter_ids]]

    def llama(texts):
        chats = [tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                               add_generation_prompt=True) for text in texts]
        prompt = tokenizer(chats, add_special_tokens=False).input_ids
        assert max(map(len, prompt)) <= LIMIT
        x, mask = pad(prompt, tokenizer.pad_token_id)
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        state = model.model(input_ids=x, attention_mask=mask, position_ids=positions, use_cache=False).last_hidden_state
        # Retain the registered checkpoint vocabulary arithmetic for the measured scores.
        logits = model.lm_head(state[:, -1])[:, [ids[0] for ids in letter_ids]].float()
        narrow_logits = torch.nn.functional.linear(state[:, -1], projection).float()
        return logits[:, 1] - logits[:, 0], (logits - narrow_logits).abs().max(), [len(p) for p in prompt]

    def second_stage(raw_prediction, names, vectors, mirrored):
        winner_slot = (raw_prediction > 0).long() ^ mirrored
        predicted_names = [pair[index] for pair, index in zip(names, winner_slot.tolist(), strict=True)]
        q = e5([NAME_QUERY.format(title) for title in predicted_names], "query", max_length=WIDTH)
        margin = (q * (vectors[:, 1] - vectors[:, 0])).sum(dim=-1)
        return torch.where(raw_prediction == 0, 0., margin * (1 - 2 * mirrored))

    cases = [(r, condition) for r in records for condition in CONDITIONS]
    payload = {name: [list(messages(r, condition, name)) for r, condition in cases] for name in READERS[:3]}
    assert all(len(row) == 8 for values in payload.values() for row in values)
    with torch.inference_mode():
        keys = e5([k["passage"] for r in records for k in r["keys"]], "passage", max_length=WIDTH).reshape(-1, 2, DIM)
        llama(payload["full-llama"][0] + payload["full-llama"][1])
        e5([NAME_QUERY.format(k["name"]) for k in records[0]["keys"]], "query", max_length=WIDTH)
        timings, output, narrow_error = [], {}, 0.
        iterate = sorted(range(len(cases)), key=lambda i: (max(map(len, payload["full-llama"][i])), i))
        for start in range(0, len(iterate), BATCH // 8):
            group = iterate[start:start+BATCH // 8]
            vectors = keys[torch.tensor([i // len(CONDITIONS) for i in group], device="cuda")].repeat_interleave(8, dim=0)
            names = [[k["name"] for k in cases[i][0]["keys"]] for i in group for _ in range(8)]
            mirrored = torch.tensor([0, 1] * (len(group)*4), device="cuda")
            answer = torch.tensor([v["gold"] for i in group for v in cases[i][0]["surface"][cases[i][1]]
                                   for _ in range(2)], device="cuda") ^ mirrored
            measured, scored, lengths = {}, {}, {}

            def score_llama(name):
                torch.cuda.synchronize()
                began = perf_counter()
                predictions, delta, lens = llama([p for i in group for p in payload[name][i]])
                torch.cuda.synchronize()
                return predictions, float(delta), lens, (perf_counter() - began)*1000

            order = READERS[:3] if (start // (BATCH // 8)) % 2 == 0 else READERS[:3][::-1]
            for name in order:
                scored[name], nd, lengths[name], measured[name] = score_llama(name)
                narrow_error = max(narrow_error, nd)
                if name == "names-only":
                    began = perf_counter()
                    scored["names-then-e5"] = second_stage(scored[name], names, vectors, mirrored)
                    torch.cuda.synchronize()
                    measured["names-then-e5"] = measured[name] + (perf_counter() - began)*1000
            scored["oracle-name-then-e5"] = second_stage((answer*2 - 1).float(), names, vectors, mirrored)
            controls = scored["no-note"].reshape(-1, 2, 2)
            assert torch.equal(controls[:, 0], controls[:, 1])
            assert all(torch.isfinite(x).all() for x in scored.values())
            signed = {name: (x*(answer*2 - 1)).reshape(-1, 4, 2).tolist() for name, x in scored.items()}
            for local, index in enumerate(group):
                output[index] = {name: x[local] for name, x in signed.items()}
            timings.append({"pairs_by_condition": group, "ms": measured, "prompt_tokens": lengths})
    assert len(output) == len(cases)
    write_json(work / f"contextual-{corpus}.json",
               {"protocol": PROTOCOL, "source_sha256": digest(Path(__file__)), "language_manifest_sha256": digest(source),
                "model": model_id, "revision": commit, "gpu": GPU, "largest_narrow_logit_error": narrow_error,
                "results": [output[i] for i in range(len(cases))], "timings": timings})


def summary(work, manifest_path):
    import numpy as np

    rng = np.random.default_rng(862401)
    report, hashes, metadata = {}, {}, {}
    for corpus in CORPORA:
        path = work / f"contextual-{corpus}.json"
        val = read(path)
        assert val["source_sha256"] == digest(Path(__file__)) and val["protocol"] == PROTOCOL
        assert val["language_manifest_sha256"] == digest(manifest_path)
        for name in ("model", "revision", "gpu"):
            assert metadata.setdefault(name, val[name]) == val[name]
        groups = len(read(manifest_path)["panels"][corpus]["group_ids"])
        hashes[path.stem] = digest(path)
        draws = rng.integers(0, groups, (10_000, groups))
        scores = {reader: np.array([v[reader] for v in val["results"]]).reshape(groups, len(CONDITIONS), 4, 2)
                  for reader in READERS}
        views = {name: (x > 0).all(axis=-1) for name, x in scores.items()}
        whole = {name: x.all(axis=-1) for name, x in views.items()}
        assert not whole["no-note"].any() and (scores["no-note"] > 0).mean() <= .5
        report[corpus] = {"groups": groups, "scores": {}, "effects": {}}
        for name, x in scores.items():
            report[corpus]["scores"][name] = {
                "complete_quartet": dict(zip(CONDITIONS, whole[name].mean(axis=0).tolist(), strict=True)),
                "mirrored_view": dict(zip(CONDITIONS, views[name].mean(axis=(0, 2)).tolist(), strict=True)),
                "single_presentation": dict(zip(CONDITIONS, (x > 0).mean(axis=(0, 2, 3)).tolist(), strict=True)),
                "mean_signed_margin": dict(zip(CONDITIONS, x.mean(axis=(0, 2, 3)).tolist(), strict=True)),
                "exact_ties": int((x == 0).sum())}
        for a,b in (("full-llama","no-note"), ("names-only","full-llama"), ("names-then-e5","full-llama")):
            d = whole[a].mean(axis=1) - whole[b].mean(axis=1)
            report[corpus]["effects"][f"{a}-minus-{b}"] = {"point": float(d.mean()),
                "article_bootstrap95": np.quantile(d[draws].mean(axis=1), (.025, .975)).tolist()}
        rows = val["timings"]
        report[corpus]["batch_p50_ms"] = {key: median(r["ms"][key] for r in rows) for key in rows[0]["ms"]}
        report[corpus]["paired_median_reduction_names_e5_vs_full"] = median(
            1 - r["ms"]["names-then-e5"]/r["ms"]["full-llama"] for r in rows)
        report[corpus]["largest_narrow_logit_error"] = val["largest_narrow_logit_error"]
    return {"protocol": PROTOCOL, "language_manifest_sha256": digest(manifest_path), "raw_sha256": hashes,
            "corpora": report, **metadata}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cli = p.add_subparsers(dest="operation", required=True)
    infer = cli.add_parser("run")
    for arg in ("work", "language", "binding", "assets", "model_root"):
        infer.add_argument(arg, type=Path)
    infer.add_argument("corpus", choices=CORPORA)
    summ = cli.add_parser("summary")
    for arg in ("work", "manifest", "output"):
        summ.add_argument(arg, type=Path)
    cfg = p.parse_args()
    if cfg.operation == "run":
        run(cfg.work, cfg.language, cfg.binding, cfg.assets, cfg.model_root, cfg.corpus)
    else:
        write_json(cfg.output, summary(cfg.work, cfg.manifest))
