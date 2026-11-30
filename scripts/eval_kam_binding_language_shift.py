#!/usr/bin/env python3
"""Cross unfamiliar syntax and role names on fixed evidence-binding quartets."""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

from audit_kam_natural_data import digest, stable
from augment_kam_evidence_binding import known_bindings, prior_text
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_binding import Template, WIDTH, dataset, endpoint, normal, quartet, reserve_musique_titles, templates, title_aliases, tokens
from run_kam_evidence_binding import ARMS, DIM, GPU, Readout, SEEDS, fixture, margins, read

PROTOCOL = "kam-binding-language-shift-v1"
CORPORA = ("hotpot", "twowiki")
CONDITIONS = ("both-familiar", "new-roles", "new-grammar", "both-unfamiliar")
TARGET = 256


def surfaces(codec, inputs):
    bank = templates()
    seen_syntax, held_syntax = bank["train"][::6], bank["test"][::3]
    seen_roles, held_roles = bank["train"][:6], bank["test"][:3]
    a, b = inputs
    key = stable(f"{PROTOCOL}:{a['id']}:{b['id']}")
    syntax_one = seen_syntax[int(key[0:4], 16) % len(seen_syntax)]
    syntax_two = held_syntax[int(key[4:8], 16) % len(held_syntax)]
    slots_one = seen_roles[int(key[8:12], 16) % len(seen_roles)].roles
    slots_two = held_roles[int(key[12:16], 16) % len(held_roles)].roles
    cells = {}
    for condition, (syntax, roles) in zip(CONDITIONS, product((syntax_one, syntax_two), (slots_one, slots_two)), strict=True):
        family = Template(PROTOCOL, syntax.note, syntax.request, roles)
        item = quartet(codec, a, b, family)
        if item is None:
            return None
        cells[condition] = item
    reference = cells[CONDITIONS[0]]
    label = [r["gold"] for r in reference["views"]]
    assert all(item["id"] == reference["id"] and item["keys"] == reference["keys"]
               and [r["gold"] for r in item["views"]] == label for item in cells.values())
    return {"id": reference["id"], "keys": reference["keys"], "surface": {k: v["views"] for k, v in cells.items()},
            "syntax_sources": [syntax_one.key, syntax_two.key], "role_pairs": [slots_one, slots_two]}


def freeze(args):
    from tokenizers import Tokenizer

    source = args.binding_root / "frozen" / "binding-manifest.json"
    previous = read(source)
    excluded = set(args.reserved.read_text().split())
    assert previous["supplement"]["new_reservations_sha256"] == digest(args.reserved)
    assert previous["pilot_sha256"] == digest(args.pilot)
    assert previous["source_musique"] == digest(args.musique)
    assert previous["source_hotpotqa"] == {"train": [digest(p) for p in args.hotpot],
                                          "dev": [digest(p) for p in args.hotpot_dev]}
    assert previous["supplement"]["twowiki_source"]["sha256"] == digest(args.twowiki)
    assert previous["encoder"]["files"]["tokenizer.json"] == digest(args.tokenizer)
    codec = Tokenizer.from_file(str(args.tokenizer))
    data = read(args.pilot)
    used = set().union(*(known_bindings(fixture(args.binding_root, previous, name)) for name in previous["panels"]),
                       reserve_musique_titles(args.musique, excluded), prior_text([*args.hotpot, *args.hotpot_dev, args.twowiki], excluded))
    for record in data["pilot_reservations"]:
        used.update({record["id"], *title_aliases(record["endpoint_title"])})
    args.output.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for group in CORPORA:
        paths, allowed = (args.hotpot, ("bridge",)) if group == "hotpot" else ([args.twowiki], ("compositional",))
        rows = []
        for source_row in dataset(paths):
            if source_row["id"] in excluded:
                continue
            parsed = endpoint(source_row, codec, allowed)
            if parsed is not None and not (used & {parsed["id"], normal(parsed["question"]), *parsed["aliases"]}):
                rows.append(parsed)
        rows.sort(key=lambda r: stable(PROTOCOL + r["id"]))
        chosen = []
        for start, a in enumerate(rows):
            first = {a["id"], normal(a["question"]), *a["aliases"]}
            if used & first:
                continue
            for b in rows[start+1:start+101]:
                second = {b["id"], normal(b["question"]), *b["aliases"]}
                if used & second or first & second:
                    continue
                matched = surfaces(codec, (a, b))
                if matched is not None:
                    chosen.append(matched)
                    used.update(first | second)
                    break
            if len(chosen) == TARGET:
                break
        path = args.output / f"language-{group}.json"
        commitments = []
        for row in chosen:
            ids = [tokens(codec, "passage", k["passage"]) for k in row["keys"]]
            for name in CONDITIONS:
                ids.extend(tokens(codec, "query", x["query"]) for x in row["surface"][name])
            commitments.append(stable(json.dumps(ids, separators=(",", ":"))))
        write_json(path, chosen)
        manifests[group] = {"group_ids": [r["id"] for r in chosen], "source_files_sha256": [digest(p) for p in paths],
                            "fixture_sha256": digest(path), "group_token_sha256": commitments}
    write_json(args.output / "language-manifest.json", {"protocol": PROTOCOL, "parent_manifest_sha256": digest(source),
                    "panels": manifests, "conditions": CONDITIONS, "target_groups": TARGET, "min_groups": 200})
    print({name: len(info["group_ids"]) for name, info in manifests.items()})


def score(work, binding, assets):
    from tokenizers import Tokenizer
    import torch
    from run_kam_natural_feasibility import Encoder

    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.get_device_name() == GPU
    lock = binding / "chosen.json"
    selected = read(lock)
    frozen = binding / "frozen" / "binding-manifest.json"
    complete = read(frozen)
    envelope = read(binding / "encoded.json")
    assert selected["encoded_sha256"] == digest(binding / "encoded.json")
    assert envelope["binding_manifest_sha256"] == digest(frozen)
    meta = work / "language-manifest.json"
    manifest = read(meta)
    assert manifest["protocol"] == PROTOCOL and manifest["parent_manifest_sha256"] == digest(frozen)
    assert tuple(manifest["conditions"]) == CONDITIONS
    root = assets / "encoder"
    assert all(digest(root / file) == value for file, value in complete["encoder"]["files"].items())
    codec = Tokenizer.from_file(str(root / "tokenizer.json"))
    encoder = Encoder(root, batch=64)
    completed = {}
    with torch.inference_mode():
        for corpus in CORPORA:
            path = work / f"language-{corpus}.json"
            pins = manifest["panels"][corpus]
            assert digest(path) == pins["fixture_sha256"]
            rows = read(path)
            count = len(rows)
            assert [r["id"] for r in rows] == pins["group_ids"]
            if not rows:
                continue
            for expected, row in zip(pins["group_token_sha256"], rows, strict=True):
                ids = [tokens(codec, "passage", x["passage"]) for x in row["keys"]]
                for name in CONDITIONS:
                    ids.extend(tokens(codec, "query", v["query"]) for v in row["surface"][name])
                assert max(map(len, ids)) <= WIDTH and stable(json.dumps(ids, separators=(",", ":"))) == expected
            started = perf_counter()
            key_vectors = encoder([k["passage"] for row in rows for k in row["keys"]], "passage", max_length=WIDTH).reshape(count, 2, DIM)
            query_vectors = encoder([v["query"] for row in rows for name in CONDITIONS for v in row["surface"][name]],
                                   "query", max_length=WIDTH).reshape(count, len(CONDITIONS)*4, DIM)
            torch.cuda.synchronize()
            encode_time = perf_counter() - started
            gold = torch.tensor([[v["gold"] for name in CONDITIONS for v in row["surface"][name]] for row in rows], device="cuda")
            revisions = {"frozen": [margins(20. * query_vectors @ key_vectors.transpose(1, 2), gold).reshape(
                count, len(CONDITIONS), 4).cpu().tolist()]}
            for arm, settings in selected["selected"].items():
                revisions[arm] = []
                for seed in SEEDS:
                    choice = settings["by_seed"][str(seed)]
                    file = binding / "fits" / str(seed) / choice["checkpoint"]
                    assert digest(file) == choice["checkpoint_sha256"]
                    reader = Readout().cuda().eval()
                    reader.load_state_dict(torch.load(file, weights_only=True))
                    logits = reader(query_vectors, key_vectors, ARMS[arm])
                    reverse = reader(query_vectors, key_vectors.flip(1), ARMS[arm]).flip(2)
                    values = margins(logits, gold)
                    assert torch.equal(values.sign(), margins(reverse, gold).sign()) and torch.isfinite(values).all()
                    revisions[arm].append(values.reshape(count, len(CONDITIONS), 4).cpu().tolist())
            completed[corpus] = {"groups": count, "encoding_seconds": encode_time, "scores": revisions}
    write_json(work / "language-scores.json", {"protocol": PROTOCOL, "language_manifest_sha256": digest(meta),
              "parent_choice_sha256": digest(lock), "source_sha256": digest(Path(__file__)), "seeds": SEEDS, "results": completed})


def summarize(work):
    import numpy as np

    manifest = work / "language-manifest.json"
    spec = read(manifest)
    raw = work / "language-scores.json"
    packet = read(raw)
    assert packet["protocol"] == PROTOCOL and packet["language_manifest_sha256"] == digest(manifest)
    rng = np.random.default_rng(731997)
    report = {}
    for corpus, data in packet["results"].items():
        count = len(spec["panels"][corpus]["group_ids"])
        assert count == data["groups"]
        draws = rng.integers(0, count, (10_000, count))

        def structure(values):
            by_article = values.mean(axis=0)
            estimates = {
                "grammar_cost": (by_article[:, 0] + by_article[:, 1] - by_article[:, 2] - by_article[:, 3]) / 2,
                "role_word_cost": (by_article[:, 0] + by_article[:, 2] - by_article[:, 1] - by_article[:, 3]) / 2,
                "interaction": by_article[:, 0] - by_article[:, 1] - by_article[:, 2] + by_article[:, 3]}
            estimates["grammar_minus_role_word_cost"] = estimates["grammar_cost"] - estimates["role_word_cost"]
            stats = {}
            for name, value in estimates.items():
                lower, upper = np.quantile(value[draws].mean(axis=1), (.025, .975))
                stats[name] = {"estimate": float(value.mean()), "article_bootstrap95_given_seeds": [float(lower), float(upper)],
                               "lower_bound_positive": bool(lower > 0)}
            return {"point_by_condition": dict(zip(CONDITIONS, by_article.mean(axis=0).tolist(), strict=True)),
                    "paired_effects": stats}

        models = {}
        for arm, raw_values in data["scores"].items():
            v = np.asarray(raw_values)
            assert v.shape == (1 if arm == "frozen" else len(SEEDS), count, len(CONDITIONS), 4)
            hits = v > 0
            whole = structure(hits.all(axis=-1).astype(float))
            whole["meets_5pp_loss"] = {name: count >= spec["min_groups"] and change["estimate"] >= .05 and change["lower_bound_positive"]
                                       for name, change in whole["paired_effects"].items() if name.endswith("_cost")}
            models[arm] = {"whole_quartet": whole, "marginal": structure(hits.mean(axis=-1)),
                           "signed_margin": structure(v.mean(axis=-1))}
        report[corpus] = {"groups": count, "arms": models, "encoding_seconds": data["encoding_seconds"]}
    return {"protocol": PROTOCOL, "language_manifest_sha256": digest(manifest), "raw_sha256": {raw.stem: digest(raw)},
            "parent_choice_sha256": packet["parent_choice_sha256"], "corpora": report}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    build = sub.add_parser("freeze")
    for name in ("binding-root", "reserved", "pilot", "musique", "twowiki", "tokenizer", "output"):
        build.add_argument("--"+name, type=Path, required=True)
    for name in ("hotpot", "hotpot-dev"):
        build.add_argument("--"+name, type=Path, required=True, action="append")
    infer = sub.add_parser("score")
    for name in ("work", "binding", "assets"):
        infer.add_argument(name, type=Path)
    sum_ = sub.add_parser("summary")
    sum_.add_argument("work", type=Path)
    sum_.add_argument("output", type=Path)
    args = p.parse_args()
    if args.mode == "freeze":
        freeze(args)
    elif args.mode == "score":
        score(args.work, args.binding, args.assets)
    else:
        write_json(args.output, summarize(args.work))
