#!/usr/bin/env python3
"""Transfer QASPER answerability scores to exact-length SQuAD 2.0 pairs."""

import argparse
from pathlib import Path
from types import ModuleType

import numpy as np

from audit_kam_natural_data import digest
from audit_kam_squad_answerability import PROTOCOL
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, keyed, read


LABELS = ("supported", "unanswerable")
SCORES = ("original_margin", "joint_probe", "paired_only", "margin_probe_blend")
GRADER_SHA = "710840ce2c2c61716334c056777032f24660b83eb9869a451036e6a24d8103c4"
NQ_PROTOCOL = "kam-natural-questions-full-context-feasibility-v1"
NQ_SHARD_PAIRS = 24


def weights(study):
    qasper = read(study/"qasper-choice.json")
    pair = read(study/"objective-choice.json")
    blend = read(study/"blend-choice.json")
    assert pair["fit_sha256"] == qasper["fit_sha256"]
    assert blend["probe_weights"] == qasper["weights"] and blend["probe_bias"] == qasper["bias"]
    return qasper, pair["outcomes"]["paired-only"], blend


def reader_metrics(official, text, answers):
    abstained = text.strip() == "INSUFFICIENT"
    text = "" if abstained else text.strip()
    choices = [s for s in answers if official.normalize_answer(s)] or [""]
    return {"f1": max(official.compute_f1(a, text) for a in choices),
            "em": max(official.compute_exact(a, text) for a in choices), "abstained": abstained}


def run(work, root, source, checkpoints, seed, study="squad", shard=0):
    import torch

    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, generate
    from eval_kam_qasper_sufficiency import audit_prompt, projection, state, unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    config = work/f"{study}-transfer-manifest.json"
    raw = work/f"{study}-pairs.json"
    grader = work/"evaluate-v2.0.py"
    manifest = read(config)
    pairs = read(raw)
    protocol = PROTOCOL if study == "squad" else NQ_PROTOCOL
    assert manifest["protocol"] == protocol and manifest["reader_fixture_sha256"] == digest(raw)
    assert len(pairs) == len(manifest["pairs"]) and len(pairs)*2 % BATCH == 0
    start = shard*NQ_SHARD_PAIRS if study == "nq" else 0
    end = start+NQ_SHARD_PAIRS if study == "nq" else len(pairs)
    assert digest(grader) == GRADER_SHA
    official = ModuleType("publisher_squad_v2")
    exec(compile(grader.read_bytes(), "evaluate-v2.0.py", "exec"), official.__dict__)
    assert torch.cuda.get_device_name() == GPU
    qasper, pairs_fit, blend = weights(work)
    blend_weight = blend["probe_weight"]

    with torch.inference_mode():
        _, model, stack, _, receipt = load_trained(root, source, checkpoints, RUNS.index((seed, "answer_and_abstention")))
        assert receipt["adapter_sha256"] == qasper["adapter_sha256"][str(seed)]
        attention = RaggedAttention(model)
        attention.mode = "tail-32"
        stack.context(None, False)
        tokenizer, token_path = load_locked_tokenizer(root)
        tokenizer_hash = manifest.get("source_sha256",manifest.get("sha256"))["tokenizer"]
        assert digest(token_path) == tokenizer_hash
        marker = tokenizer.encode("INSUFFICIENT", add_special_tokens=False)[0]
        eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1, -1)
        transform = projection(model.config.hidden_size)
        weight = torch.tensor([qasper["weights"], pairs_fit["weights"]], device="cuda", dtype=torch.float32).T
        bias = torch.tensor([qasper["bias"], pairs_fit["bias"]], device="cuda", dtype=torch.float32)
        never = torch.zeros(BATCH, dtype=torch.bool, device="cuda")
        ordered = []
        for r, verified in zip(pairs[start:end], manifest["pairs"][start:end], strict=True):
            if study == "squad":
                assert r["context_sha256"] == verified["context_sha256"]
            else:
                assert abs(r["length_difference"]) <= manifest["max_matched_length_difference"]
                assert r["length_difference"] == len(r["unanswerable"]["ids"])-len(r["supported"]["ids"])
            for label in LABELS:
                case = r[label]
                hash_key = "token_sha256" if study == "squad" else "input_sha256"
                assert len(case["ids"]) == (r["input_tokens"] if study == "squad" else case["input_tokens"])
                assert keyed(case["ids"]) == case[hash_key] == verified[label][hash_key]
                assert bool(case["answers"]) == (label == "supported")
                ordered.append(case)

        records, timing = [], []
        with attention.installed():
            for i in range(0, len(ordered), BATCH):
                current = ordered[i:i+BATCH]
                data, indices, cursor, lengths = batch_tokens(attention, current)
                tolerance = manifest.get("max_matched_length_difference",0)
                assert all(abs(lengths[j]-lengths[j+1]) <= tolerance for j in range(0, len(lengths), 2))
                if i == 0:
                    causal = audit_prompt(model, data, indices, cursor, lengths, transform)
                captured = []

                def observe(m, data, indices, positions):
                    hidden = state(m, data, indices, positions)
                    logits = unembed(m, hidden)
                    scores = (hidden.float() @ transform) @ weight + bias
                    margin = canonical_margin(logits, marker)
                    captured.append(torch.stack((margin, scores[:, 0], scores[:, 1], margin + blend_weight*scores[:, 0]), dim=1))
                    return logits, never

                seq, lens, _, elapsed = generate(model, data, indices, cursor, eos, first_decision=observe)
                timing.append(elapsed)
                for case, ids, n, scores in zip(current, seq, lens, captured[0].tolist(), strict=True):
                    report = reader_metrics(official, tokenizer.decode(ids[:n], skip_special_tokens=True), case["answers"])
                    records.append({"id": case["id"], **report, **dict(zip(SCORES, scores, strict=True))})
    filename = f"transfer-{seed}.json" if study == "squad" else f"transfer-{seed}-{shard}.json"
    write_json(work/filename, {"protocol": protocol, "manifest_sha256": digest(config),
               "seed": seed, "gpu": GPU, "causal": causal, "decoder": "tail-32",
               "adapter_sha256": receipt["adapter_sha256"], "source_sha256": digest(Path(__file__)),
               "score_locks_sha256": {k: digest(work/k) for k in ("qasper-choice.json", "objective-choice.json", "blend-choice.json")},
               "records": records, "timing":timing})


def article_ci(values, titles):
    groups = sorted(set(titles))
    per_article = np.array([values[:, titles == group].mean() for group in groups])
    draws = np.random.default_rng(731739).integers(len(groups), size=(10000, len(groups)))
    return {"pair_mean": float(values.mean()), "article_mean": float(per_article.mean()),
            "article_bootstrap95_given_seeds": np.quantile(per_article[draws].mean(axis=1), (.025, .975)).tolist()}


def load_outcomes(work, study):
    path = work/f"{study}-transfer-manifest.json"
    manifest = read(path)
    qasper, _, _ = weights(work)
    locks = {k: digest(work/k) for k in ("qasper-choice.json", "objective-choice.json", "blend-choice.json")}
    expected = [r[key]["id"] for r in manifest["pairs"] for key in LABELS]
    hashes, data, timing = {}, [], []
    protocol = PROTOCOL if study == "squad" else NQ_PROTOCOL
    for seed in SEEDS:
        suffixes = [""] if study == "squad" else [f"-{shard}" for shard in range(len(manifest["pairs"])//NQ_SHARD_PAIRS)]
        sequence = []
        for suffix in suffixes:
            raw = work/f"transfer-{seed}{suffix}.json"
            packet = read(raw)
            assert packet["manifest_sha256"] == digest(path)
            assert packet["adapter_sha256"] == qasper["adapter_sha256"][str(seed)]
            assert packet["seed"] == seed and packet["protocol"] == protocol
            assert packet["score_locks_sha256"] == locks
            assert packet["causal"] == {"hidden": BATCH*4096, "logits": BATCH*128256}
            sequence.extend(packet["records"])
            hashes[raw.stem] = digest(raw)
            timing.extend(packet.get("timing",[]))
        assert [r["id"] for r in sequence] == expected
        data.append(sequence)
    return manifest, data, timing, hashes


def summarize(work, study="squad", lexical=None):
    path = work/f"{study}-transfer-manifest.json"
    manifest, data, timing, hashes = load_outcomes(work, study)
    qasper, paired, blend = weights(work)

    def values(key):
        return np.array([[r[key] for r in rows] for rows in data])

    titles = np.array([r.get("title_sha256",r["supported"].get("title_sha256")) for r in manifest["pairs"]])
    directions, pair_directions = {}, {}
    for key in SCORES:
        score = values(key)
        delta = score[:, 1::2] - score[:, ::2]
        direction = (delta > 0).astype(float) + .5*(delta == 0)
        pair_directions[key] = direction
        directions[key] = article_ci(direction, titles) | {"range_by_seed": direction.mean(axis=1).tolist()}

    baseline_f1, baseline_em, baseline_abstain = (values(key) for key in ("f1", "em", "abstained"))
    policies = {"ordinary": (None, None), "shared_margin": ("original_margin", qasper["cutoffs"]["tail-32-margin"]["threshold"]),
                "blend": ("margin_probe_blend", blend["choice"]["threshold"]),
                "paired_only": ("paired_only", paired["locked_calibration_choice"]["threshold"])}
    quality, outcomes = {}, {}
    for policy, (score, cutoff) in policies.items():
        selected = (values(score) >= cutoff) if cutoff is not None else np.zeros_like(baseline_abstain)
        rejected = baseline_abstain | selected
        supported_f1 = np.where(selected, 0., baseline_f1)[:, ::2]
        outcomes[policy] = supported_f1, rejected[:, 1::2]
        quality[policy] = {"supported_f1": float(supported_f1.mean()),
                           "supported_em": float(np.where(selected, 0., baseline_em)[:, ::2].mean()),
                           "native_abstention": float(rejected[:, 1::2].mean()),
                           "supported_false_abstention": float(rejected[:, ::2].mean())}
    policy_deltas = {policy: {"supported_f1": article_ci(f1-baseline_f1[:, ::2], titles),
                              "native_abstention": article_ci(rejected.astype(float)-baseline_abstain[:, 1::2], titles)}
                     for policy, (f1, rejected) in outcomes.items() if policy != "ordinary"}
    ranking_delta = {k: article_ci(v-pair_directions["original_margin"], titles)
                     for k, v in pair_directions.items() if k != "original_margin"}
    null_longer = sum(r.get("length_difference",0)>0 for r in manifest["pairs"])
    null_shorter = sum(r.get("length_difference",0)<0 for r in manifest["pairs"])
    assert null_shorter == null_longer
    report = {"protocol": manifest["protocol"], "manifest_sha256": digest(path), "raw_sha256": hashes,
            "pairs": len(titles), "articles": len(set(titles)), "geometry_paired_direction": .5,
            "readout_direction": directions, "direction_delta_vs_margin": ranking_delta,
            "quality_zero_shot": quality, "quality_delta_vs_ordinary": policy_deltas}
    if timing:
        report["batch_seconds"] = {key: dict(zip(("p50","p95"),np.quantile([r[key] for r in timing],(.5,.95)).tolist(),strict=True))
                                   for key in ("first_seconds","generation_seconds")}
    if study == "nq":
        article_ids = {r[label]["title_sha256"] for r in manifest["pairs"] for label in LABELS}
        assert len(article_ids) == 2 * len(titles)
        report["articles"] = len(article_ids)
        report["matched_pair_bootstrap_units"] = len(titles)
        long_band = np.array([r["supported"]["input_tokens"] > 4096 for r in manifest["pairs"]])
        assert np.array_equal(long_band, [r["unanswerable"]["input_tokens"] > 4096 for r in manifest["pairs"]])
        report["input_length_bands"] = {}
        for label, keep in (("2049-4096", ~long_band), ("4097-8128", long_band)):
            lengths = np.array([r["length_difference"] for r in manifest["pairs"]])[keep]
            assert keep.sum() == len(titles)//2 and (lengths > 0).sum() == (lengths < 0).sum()
            report["input_length_bands"][label] = {"pairs": int(keep.sum()),
                "readout_direction": {head: article_ci(v[:, keep], titles[keep]) for head, v in pair_directions.items()},
                "native_abstention": {policy: float(rejected[:, keep].mean()) for policy, (_, rejected) in outcomes.items()},
                "supported_f1": {policy: float(f1[:, keep].mean()) for policy, (f1, _) in outcomes.items()}}
    if lexical is not None:
        assert study == "nq"
        control = read(lexical)
        test = control["test"]
        assert control["test_sha256"] == digest(path) and test["pairs"] == len(titles)
        lexical_scores = test["scores"]
        assert lexical_scores.keys() == set(r[label]["id"] for r in manifest["pairs"] for label in LABELS)
        gaps = np.array([lexical_scores[r["supported"]["id"]]["max_window_bm25"] - lexical_scores[r["unanswerable"]["id"]]["max_window_bm25"]
                         for r in manifest["pairs"]])
        direction = (gaps > 0) + .5*(gaps == 0)
        assert float(direction.mean()) == test["ranking"]["max_window_bm25"]["pair_mean"]
        report["direction_delta_vs_lexical_bm25"] = {name:article_ci(v-direction[None,:],titles)
                                                     for name,v in pair_directions.items()}
        report["lexical_control_sha256"] = digest(lexical)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, fields in (("run", ("work", "root", "source", "checkpoints")), ("summary", ("work", "output"))):
        command = commands.add_parser(name)
        for field in fields:
            command.add_argument(field, type=Path)
        command.add_argument("--study", choices=("squad","nq"), default="squad")
        if name == "run":
            command.add_argument("seed", type=int, choices=SEEDS)
            command.add_argument("--shard",type=int,default=0)
        else:
            command.add_argument("--lexical",type=Path)
    a = parser.parse_args()
    if a.action == "run":
        run(a.work, a.root, a.source, a.checkpoints, a.seed, a.study, a.shard)
    else:
        write_json(a.output, summarize(a.work, a.study, a.lexical))
