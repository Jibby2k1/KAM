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


def run(work, root, source, checkpoints, seed):
    import torch

    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, generate
    from eval_kam_qasper_sufficiency import audit_prompt, projection, state, unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from prepare_kam_long_sparse import load_locked_tokenizer

    config = work/"squad-transfer-manifest.json"
    raw = work/"squad-pairs.json"
    grader = work/"evaluate-v2.0.py"
    manifest = read(config)
    pairs = read(raw)
    assert manifest["protocol"] == PROTOCOL and manifest["reader_fixture_sha256"] == digest(raw)
    assert len(pairs) == len(manifest["pairs"]) and len(pairs)*2 % BATCH == 0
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
        assert digest(token_path) == manifest["source_sha256"]["tokenizer"]
        marker = tokenizer.encode("INSUFFICIENT", add_special_tokens=False)[0]
        eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1, -1)
        transform = projection(model.config.hidden_size)
        weight = torch.tensor([qasper["weights"], pairs_fit["weights"]], device="cuda", dtype=torch.float32).T
        bias = torch.tensor([qasper["bias"], pairs_fit["bias"]], device="cuda", dtype=torch.float32)
        never = torch.zeros(BATCH, dtype=torch.bool, device="cuda")
        ordered = []
        for r, verified in zip(pairs, manifest["pairs"], strict=True):
            assert r["context_sha256"] == verified["context_sha256"]
            for label in LABELS:
                case = r[label]
                assert len(case["ids"]) == r["input_tokens"]
                assert keyed(case["ids"]) == case["token_sha256"] == verified[label]["token_sha256"]
                assert bool(case["answers"]) == (label == "supported")
                ordered.append(case)

        records = []
        with attention.installed():
            for i in range(0, len(ordered), BATCH):
                current = ordered[i:i+BATCH]
                data, indices, cursor, lengths = batch_tokens(attention, current)
                assert all(lengths[j] == lengths[j+1] for j in range(0, len(lengths), 2))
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

                seq, lens, _, _ = generate(model, data, indices, cursor, eos, first_decision=observe)
                for case, ids, n, scores in zip(current, seq, lens, captured[0].tolist(), strict=True):
                    report = reader_metrics(official, tokenizer.decode(ids[:n], skip_special_tokens=True), case["answers"])
                    records.append({"id": case["id"], **report, **dict(zip(SCORES, scores, strict=True))})
    write_json(work/f"transfer-{seed}.json", {"protocol": PROTOCOL, "manifest_sha256": digest(config),
               "seed": seed, "gpu": GPU, "causal": causal, "decoder": "tail-32",
               "adapter_sha256": receipt["adapter_sha256"], "source_sha256": digest(Path(__file__)),
               "score_locks_sha256": {k: digest(work/k) for k in ("qasper-choice.json", "objective-choice.json", "blend-choice.json")},
               "records": records})


def article_ci(values, titles):
    groups = sorted(set(titles))
    per_article = np.array([values[:, titles == group].mean() for group in groups])
    draws = np.random.default_rng(731739).integers(len(groups), size=(10000, len(groups)))
    return {"pair_mean": float(values.mean()), "article_mean": float(per_article.mean()),
            "article_bootstrap95_given_seeds": np.quantile(per_article[draws].mean(axis=1), (.025, .975)).tolist()}


def summarize(work):
    path = work/"squad-transfer-manifest.json"
    manifest = read(path)
    qasper, paired, blend = weights(work)
    expected = [r[key]["id"] for r in manifest["pairs"] for key in LABELS]
    hashes, data = {}, []
    for seed in SEEDS:
        raw = work/f"transfer-{seed}.json"
        packet = read(raw)
        assert packet["manifest_sha256"] == digest(path)
        assert packet["adapter_sha256"] == qasper["adapter_sha256"][str(seed)]
        assert packet["seed"] == seed and packet["protocol"] == PROTOCOL
        for name, value in packet["score_locks_sha256"].items():
            assert digest(work/name) == value
        assert packet["causal"] == {"hidden": BATCH*4096, "logits": BATCH*128256}
        assert [r["id"] for r in packet["records"]] == expected
        data.append(packet["records"])
        hashes[raw.stem] = digest(raw)

    def values(key):
        return np.array([[r[key] for r in rows] for rows in data])

    titles = np.array([r["title_sha256"] for r in manifest["pairs"]])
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
    return {"protocol": PROTOCOL, "manifest_sha256": digest(path), "raw_sha256": hashes,
            "pairs": len(titles), "articles": len(set(titles)), "geometry_paired_direction": .5,
            "readout_direction": directions, "direction_delta_vs_margin": ranking_delta,
            "quality_zero_shot": quality, "quality_delta_vs_ordinary": policy_deltas}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, fields in (("run", ("work", "root", "source", "checkpoints")), ("summary", ("work", "output"))):
        command = commands.add_parser(name)
        for field in fields:
            command.add_argument(field, type=Path)
        if name == "run":
            command.add_argument("seed", type=int, choices=SEEDS)
    a = parser.parse_args()
    if a.action == "run":
        run(a.work, a.root, a.source, a.checkpoints, a.seed)
    else:
        write_json(a.output, summarize(a.work))
