"""Natural MuSiQue support, answer, and frozen-loss trial on HiPerGator."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from stat import S_ISDIR
from unittest.mock import patch

import numpy as np
import torch

from kam_adapter_preservation import load_registered_model, model_identity
from native_fisher import AttentionSite
from rare_group import (ARMS, energy_residual, interventions, paragraph_keys,
                        rare_membership, score_diagnostics)

MODE = {
    "support": "\nWhich passage supports the answer? Respond with one passage number.\nRelevant passage number:",
    "answer": "\nAnswer the question with a short phrase.\nAnswer:",
}
FIELDS = ("top_two_marginal_support_exact", "answer_em", "answer_f1", "held_answer_nll")
PHASES = ("support", "greedy_answer", "teacher_nll")
PRIVATE_TRACE_SCHEMA = "kam-musique-natural-private-shard-v1"


def words(text):
    return re.findall(r"\w+", text.casefold())


def hardest_foil(row):
    question = set(words(row["question"]))
    paragraphs = row["paragraphs"]
    return max((i for i, doc in enumerate(paragraphs) if not doc["is_supporting"]),
               key=lambda i: (len(question & set(words(paragraphs[i]["paragraph_text"]))), -i))


def answer_scores(output, answers):
    predicted = words(output)
    greatest = 0.
    exact = 0.
    for answer in answers:
        gold = words(answer)
        overlap = sum((Counter(gold) & Counter(predicted)).values())
        exact = max(exact, float(gold == predicted))
        if gold or predicted:
            greatest = max(greatest, 2 * overlap / (len(gold) + len(predicted)))
    return exact, greatest


def prompt(tokenizer, row, reversed_order, mode):
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    texts = list(reversed(row["paragraphs"])) if reversed_order else row["paragraphs"]
    context = encode("Use the following numbered passages to answer the question.\n")
    if tokenizer.bos_token_id is not None:
        context.insert(0, tokenizer.bos_token_id)
    spans = []
    for i, para in enumerate(texts, 1):
        context.extend(encode(f"\nPassage {i}. {para['title']}\n"))
        start = len(context)
        context.extend(encode(para["paragraph_text"]))
        spans.append((start, len(context)))
    context.extend(encode("\nQuestion: " + row["question"] + MODE[mode]))
    if len(context) > 7968 or len(context) < 256:
        raise ValueError("native passage inventory outside the registered token fence")
    return context, spans, texts


def score_forward(site, ids, spans, arm, amplitude, finite_cap, report_bank=False):
    token_ids = torch.tensor([ids], device="cuda", dtype=torch.long)
    meta = {}
    if arm == "stock" and not report_bank:
        logits, _ = site.forward(token_ids, final_logits_only=True)
        return logits[0, -1].float(), None, None

    stock_operator = site.operator
    calls = 0
    selected = None

    def observe(*args, **kwargs):
        nonlocal calls, selected
        y = stock_operator(*args, **kwargs)
        if calls == site.layer:
            selected = y[0, 0, -1].detach()
        calls += 1
        return y

    def edit(bank):
        k, v, p = bank[:3]
        if selected is None or selected.dtype != torch.bfloat16:
            raise ValueError("registered SDPA head write must be BF16")
        reconstruction = float(bank[5])
        if not np.isfinite(reconstruction) or reconstruction >= .05:
            raise ValueError("native write reconstruction exceeds the BF16 canary")
        if arm == "stock":
            meta["stock"] = p
            rare = rare_membership(p, paragraph_keys(len(p), spans))
            final, dose = p, 0.
        else:
            direction = energy_residual(p, k)
            weights, rare, dose = interventions(p, direction, spans, amplitude, finite_cap)
            final = weights[arm]
        rms, oscillation = score_diagnostics(p, final)
        delta = (final - p) @ v
        head = selected.double()
        # Repeat the issue expression with the original SDPA return values.
        edited = (head + torch.as_tensor(delta, device=head.device)).to(selected.dtype)
        issued_linf = float((edited.double() - head).abs().max().item())
        meta["diagnostics"] = {
            "parent_dose": dose,
            "parent_cap_active": float(0. < abs(dose) < abs(amplitude)),
            "zero_parent_dose": float(dose == 0.),
            "score_rms": rms,
            "score_oscillation": oscillation,
            "empty_rare_group": float(not rare.any()),
            "stock_rare_mass": float(p @ rare),
            "edited_rare_mass": float(final @ rare),
            "requested_head_linf": float(np.max(np.abs(delta))),
            "bf16_issued_head_linf": issued_linf,
            "bf16_zero_issued_write": float(issued_linf == 0.),
            "native_write_reconstruction_linf": reconstruction,
        }
        return None if arm == "stock" else delta

    with patch.object(site, "operator", observe):
        logits, _ = site.forward(token_ids, score_edit=edit, final_logits_only=True)
    return logits[0, -1].float(), meta.get("stock"), meta["diagnostics"]


def measure(site, tokenizer, row, amplitude, finite_cap, max_answer, diagnostics):
    answer = row["answer"]
    aliases = [answer, *row.get("answer_aliases", [])]
    target = tokenizer.encode(" " + answer, add_special_tokens=False)
    if not target or len(target) > 32:
        raise ValueError("held answer exceeds the registered target fence")
    results, stock_strata = [], []
    original_foil = hardest_foil(row)

    def forward(ids, spans, arm, phase):
        logits, probability, issued = score_forward(
            site, ids, spans, arm, amplitude, finite_cap,
            report_bank=phase == "support" and arm == "stock")
        if issued is not None:
            record = diagnostics[phase][arm]
            record.update(issued)
            record["queries"] += 1
        return logits, probability

    for mirror in (False, True):
        retrieval, spans, documents = prompt(tokenizer, row, mirror, "support")
        generation, answer_spans, _ = prompt(tokenizer, row, mirror, "answer")
        labels = [tokenizer.encode(str(n), add_special_tokens=False) for n in range(1, len(spans)+1)]
        if any(len(ids) != 1 for ids in labels) or len({ids[0] for ids in labels}) != len(labels):
            raise ValueError("support tags need distinct single tokens")
        tags = [ids[0] for ids in labels]
        gold = {i for i, p in enumerate(documents) if p["is_supporting"]}
        if len(gold) != 2:
            raise ValueError("the two-hop evidence inventory changed")
        hard_foil = len(documents) - 1 - original_foil if mirror else original_foil
        case = []
        for arm in ARMS:
            score, p = forward(retrieval, spans, arm, "support")
            if p is not None:
                low = [float(p[a:b].mean()) < .1 / len(p) for a, b in spans]
                stock_strata.append((any(low[i] for i in gold), low[hard_foil]))
            chosen = set(np.argsort(-score[tags].cpu().numpy(), kind="stable")[:2])
            generated = []
            for _ in range(max_answer):
                logits, _ = forward(generation + generated, answer_spans, arm, "greedy_answer")
                next_token = int(logits.argmax())
                if next_token == tokenizer.eos_token_id:
                    break
                generated.append(next_token)
                if "\n" in tokenizer.decode(generated):
                    break
            decoded = tokenizer.decode(generated, skip_special_tokens=True).split("\n")[0]
            em, f1 = answer_scores(decoded, aliases)
            nll = []
            for j, token in enumerate(target):
                logits, _ = forward(generation + target[:j], answer_spans, arm, "teacher_nll")
                nll.append(float(-logits.double().log_softmax(0)[token]))
            case.append((float(chosen == gold), em, f1, float(np.mean(nll))))
        results.append(case)
    return np.asarray(results).mean(axis=0), tuple(map(bool, np.any(stock_strata, axis=0)))


def summarize(rows, strata):
    all_rows = np.stack(rows)
    boot = np.random.default_rng(781571)
    result = {}
    for label, select in (("all", [True] * len(rows)),
                          ("low_attention_support", [a for a, _ in strata]),
                          ("low_attention_hard_distractor", [b for _, b in strata])):
        values = all_rows[select]
        item = {"groups": len(values)}
        if len(values):
            draws = boot.integers(len(values), size=(10_000, len(values)))
            item["means"] = dict(zip(ARMS, values.mean(axis=0).tolist(), strict=True))
            for name, a, b in (("energy_minus_rare_hold", 1, 2),
                               ("energy_minus_equal_stock_hold", 1, 3),
                               ("equal_stock_hold_minus_rare_hold", 3, 2)):
                diff = values[:, a] - values[:, b]
                lo, hi = np.quantile(diff[draws].mean(axis=1), [.025, .975], axis=0)
                item[name] = {"mean": diff.mean(axis=0).tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
        result[label] = item
    return result


def diagnostic_means(diagnostics):
    return {phase: {arm: {"queries": values["queries"],
                          "means": {name: value / values["queries"] for name, value in values.items()
                                    if name != "queries"}}
                    for arm, values in arms.items() if values["queries"]}
            for phase, arms in diagnostics.items()}


def new_diagnostics():
    return {phase: {arm: Counter() for arm in ARMS} for phase in PHASES}


def add_diagnostics(total, incoming):
    for phase in PHASES:
        for arm in ARMS:
            total[phase][arm].update(incoming[phase][arm])


def require_private_parent(path):
    directory = path.parent.stat()
    if not S_ISDIR(directory.st_mode) or directory.st_uid != os.geteuid() or directory.st_mode & 0o077:
        raise ValueError("private trace needs an owner-only parent directory")


def run(opts):
    source = opts.source.read_bytes()
    if sha256(source).hexdigest() != opts.pin:
        raise ValueError("private source commitment mismatch")
    records = json.loads(source)["rows"]
    start, stop = opts.start, len(records) if opts.stop is None else opts.stop
    if not 0 <= start < stop <= len(records):
        raise ValueError("shard must be a nonempty contiguous range within the qualified role")
    trace = getattr(opts, "private_trace", None)
    private_rows = None
    if trace is not None:
        require_private_parent(trace)
        if trace.exists() or trace.resolve() == opts.out.resolve():
            raise ValueError("private trace needs a new path distinct from the pooled receipt")
        private_rows = []
    model, tokenizer = load_registered_model(opts.root)
    site = AttentionSite(model, opts.layer)
    rows, strata = [], []
    diagnostic = new_diagnostics()
    with torch.inference_mode():
        for row in records[start:stop]:
            sample_diagnostics = diagnostic if private_rows is None else new_diagnostics()
            scores, flags = measure(site, tokenizer, row, opts.amplitude, opts.finite_cap,
                                    opts.max_answer, sample_diagnostics)
            rows.append(scores)
            strata.append(flags)
            if private_rows is not None:
                add_diagnostics(diagnostic, sample_diagnostics)
                private_rows.append({"source_id": row["id"], "metrics": scores.tolist(),
                                     "strata": list(flags), "diagnostic_sums": sample_diagnostics})
    model_id, revision, _ = model_identity(opts.root)
    receipt = {"study": "kam-musique-rare-key-mass-v2", "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "model": model_id, "revision": revision, "source_commitment": opts.pin, "role": opts.role,
            "role_range": {"start": start, "stop_exclusive": stop, "source_size": len(records)},
            "support_estimand": "both gold numbers in the top two single-position marginal label logits",
            "strata_estimand": "either stock view qualifies; both mirrored views are averaged",
            "hard_distractor": "highest question-word overlap; ties use original source order",
            "metrics": list(FIELDS), "layer": opts.layer, "amplitude": opts.amplitude,
            "maximum_answer_tokens": opts.max_answer,
            "parent_score_finite_cap": opts.finite_cap, "strata": summarize(rows, strata),
            "issued_write_diagnostics": diagnostic_means(diagnostic)}
    if private_rows is not None:
        metadata = {name: value for name, value in receipt.items()
                    if name not in ("strata", "issued_write_diagnostics")}
        metadata["arms"] = list(ARMS)
        payload = (json.dumps({"schema": PRIVATE_TRACE_SCHEMA, "metadata": metadata,
                              "rows": private_rows}, sort_keys=True, allow_nan=False) + "\n").encode()
        # Exclusive creation and explicit 0600 apply even when called outside the CLI.
        with os.fdopen(os.open(trace, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
            out.write(payload)
        receipt["private_trace_sha256"] = sha256(payload).hexdigest()
    return receipt


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("root", "source", "out"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--role", choices=("development", "held"), required=True)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int)
    cli.add_argument("--private-trace", type=Path,
                     help="Optional per-record trace in an owner-only directory on HiPerGator.")
    cli.add_argument("--layer", type=int, default=16)
    cli.add_argument("--amplitude", type=float, default=1/16)
    cli.add_argument("--finite-cap", type=float, default=.5)
    cli.add_argument("--max-answer", type=int, default=16)
    options = cli.parse_args()
    os.umask(0o077)
    result = run(options)
    with options.out.open("x") as out:
        json.dump(result, out, sort_keys=True, allow_nan=False)
        out.write("\n")
