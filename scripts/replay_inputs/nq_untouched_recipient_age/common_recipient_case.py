"""Replay fixed base Llama prefixes and score exact preplanned source-bank words."""

from dataclasses import replace

import torch

from run_base_span_case import BLOCK, NativeBlockSpanExchange, _block, _check_case, _require_module_free
from run_upstream_stock import HIDDEN, NativeLikelihood, answer_likelihood
from span_exchange import HOSTS, require, same_words, select_rows


GROUPS = ("W", "C")
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 256)
DOSES = ("low", "high")


class BoundaryReached(Exception):
    """Local sentinel preventing all suffix and answer-head execution."""


def _host_ids(case, host, device):
    sequence = case.row["views"][host] + case.row["target"][:-1]
    require(len(sequence) == case.width, "base prefix changed native shape")
    ids = torch.tensor([sequence], device=device, dtype=torch.long)
    mask = torch.ones_like(ids, dtype=torch.bool)
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    return ids, mask, positions


@torch.inference_mode()
def base_banks(model, stack, mixed, case, ordinal, *, device="cuda", hidden=HIDDEN):
    """Observe the two frozen output states without any suffix or answer score."""
    _check_case(case, ordinal, False)
    _require_module_free(stack)
    layer = _block(model)
    backbone = model.model
    output = {group: {} for group in GROUPS}
    for host in HOSTS:
        ids, mask, positions = _host_ids(case, host, device)
        exchange = NativeBlockSpanExchange(backbone.embed_tokens, layer, case.positions, hidden)
        sentinel = BoundaryReached()
        stopped = False

        def stop(_module, _args, _output):
            nonlocal stopped
            require(tuple(exchange.banks) == ("embedding", "post_block16")
                    and set(exchange.calls.values()) == {1} and not stopped, "missing exact passive source cut")
            stopped = True
            raise sentinel

        def forbid_suffix(*_):
            raise ValueError("the geometry run entered the frozen decoder suffix")

        stack.reset()
        try:
            stack.context(mask, False)
            with exchange.installed(case.width):
                handle = layer.register_forward_hook(stop)
                forbidden = backbone.layers[BLOCK + 1].register_forward_pre_hook(forbid_suffix, prepend=True)
                try:
                    with mixed():
                        try:
                            backbone(input_ids=ids, attention_mask=mask, position_ids=positions,
                                     past_key_values=None, use_cache=False)
                        except BoundaryReached as caught:
                            require(caught is sentinel, "a different native boundary stopped the prefix")
                            caught.__traceback__ = None
                        else:
                            raise ValueError("native prefix completed beyond its declared source cut")
                finally:
                    forbidden.remove()
                    handle.remove()
            require(stopped and exchange.audit is None, "passive base prefix did not stop at the model cut")
            captured = exchange.banks["post_block16"].rows
            for group in GROUPS:
                _, local = case.positions.within(group)
                output[group][host] = select_rows(captured, local).squeeze(0).cpu()
        finally:
            stack.reset()
    _require_module_free(stack)
    return output


@torch.inference_mode()
def score_case(model, stack, mixed, case, ordinal, expected, plan, *, canary=False, device="cuda", hidden=HIDDEN):
    """Issue only the supplied preflight words on one exact untouched recipient."""
    _check_case(case, ordinal, canary)
    _require_module_free(stack)
    require(plan.passed and plan.base_high_passed, "the base score requires a complete admitted plan")
    backbone = model.model
    exchange = NativeBlockSpanExchange(backbone.embed_tokens, _block(model), case.positions, hidden)
    count = 0

    def observe(host, target=None):
        nonlocal count
        wanted = case.row["target"] if target is None else target
        quality = answer_likelihood(model, stack, case.row["views"][host].copy(), wanted.copy(), mixed, device=device)
        count += 1
        _require_module_free(stack)
        require(isinstance(quality, NativeLikelihood) and quality.words.dtype == torch.float32
                and quality.words.shape == (len(wanted),) and bool(torch.isfinite(quality.words).all())
                and bool((quality.words <= 0).all()), "answer likelihood words lost their native contract")
        return quality

    def passive(host, target=None):
        width = case.width if target is None else case.row["prompt_width"] + len(target) - 1
        with exchange.installed(width):
            quality = observe(host, target)
        return quality, exchange.banks["post_block16"]

    original, banks = {}, {}
    for host in HOSTS:
        plain = observe(host)
        original[host], banks[host] = passive(host)
        require(same_words(plain.words, original[host].words), "passive base stock changed likelihood words")
        for group in GROUPS:
            _, local = case.positions.within(group)
            words = select_rows(banks[host].rows, local).squeeze(0).cpu()
            require(same_words(words, expected[group][host]), "score stock does not reproduce preflight base words")

    def splice(host, group, words):
        origin = banks[host]
        _, local = case.positions.within(group)
        require(words.device.type == "cpu" and words.dtype == torch.bfloat16
                and words.shape == (len(local), hidden) and bool(torch.isfinite(words).all()),
                "the planner did not supply exact CPU BF16 source words")
        bank = origin.rows.clone()
        selected = torch.tensor(local, dtype=torch.long, device=bank.device)
        bank.index_copy_(1, selected, words.unsqueeze(0).to(device=bank.device))
        require(same_words(select_rows(bank, local).squeeze(0).cpu(), words),
                "native device transfer changed the preplanned words")
        donor = replace(origin, rows=bank)
        with exchange.installed(case.width, cut="post_block16", group=group, host=origin, donor=donor):
            quality = observe(host)
        return quality

    for host in HOSTS:
        copied = splice(host, "union", banks[host].rows.squeeze(0).cpu())
        require(same_words(copied.words, original[host].words) and exchange.audit["changed_rows"] == 0,
                "native base self-copy changed stock")
        if canary:
            target = case.row["target"]
            exact = target if len(target) > 1 else target * 2
            alternative = [(1 if word == 0 else 0) for word in exact[:-1]] + exact[-1:]
            _, before = passive(host, exact)
            _, after = passive(host, alternative)
            require(before.layout == after.layout and same_words(before.rows, after.rows),
                    "future answer edit changed same-width frozen source rows")

    def scores(edits):
        return {group: {host: splice(host, group, edits[group][host]).summaries()["mean"]
                        for host in HOSTS} for group in GROUPS}

    arms = {arm: {str(age): {dose: scores(plan.issued[arm][age][dose]) for dose in DOSES}
                  for age in AGES} for arm in ARMS}
    base = {"full": scores(plan.base_full), "high": scores(plan.base_high)}
    require(count == 46 + 4 * canary,
            "the complete stock, self-copy, controls and treatment schedule did not execute")
    return {"id": case.row["id"], "stock": {host: original[host].summaries()["mean"] for host in HOSTS},
            "arms": arms, "base": base}
