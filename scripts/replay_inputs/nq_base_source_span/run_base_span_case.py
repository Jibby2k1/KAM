"""In-memory untouched-Llama source spans at embeddings and decoder block 16."""
from contextlib import contextmanager
from dataclasses import dataclass

import torch

import native_contract as native
from run_source_span import Case, ORDER
from run_upstream_stock import HIDDEN, NativeLikelihood, answer_likelihood
from span_exchange import CUTS, HOSTS, SETS, SpanExchange, require, same_words


BLOCK = 15
OPPOSITE = dict(zip(HOSTS, reversed(HOSTS), strict=True))
MAIN_FORWARDS = 16
CANARY_EXTRA_FORWARDS = 8


@dataclass(frozen=True)
class BaseCaseReplay:
    record: dict
    controls: dict


class NativeBlockSpanExchange(SpanExchange):
    """Apply the unchanged span mechanics to a Tensor or tuple's hidden tensor.

    The archived fitted adapter hook uses the same boundary convention. A
    passive forward does not replace the output object. An active tuple
    replacement preserves everything except slot zero by object identity.
    """

    def __init__(self, embedding, block, positions, hidden):
        super().__init__(embedding, block, positions, hidden)
        self._block_signature = None

    @property
    def block_abi(self):
        require(self._block_signature is not None, "no native decoder-block output was observed")
        kind, tail = self._block_signature
        return {"kind": kind, "tuple_length": 1 + len(tail) if kind == "tuple" else None,
                "tuple_tail_types": [f"{tail_type.__module__}.{tail_type.__qualname__}" for tail_type in tail]}

    def _observe(self, cut, output, width, keep_embedding, edit):
        if cut == "embedding":
            return super()._observe(cut, output, width, keep_embedding, edit)
        if isinstance(output, torch.Tensor):
            hidden, signature = output, ("tensor", ())
        else:
            require(type(output) is tuple and len(output) > 0 and isinstance(output[0], torch.Tensor),
                    "unsupported native decoder-block output: expected a tensor or builtin tuple with a hidden tensor first")
            hidden, signature = output[0], ("tuple", tuple(type(value) for value in output[1:]))
        if self._block_signature is None:
            self._block_signature = signature
        require(self._block_signature == signature, "native decoder-block output structure changed within the case")
        replacement = super()._observe(cut, hidden, width, keep_embedding, edit)
        if replacement is None or signature[0] == "tensor":
            return replacement
        preserved = (replacement, *output[1:])
        require(type(preserved) is type(output) and len(preserved) == len(output)
                and all(a is b for a, b in zip(preserved[1:], output[1:], strict=True)),
                "source splice altered the non-hidden decoder-block output objects")
        return preserved


def _check_case(case, ordinal, canary):
    require(isinstance(case, Case) and type(ordinal) is int and ordinal >= 0 and type(canary) is bool,
            "an admitted source-span case and opaque ordinal are required")
    row = case.row
    require(type(row) is dict and set(row) == {"id", "prompt_width", "receiver", "views", "target"}
            and type(row["id"]) is str and bool(row["id"]) and type(row["prompt_width"]) is int
            and type(row["receiver"]) is int and case.positions.before == row["receiver"] < row["prompt_width"]
            and len(case.positions.witness) == len(case.positions.control)
            and type(row["views"]) is dict and set(row["views"]) == {"intact", *HOSTS}
            and type(row["target"]) is list and len(row["target"]) > 0
            and all(type(word) is int and 0 <= word < 128000 for word in row["target"]),
            "case identity, disjoint source ranges or teacher-forced target geometry differs")
    for words in row["views"].values():
        require(type(words) is list and len(words) == row["prompt_width"]
                and all(type(word) is int and 0 <= word < native.VOCAB_SIZE for word in words), "native prompt words or width differ")
    removed, sham = (row["views"][host] for host in HOSTS)
    union = set(case.positions.union)
    require(removed != sham and all(a == b or pos in union for pos, (a, b) in enumerate(zip(removed, sham, strict=True))),
            "removed and sham views differ outside the owner-frozen union")


@torch.inference_mode()
def run_case(case, ordinal, *, embedding, block, hidden, score, canary=False):
    """Use an ordinary scorer callback with temporary hooks; save no records.

    `score(prompt_ids, target_ids)` returns existing `NativeLikelihood` words.
    Only the outer caller authenticates model, role, job and case membership.
    """
    _check_case(case, ordinal, canary)
    row, width = case.row, case.width
    exchange = NativeBlockSpanExchange(embedding, block, case.positions, hidden)
    forwards = 0

    def observe(host, target=None):
        nonlocal forwards
        selected = row["target"] if target is None else target
        value = score(row["views"][host].copy(), selected.copy())
        forwards += 1
        require(isinstance(value, NativeLikelihood) and value.words.dtype == torch.float32
                and value.words.shape == (len(selected),) and bool(torch.isfinite(value.words).all())
                and bool((value.words <= 0).all()), "native gold-target likelihood words are not aligned finite FP32 log probabilities")
        return value

    def passive(host, target=None, keep_embedding=True):
        active_width = width if target is None else row["prompt_width"] + len(target) - 1
        with exchange.installed(active_width, keep_embedding=keep_embedding):
            value = observe(host, target)
        return value, exchange.banks

    def splice(cut, host, group, target_bank, donor_bank):
        with exchange.installed(width, cut=cut, group=group, host=target_bank, donor=donor_bank):
            value = observe(host)
        return value, exchange.audit

    stock, banks = {}, {}
    for host in HOSTS:
        plain = observe(host)
        stock[host], banks[host] = passive(host)
        require(same_words(plain.words, stock[host].words), "unhooked and passive stock likelihood words differ")
    if canary:
        for host in HOSTS:
            for cut in CUTS:
                own = banks[host][cut]
                replay, audit = splice(cut, host, "union", own, own)
                require(same_words(replay.words, stock[host].words) and audit["changed_rows"] == 0 and audit["frobenius"] == 0.,
                        "actual native self-union changed stock likelihood or source words")
            actual = row["target"] if len(row["target"]) > 1 else row["target"] * 2
            alternate = [(1 if word == 0 else 0) for word in actual[:-1]] + actual[-1:]
            _, before = passive(host, target=actual, keep_embedding=False)
            _, after = passive(host, target=alternate, keep_embedding=False)
            require(all(before[c].layout == after[c].layout and same_words(before[c].rows, after[c].rows) for c in CUTS),
                    "same-width future answer perturbation altered a source bank")

    results = {cut: {host: {} for host in HOSTS} for cut in CUTS}
    offset = ordinal % len(ORDER)
    for cut, host, group in ORDER[offset:] + ORDER[:offset]:
        donor = OPPOSITE[host]
        value, audit = splice(cut, host, group, banks[host][cut], banks[donor][cut])
        if cut == "embedding" and group == "union":
            # The hook independently requires full issued embedding equality.
            require(same_words(value.words, stock[donor].words), "embedding union did not reproduce exact opposite-host likelihood words")
        results[cut][host][group] = {"score": value.summaries(), "geometry": audit}
    require(forwards == MAIN_FORWARDS + CANARY_EXTRA_FORWARDS * canary
            and all(set(cells) == set(SETS) for cut in results.values() for cells in cut.values()),
            "incomplete registered base source-span schedule")
    return BaseCaseReplay(
        record={"id": row["id"], "stock": {host: stock[host].summaries() for host in HOSTS}, "cuts": results},
        controls={"native_forwards": forwards, "unhooked_passive_likelihood_word_checks": 2,
                  "exact_issued_host_donor_and_outside_row_checks": len(ORDER),
                  "embedding_union_opposite_full_embedding_and_likelihood_word_checks": 2,
                  "self_union_likelihood_word_checks": 4 if canary else 0, "same_width_future_bank_checks": 2 if canary else 0,
                  "native_block_output": exchange.block_abi},
    )


def _require_module_free(stack):
    require(not stack.handles and not stack.modules and stack.active is False, "the untouched reader stack contains active adapters")


def _block(model):
    layers = model.model.layers
    require(not model.training and len(layers) == model.config.num_hidden_layers == 32 and native.LAYERS[1] == BLOCK,
            "the registered native Llama model or decoder placement differs")
    for module in (model.model.embed_tokens, *layers):
        require(not module._forward_hooks and not module._forward_pre_hooks, "pre-existing embedding or decoder hooks on the untouched reader")
    return layers[BLOCK]


@contextmanager
def untouched_stack(model):
    """Bind the existing stock-only reference mode; load no adapter weights."""
    from kam_live_token_factorial import LiveTokenStack

    _block(model)
    stack = LiveTokenStack(model, native.SEEDS[0], "pretrained")
    try:
        stack.active = False
        _require_module_free(stack)
        yield stack
        _require_module_free(stack)
    finally:
        stack.close()


def native_case(model, stack, mixed, case, ordinal, *, canary=False, device="cuda", hidden=HIDDEN):
    """Bind the archived module-free stack and exact base decoder hook point."""
    block = _block(model)

    def score(prompt, target):
        _require_module_free(stack)
        value = answer_likelihood(model, stack, prompt, target, mixed, device=device)
        _require_module_free(stack)
        return value

    return run_case(case, ordinal, embedding=model.model.embed_tokens, block=block, hidden=hidden, score=score, canary=canary)
