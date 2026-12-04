"""Observe the existing engineering prompts through the post-block-16 adapter boundary."""

from dataclasses import dataclass

import torch
from torch import nn

from cube_hooks import HOST_CORNERS
from run_component_case import _check_case, _plan
from run_upstream_stock import HIDDEN, SITE_INDEX
from source_components import SourceComponentExchange
from span_exchange import HOSTS, SourcePositions, SpanExchange, require, same_words, select_rows


CUT_LAYER = 15
GROUPS = ("W", "C")
CROSS_FOR_HOST = {"removed": {"x": "SR", "u": "RS"}, "sham": {"x": "RS", "u": "SR"}}


@dataclass(frozen=True)
class EngineeringInputs:
    positions: SourcePositions
    prompt_width: int
    input_by_host: tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class EndpointCapture:
    banks: dict
    checks: dict


class _AtBoundary(Exception):
    """Private sentinel raised by this call's observer after a verified stock capture."""


def project_engineering_case(case, material, *, ordinal):
    """Project a case from the caller's authenticated original engineering material."""
    require(type(material) is dict and material.get("role") == "engineering"
            and material.get("model_run") is False and material.get("outcomes_read") is False
            and material.get("articles") == 16 and type(ordinal) is int and 0 <= ordinal < 16,
            "an admitted engineering materialization and ordinal are required")
    _check_case(case, ordinal, prior=None, engineering=True, canary=False)
    row = case.row
    target_prefix = tuple(row["target"][:-1])
    sequences = tuple(tuple(row["views"][host]) + target_prefix for host in HOSTS)
    require(all(len(words) == case.width for words in sequences), "the original unpadded input width changed")
    return EngineeringInputs(case.positions, row["prompt_width"], sequences)


def _check_inputs(inputs):
    require(isinstance(inputs, EngineeringInputs) and isinstance(inputs.positions, SourcePositions)
            and type(inputs.prompt_width) is int and inputs.positions.before < inputs.prompt_width
            and len(inputs.positions.witness) == len(inputs.positions.control)
            and type(inputs.input_by_host) is tuple and len(inputs.input_by_host) == len(HOSTS),
            "expected exactly the two admitted engineering host inputs")
    left, right = inputs.input_by_host
    require(type(left) is tuple and type(right) is tuple and len(left) == len(right)
            and inputs.prompt_width <= len(left) < inputs.prompt_width + 32
            and all(type(word) is int and word >= 0 for tape in (left, right) for word in tape)
            and left != right, "the represented engineering input or native width differs")
    editable = set(inputs.positions.union)
    require(all(a == b or index in editable for index, (a, b) in enumerate(zip(left, right, strict=True))),
            "the engineering hosts differ outside the sealed W/C bank")


def _forward_once(backbone, stack, mixed, spans, exchange, cut, next_layer, token_ids, *, device):
    entered = False
    sentinel = _AtBoundary()
    width = len(token_ids)
    ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)

    def stop_at_boundary(_layer, _args, output):
        nonlocal entered
        require(not entered and exchange.calls == dict.fromkeys(exchange.calls, 1)
                and exchange.last is not None and tuple(spans.banks) == ("embedding", "post_block16"),
                "block 16 returned before both independent passive observations")
        outgoing = output[0] if isinstance(output, tuple) and output else output
        require(isinstance(outgoing, torch.Tensor) and outgoing.dtype == torch.bfloat16
                and outgoing.shape == (1, width, exchange.hidden)
                and same_words(select_rows(outgoing, exchange.positions.union), exchange.last.outgoing)
                and same_words(spans.banks["post_block16"].rows, exchange.last.outgoing),
                "block 16 output disagrees with the checked adapter source words")
        entered = True
        raise sentinel

    def reject_late_block(_module, _args):
        raise ValueError("the physical capture attempted to reach block 17")

    stack.reset()
    try:
        stack.context(mask, False)
        with spans.installed(width), exchange.installed(width):
            handles = []
            try:
                handles.append(cut.register_forward_hook(stop_at_boundary))
                handles.append(next_layer.register_forward_pre_hook(reject_late_block, prepend=True))
                with mixed():
                    try:
                        backbone(input_ids=ids, attention_mask=mask, position_ids=positions,
                                 past_key_values=None, use_cache=False)
                    except _AtBoundary as caught:
                        if caught is not sentinel:
                            raise
                        # Release prefix-layer frames and tensors before the second host.
                        caught.__traceback__ = None
                    else:
                        raise ValueError("the stock backbone returned without its registered boundary stop")
            finally:
                for hook in reversed(handles):
                    hook.remove()
        require(entered and spans.audit is None and exchange.audit is None and exchange.issued_rows is None,
                "passive boundary stop or no-edit condition failed")
        return exchange.last
    finally:
        stack.reset()


@torch.inference_mode()
def capture_native_endpoints(model, stack, mixed, inputs, *, device="cuda", hidden=HIDDEN):
    """Run two passive stock prefixes and return exact CPU BF16 row banks.

    The model path stops at layer 15 (block 16). No full model forward,
    downstream block, answer head, answer scoring or source edit is used.
    """
    _check_inputs(inputs)
    backbone = model.model
    require(isinstance(backbone, nn.Module) and not model.training and not backbone.training
            and len(backbone.layers) > CUT_LAYER + 1 and getattr(stack, "active", None) is True
            and type(hidden) is int and hidden > 0, "expected the registered active inference backbone and block cut")
    cut, next_layer = backbone.layers[CUT_LAYER], backbone.layers[CUT_LAYER + 1]
    adapter = stack.modules[SITE_INDEX]
    require(isinstance(cut, nn.Module) and isinstance(next_layer, nn.Module) and cut is not next_layer and cut is not adapter,
            "the native block boundaries and attached adapter must be distinct modules")

    stocks = {}
    for host, ids in zip(HOSTS, inputs.input_by_host, strict=True):
        spans = SpanExchange(backbone.embed_tokens, adapter, inputs.positions, hidden)
        exchange = SourceComponentExchange(adapter, inputs.positions, hidden)
        stocks[host] = _forward_once(backbone, stack, mixed, spans, exchange, cut, next_layer, ids, device=device)
    planned, _ = _plan(stocks, inputs.positions)
    output = {}
    for group in GROUPS:
        positions, indices = inputs.positions.within(group)
        output[group] = {}
        for host in HOSTS:
            own = HOST_CORNERS[host]
            stock = select_rows(stocks[host].outgoing, indices).cpu()
            require(same_words(stock, planned[group][own]), "the same-host W/C diagonal differs from native stock")
            output[group][host] = {
                "stock": stock.squeeze(0),
                **{name: planned[group][corner].squeeze(0) for name, corner in CROSS_FOR_HOST[host].items()},
            }
            require(all(bank.device.type == "cpu" and bank.dtype == torch.bfloat16
                        and bank.shape == (len(positions), hidden) for bank in output[group][host].values()),
                    "an isolated outgoing endpoint lost native words or registered row order")
    return EndpointCapture(output, {"stock_boundary_forwards": 2, "edited_forwards": 0, "answer_head_calls": 0,
                                    "downstream_blocks_executed": 0, "same_host_diagonals_bitwise": True,
                                    "cpu_device_corners_bitwise": True, "unaltered_native_input_shape_and_words": True})
