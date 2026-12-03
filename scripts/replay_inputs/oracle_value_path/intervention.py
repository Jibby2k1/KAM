"""Native protected Llama oracle-route and same-position value interventions.

Only the specified query rows at one layer are edited. The caller supplies the
gold and matched foil blocks from its frozen, token-aligned annotations.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch


class RouteIneligible(ValueError):
    """The gold or matched sham route cannot satisfy the prescribed budget."""


@dataclass(frozen=True)
class RoutePlan:
    stock: torch.Tensor
    oracle: torch.Tensor
    sham: torch.Tensor
    query_rows: tuple
    gold_blocks: tuple
    foil_blocks: tuple
    block_size: int
    route_tile: int
    certificate: dict


def _batch_sets(blocks, batch):
    blocks = tuple(blocks)
    groups = (blocks,) * batch if all(type(block) is int for block in blocks) else blocks
    if len(groups) != batch:
        raise ValueError("provide one block set per batch item or a common block set")
    result = []
    for group in groups:
        group = tuple(group)
        if any(type(block) is not int or block < 0 for block in group):
            raise ValueError("block IDs must be nonnegative integers")
        if len(set(group)) != len(group):
            raise ValueError("block IDs must be unique")
        result.append(group)
    return tuple(result)


def build_route_plan(route, *, token_count, query_rows, gold_blocks, foil_blocks,
                     block_size=64, route_tile=32):
    """Force gold and foil by replacing the same stock slots in the same head.

    Uses native slot order and never evicts block zero, current, previous or an
    already selected gold block. Extra foil candidates are allowed. The sham
    follows the supplied order of omitted, causal, disjoint foil IDs.
    """
    if route.ndim != 4 or route.dtype != torch.int32:
        raise ValueError("native route must be an int32 [batch,head,tile,slot] tensor")
    if min(token_count, route_tile, block_size) < 1 or block_size % route_tile:
        raise ValueError("invalid token, block or tile geometry")
    batch, heads, tiles, budget = route.shape
    if min(batch, heads, budget) < 1 or tiles != (token_count + route_tile - 1) // route_tile:
        raise ValueError("route shape does not match the specified geometry")
    rows = tuple(query_rows)
    if (not rows or any(type(row) is not int or not 0 <= row < token_count for row in rows)
            or sorted(set(rows)) != list(rows)):
        raise ValueError("query rows must be nonempty, in range and strictly increasing")
    gold, foil = _batch_sets(gold_blocks, batch), _batch_sets(foil_blocks, batch)
    for wanted, control in zip(gold, foil):
        if not wanted or set(wanted).intersection(control):
            raise ValueError("provide nonempty gold and disjoint foil block sets")
        if any(block * block_size >= token_count for block in (*wanted, *control)):
            raise ValueError("annotation block falls outside the token bank")

    used_tiles = sorted({row // route_tile for row in rows})
    indices = torch.tensor(used_tiles, dtype=torch.long, device=route.device)
    captured = route.index_select(-2, indices).cpu()
    planned_gold, planned_foil = captured.clone(), captured.clone()
    changed_counts, gold_hits_before, active_budgets = [], [], []
    for item, (wanted, control) in enumerate(zip(gold, foil)):
        for col, tile in enumerate(used_tiles):
            current = tile * route_tile // block_size
            active = min(current + 1, budget)
            anchors = {0, current, max(0, current - 1)}
            if any(block > current for block in wanted):
                raise RouteIneligible("a gold block is outside the causal prefix")
            for head in range(heads):
                stock = captured[item, head, col, :active].tolist()
                selected = set(stock)
                if (len(selected) != active or not anchors.issubset(selected)
                        or stock[0] != current or (active > 1 and stock[1] != current - 1)
                        or any(block < 0 or block > current for block in stock)):
                    raise ValueError("captured route violates native protected slot invariants")
                missing = sorted(block for block in wanted if block not in selected)
                replaceable = [slot for slot in reversed(range(active))
                               if stock[slot] not in anchors and stock[slot] not in wanted]
                alternatives = [block for block in control
                                if block < current and block not in selected]
                amount = len(missing)
                if len(replaceable) < amount:
                    raise RouteIneligible("gold needs more replaceable slots than the protected budget")
                if len(alternatives) < amount:
                    raise RouteIneligible("foil pool cannot match the number of new causal gold blocks")
                for slot, target, sham in zip(replaceable[:amount], missing, alternatives[:amount]):
                    planned_gold[item, head, col, slot] = target
                    planned_foil[item, head, col, slot] = sham
                new_gold = set(planned_gold[item, head, col, :active].tolist())
                new_foil = set(planned_foil[item, head, col, :active].tolist())
                if (len(new_gold) != active or len(new_foil) != active
                        or not anchors.issubset(new_gold & new_foil)
                        or not set(wanted).issubset(new_gold)
                        or new_foil.intersection(wanted) != selected.intersection(wanted)):
                    raise AssertionError("invalid certified route")
                changed_counts.append(amount)
                gold_hits_before.append(len(set(wanted).intersection(selected)))
                active_budgets.append(active)

    oracle, sham = route.clone(), route.clone()
    oracle.index_copy_(-2, indices, planned_gold.to(route.device))
    sham.index_copy_(-2, indices, planned_foil.to(route.device))
    certificate = {
        "query_rows": list(rows),
        "intervened_tiles": len(used_tiles),
        "heads": heads,
        "batch_items": batch,
        "stock_slot_budget": budget,
        "active_slot_range": [min(active_budgets), max(active_budgets)],
        "head_tiles": len(changed_counts),
        "head_tiles_with_gold_insertions": sum(amount > 0 for amount in changed_counts),
        "gold_hits_before": sum(gold_hits_before),
        "gold_insertions": sum(changed_counts),
        "matched_foil_insertions": sum(changed_counts),
        "same_evicted_slot_indices": True,
        "complete_gold_in_oracle": True,
        "stock_gold_preserved_in_sham": True,
    }
    return RoutePlan(route, oracle, sham, rows, gold, foil, block_size, route_tile, certificate)


def _exact(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
            and left.device == right.device
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def same_position_values(recipient, donor, *, blocks=None, block_size=64):
    """Replace only the specified token positions, preserving recipient layout.

    For None, all donor slots are available. The fixed native route and causal
    mask still consume only the selected and visible positions for each head.
    """
    if (recipient.ndim != 4 or donor.shape != recipient.shape or donor.dtype != recipient.dtype
            or donor.device != recipient.device or block_size < 1):
        raise ValueError("donor and recipient must share token geometry, dtype and device")
    if recipient.stride(-1) != 1:
        raise ValueError("the native value bank requires unit stride in the head dimension")
    batch, _, tokens, _ = recipient.shape
    result = torch.empty_strided(recipient.shape, recipient.stride(),
                                 dtype=recipient.dtype, device=recipient.device)
    if blocks is None:
        return result.copy_(donor)
    result.copy_(recipient)
    for batch_id, selected in enumerate(_batch_sets(blocks, batch)):
        for block in selected:
            start = block * block_size
            if start >= tokens:
                raise ValueError("value block falls outside the token bank")
            section = slice(start, min(start + block_size, tokens))
            result[batch_id, :, section].copy_(donor[batch_id, :, section])
    return result


_MODES = {
    "oracle": ("oracle", None),
    "sham": ("sham", None),
    "dense_value": ("oracle", "flash_gold"),
    "dense_value_oracle": ("oracle", "flash_gold"),
    "dense_value_protected": ("stock", "flash"),
    "dense_value_sham": ("sham", "flash"),
    "dense_value_sham_same_route": ("oracle", "flash_sham"),
    "value_self": ("oracle", "self_gold"),
    "value_self_oracle": ("oracle", "self_gold"),
    "value_self_protected": ("stock", "self"),
    "value_self_sham": ("sham", "self"),
    "value_self_sham_same_route": ("oracle", "self_sham"),
}


def _matched_value_cells(plan):
    device = plan.oracle.device
    tiles = [row // plan.route_tile for row in plan.query_rows]
    indices = torch.tensor(tiles, dtype=torch.long, device=device)
    slots = plan.oracle.index_select(-2, indices).cpu()
    matched = torch.zeros(slots.shape[:3], dtype=torch.bool).transpose(1, 2).contiguous()
    by_blocks = {}
    donor_blocks = 0
    for item, (gold, foil_pool) in enumerate(zip(plan.gold_blocks, plan.foil_blocks)):
        for row_index, row in enumerate(plan.query_rows):
            current = row // plan.block_size
            active = min(current + 1, slots.size(-1))
            for head in range(slots.size(1)):
                retained = set(slots[item, head, row_index, :active].tolist())
                amount = len(gold)
                if not set(gold).issubset(retained):
                    raise AssertionError("oracle value sham requires all gold blocks")
                optional = [block for block in foil_pool if block in retained and 0 < block < current - 1]
                if len(optional) < amount:
                    continue
                choice = tuple(optional[:amount])
                by_blocks.setdefault(choice, []).append((item, row_index, head))
                matched[item, row_index, head] = True
                donor_blocks += len(choice)
    return matched.to(device), by_blocks, {
        "matched_value_head_rows": int(matched.sum()),
        "unmatched_value_head_rows": int(matched.numel() - matched.sum()),
        "paired_value_blocks": donor_blocks,
    }


def _same_route_sham(read, q, k, v, plan, donor, by_blocks, rows, reference):
    # A value bank is shared by GQA heads. When per-head sham slots differ,
    # reuse the same native read once per block choice and keep only the heads
    # assigned to that choice. This keeps the original Q/K and GQA ABI.
    selected = reference.clone()
    words_changed = False
    for blocks, cells in by_blocks.items():
        values = same_position_values(v, donor, blocks=blocks, block_size=plan.block_size)
        words_changed |= not _exact(values, v)
        output = read(q, k, values, plan.oracle)
        item, row, head = torch.tensor(cells, dtype=torch.long, device=q.device).T
        selected[item, row, head] = output[item, rows[row], head]
    return selected, {
        "value_words_changed": words_changed,
        "matched_sham_native_reads": len(by_blocks),
        "same_oracle_route_for_value_sham": True,
    }


def replay_rows(read, q, k, v, plan, mode, *, donor=None, value_blocks=None):
    """Replay protected attention and return the selected local intervention.

    read(q, k, v, route) must return native [batch,token,head,dim] writes. The
    same read, Q, K, scale, loop ordering and causal mask are used for each
    value swap. Only the prescribed recipient query rows reach the caller.
    """
    route_name, value_source = _MODES[mode]
    route = getattr(plan, route_name)
    baseline = read(q, k, v, plan.stock)
    audit = dict(plan.certificate)
    rows = torch.tensor(plan.query_rows, dtype=torch.long, device=q.device)
    reference = baseline.index_select(1, rows)
    if value_source is None:
        selected = read(q, k, v, route).index_select(1, rows)
    else:
        self_swap = value_source.startswith("self")
        if self_swap:
            donor = v
        if donor is None:
            raise ValueError("capture same-prompt Flash values before requesting a dense donor")
        if not bool(torch.isfinite(donor).all()):
            raise ValueError("donor value bank is nonfinite")
        if route_name != "stock":
            reference = read(q, k, v, route).index_select(1, rows)
        paired_oracle = value_source.endswith(("gold", "sham"))
        if paired_oracle:
            if (value_blocks is None or tuple(map(set, _batch_sets(value_blocks, q.size(0))))
                    != tuple(map(set, plan.gold_blocks))):
                raise ValueError("paired oracle arms require explicit gold-only value blocks")
            matched, by_blocks, matched_audit = _matched_value_cells(plan)
            audit.update(matched_audit)
        if value_source.endswith("sham"):
            selected, sham_audit = _same_route_sham(read, q, k, v, plan, donor,
                                                    by_blocks, rows, reference)
            audit.update(sham_audit)
        else:
            values = same_position_values(v, donor, blocks=value_blocks, block_size=plan.block_size)
            selected = read(q, k, values, route).index_select(1, rows)
            audit["value_words_changed"] = not _exact(values, v)
            if paired_oracle:
                selected = torch.where(matched[..., None], selected, reference)
        if self_swap:
            audit["value_self_exact"] = _exact(selected, reference)
            if not audit["value_self_exact"] or audit["value_words_changed"]:
                raise AssertionError("same-position self transplant changed native attention bits")
        if paired_oracle and not _exact(selected[~matched], reference[~matched]):
            raise AssertionError("unmatched heads must stay at the exact oracle write")
    if not bool(torch.isfinite(selected).all()) or not bool(torch.isfinite(baseline).all()):
        raise ValueError("nonfinite protected attention output")
    deltas = selected.double() - reference.double()
    norms = deltas.norm(dim=-1)
    changed = (selected.contiguous().view(torch.uint8) != reference.contiguous().view(torch.uint8)).any(-1)
    audit.update({
        "head_writes_evaluated": norms.numel(),
        "changed_head_writes": int(changed.sum()),
        "head_write_delta_l2_mean": float(norms.mean()),
        "head_write_delta_l2_max": float(norms.max()),
        "head_write_delta_linf_max": float(deltas.abs().max()),
        "head_write_delta_reference": "same_route" if value_source is not None else "stock",
    })
    other = torch.ones(baseline.size(1), dtype=torch.bool, device=q.device)
    other[rows] = False
    output = baseline.clone()
    output.index_copy_(1, rows, selected)
    audit["unselected_query_rows_exact"] = _exact(output[:, other], baseline[:, other])
    if not audit["unselected_query_rows_exact"]:
        raise AssertionError("local replay changed an unselected query row")
    return output, audit


class OracleValueAttention:
    """HF Llama attention hook matching the existing protected/Flash runtime."""

    def __init__(self, model, *, layer, query_rows, gold_blocks, foil_blocks,
                 value_blocks=None, protected_layers=None):
        if model.config._attn_implementation != "sdpa":
            raise ValueError("this hook uses the registered Llama SDPA interface")
        all_layers = range(model.config.num_hidden_layers)
        self.protected_layers = frozenset(all_layers if protected_layers is None else protected_layers)
        if type(layer) is not int or layer not in self.protected_layers:
            raise ValueError("the intervention must target a protected layer")
        if not self.protected_layers.issubset(all_layers):
            raise ValueError("protected layer index is out of range")
        self.model, self.layer = model, layer
        self.query_rows = tuple(query_rows)
        self.gold_blocks, self.foil_blocks = gold_blocks, foil_blocks
        self.value_blocks = value_blocks
        self.mode = None
        self.original = None
        self.clear()

    def clear(self):
        self.flash_values = None
        self.binding = None
        self.recipient_qkv = None
        self.plan = None
        self.last_audit = None
        self.visits = 0

    @contextmanager
    def installed(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from transformers.models.llama.modeling_llama import ALL_ATTENTION_FUNCTIONS

        if self.original is not None:
            raise RuntimeError("oracle attention hook is already installed")
        self.original = ALL_ATTENTION_FUNCTIONS["sdpa"]
        ALL_ATTENTION_FUNCTIONS["sdpa"] = self.forward
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                yield self
        finally:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = self.original
            self.original = None

    @torch.inference_mode()
    def run(self, mode, input_ids, *, position_ids=None, forward=None, **kwargs):
        """Run an intervention on one exact recipient layout.

        A custom forward(ids, positions) can reuse the project's terminal-only
        next_logits scorer. The actual Llama body's inputs are audited.
        """
        if self.original is None or self.mode is not None:
            raise RuntimeError("use a non-nested run inside the installed context")
        if mode not in ("flash", "protected", *_MODES):
            raise ValueError(f"unknown intervention mode {mode}")
        if input_ids.ndim != 2 or input_ids.numel() == 0 or input_ids.dtype != torch.long:
            raise ValueError("token IDs must be a nonempty long tensor with shape [batch,token]")
        if "use_cache" in kwargs and kwargs.pop("use_cache") is not False:
            raise ValueError("the intervention uses uncached prefill")
        if "cache_position" in kwargs or kwargs.get("past_key_values") is not None:
            raise ValueError("cached and manually shifted query positions are outside the intervention")
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        if (position_ids.dtype != torch.long or position_ids.device != input_ids.device
                or position_ids.ndim != 2 or position_ids.shape[1] != input_ids.shape[1]
                or position_ids.shape[0] not in (1, input_ids.shape[0])):
            raise ValueError("position IDs must align exactly with the input token rows")
        position_ids = position_ids.expand_as(input_ids).contiguous()
        if self.binding is None:
            self.binding = (input_ids.clone(), position_ids.clone())
        elif not all(_exact(saved, issued) for saved, issued in
                     zip(self.binding, (input_ids, position_ids))):
            raise ValueError("clear the hook before changing donor token or position IDs")
        if forward is not None and kwargs:
            raise ValueError("supply custom forward options through the callable")
        self.mode = mode
        self.last_audit, self.visits = None, 0
        call_check = None
        if forward is not None:
            def verify_body(module, args, call_kwargs):
                actual_ids = call_kwargs.get("input_ids", args[0] if args else None)
                actual_positions = call_kwargs.get("position_ids")
                if (actual_ids is None or actual_positions is None
                        or not _exact(actual_ids, input_ids)
                        or not _exact(actual_positions.expand_as(position_ids), position_ids)
                        or call_kwargs.get("use_cache") is not False
                        or call_kwargs.get("past_key_values") is not None):
                    raise ValueError("custom forward changed bound tokens, positions or cache policy")
                mask = call_kwargs.get("attention_mask")
                if mask is not None and (mask.shape != input_ids.shape or not bool((mask == 1).all())):
                    raise ValueError("custom forward must supply an unpadded token bank")

            call_check = self.model.model.register_forward_pre_hook(verify_body, with_kwargs=True)
        try:
            if forward is None:
                output = self.model(input_ids=input_ids, position_ids=position_ids, use_cache=False, **kwargs)
            else:
                output = forward(input_ids, position_ids)
            if self.visits != 1:
                raise RuntimeError("expected precisely one attention visit at the intervention layer")
            return output
        finally:
            if call_check is not None:
                call_check.remove()
            self.mode = None

    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if self.mode is None:
            raise RuntimeError("call the installed hook through run()")
        target = module.layer_idx == self.layer
        if target:
            self.visits += 1
        if self.mode == "flash" or module.layer_idx not in self.protected_layers:
            if self.mode == "flash" and target:
                if not bool(torch.isfinite(v).all()):
                    raise ValueError("nonfinite Flash donor values")
                self.flash_values = v.detach().clone()
            return self.original(module, q, k, v, mask, dropout=dropout, scaling=scaling, **kwargs)
        if (mask is not None or dropout or not module.is_causal or q.shape[-2] != k.shape[-2]
                or v.shape != k.shape):
            raise ValueError("protected replay requires unpadded, uncached causal prefill")

        from kam_backbone_block_attention import BLOCK, QUERY_TILE, _read_prefill, block_attention, block_routes

        if not target:
            return block_attention(q, k, v, scaling, keep_first=True), None
        if self.recipient_qkv is None:
            if not all(bool(torch.isfinite(x).all()) for x in (q, k, v)):
                raise ValueError("nonfinite protected Q/K/V bank")
            self.recipient_qkv = tuple(x.detach().clone() for x in (q, k, v))
        elif not all(_exact(saved, issued) for saved, issued in zip(self.recipient_qkv, (q, k, v))):
            raise AssertionError("intervention changed the frozen protected recipient Q/K/V")
        if self.mode == "protected":
            result = block_attention(q, k, v, scaling, keep_first=True)
            if not bool(torch.isfinite(result).all()):
                raise ValueError("nonfinite protected stock write")
            return result, None

        route = block_routes(q, k, keep_first=True)
        if self.plan is None:
            self.plan = build_route_plan(route, token_count=q.shape[-2], query_rows=self.query_rows,
                                         gold_blocks=self.gold_blocks, foil_blocks=self.foil_blocks,
                                         block_size=BLOCK, route_tile=QUERY_TILE)
        elif not _exact(route, self.plan.stock):
            raise AssertionError("native protected route did not replay exactly")

        def read(query, key, value, slots):
            return _read_prefill(query, key, value, slots, scaling, None, None, 1)

        result, self.last_audit = replay_rows(read, q, k, v, self.plan, self.mode,
                                              donor=self.flash_values, value_blocks=self.value_blocks)
        return result, None
