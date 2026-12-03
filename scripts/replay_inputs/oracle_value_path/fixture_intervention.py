"""Generated local canary for oracle slots, matched value shams and binding."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from intervention import (OracleValueAttention, RouteIneligible, build_route_plan, replay_rows,
                          same_position_values)

BLOCK, TILE, WIDTH, SLOTS = 2, 1, 18, 5
ROWS = (15, 16)
GOLD = ((1,), (1,))
FOIL = ((5, 4, 3), (4, 2, 3))


def fixture():
    route = torch.zeros(2, 2, WIDTH, SLOTS, dtype=torch.int32)
    for row in range(WIDTH):
        current = row // BLOCK
        bank = [current] + ([current - 1] if current else [])
        bank.extend(range(max(0, current - 1)))
        for batch in range(2):
            for head in range(2):
                chosen = bank[:SLOTS]
                if row in ROWS:
                    older = [4, 2] if head == 0 else [2, 5]
                    chosen = [current, current - 1, *older, 0]
                route[batch, head, row, :len(chosen)] = torch.tensor(chosen)
    generator = torch.Generator().manual_seed(72003)
    q = torch.randn(2, WIDTH, 2, 4, generator=generator).to(torch.bfloat16).transpose(1, 2)
    k, v = (torch.randn(2, WIDTH, 1, 4, generator=generator).to(torch.bfloat16).transpose(1, 2)
            for _ in range(2))
    # Nonzero, signed changes at every possible donor block.
    donor = (v.float() + 2 * torch.arange(WIDTH)[None, None, :, None].float() + 10).bfloat16()
    return route, q, k, v, donor


def native_reference(q, k, v, route):
    """Literal GQA and causal contraction for the generated, small bank."""
    out = torch.empty(q.size(0), q.size(-2), q.size(1), q.size(-1), dtype=q.dtype)
    group = q.size(1) // k.size(1)
    for item in range(q.size(0)):
        for row in range(out.size(1)):
            active = min(row // BLOCK + 1, route.size(-1))
            for head in range(out.size(2)):
                retained = route[item, head, row // TILE, :active].tolist()
                tokens = [pos for block in retained for pos in range(block * BLOCK, (block + 1) * BLOCK)
                          if pos <= row]
                score = (k[item, head // group, tokens].float() @ q[item, head, row].float()) / 2
                out[item, row, head] = score.softmax(0) @ v[item, head // group, tokens].float()
    return out


def reject(error, fn):
    try:
        fn()
    except error:
        return
    raise AssertionError(f"expected {error.__name__}")


def check_geometry(route, q, k, v, donor):
    params = dict(token_count=WIDTH, query_rows=ROWS, block_size=BLOCK, route_tile=TILE)
    plan = build_route_plan(route, gold_blocks=GOLD, foil_blocks=FOIL, **params)
    assert plan.certificate["gold_insertions"] == plan.certificate["matched_foil_insertions"] == 8
    assert plan.certificate["active_slot_range"] == [5, 5]
    assert torch.equal(plan.stock, route)
    for row in ROWS:
        assert plan.oracle[0, 0, row].tolist() == [row // BLOCK, row // BLOCK - 1, 4, 1, 0]
        assert plan.sham[0, 0, row].tolist() == [row // BLOCK, row // BLOCK - 1, 4, 5, 0]
        assert plan.sham[0, 1, row, 3].item() == 4
    reject(RouteIneligible, lambda: build_route_plan(route, gold_blocks=GOLD, foil_blocks=(), **params))
    reject(RouteIneligible, lambda: build_route_plan(route, gold_blocks=(8,), foil_blocks=(3,), **params))
    reject(ValueError, lambda: build_route_plan(route, gold_blocks=(1,), foil_blocks=(1,), **params))

    foil, _ = replay_rows(native_reference, q, k, v, plan, "sham")
    oracle, route_audit = replay_rows(native_reference, q, k, v, plan, "oracle")
    assert route_audit["changed_head_writes"] > 0
    assert not torch.equal(foil[:, ROWS], oracle[:, ROWS])
    assert torch.equal(oracle[:, :15], native_reference(q, k, v, route)[:, :15])
    assert torch.equal(oracle[:, ROWS], native_reference(q, k, v, plan.oracle)[:, ROWS])

    patched = same_position_values(v, donor, blocks=GOLD, block_size=BLOCK)
    assert patched.stride() == v.stride()
    assert torch.equal(patched[:, :, 2:4], donor[:, :, 2:4])
    assert torch.equal(patched[:, :, 4:], v[:, :, 4:])
    assert torch.equal(patched[:, :, :2], v[:, :, :2])
    scored = {}
    for mode in ("dense_value", "dense_value_sham_same_route", "dense_value_protected",
                 "value_self", "value_self_sham_same_route"):
        scored[mode] = replay_rows(native_reference, q, k, v, plan, mode,
                                   donor=donor, value_blocks=GOLD)

    gold_value, active = scored["dense_value"]
    sham_value, sham = scored["dense_value_sham_same_route"]
    assert active["matched_value_head_rows"] == sham["matched_value_head_rows"] == 6
    assert active["unmatched_value_head_rows"] == sham["unmatched_value_head_rows"] == 2
    assert active["paired_value_blocks"] == sham["paired_value_blocks"] == 6
    assert sham["same_oracle_route_for_value_sham"]
    assert active["changed_head_writes"] == sham["changed_head_writes"] == 6
    assert active["head_write_delta_l2_mean"] > 0 and sham["head_write_delta_reference"] == "same_route"
    assert torch.equal(gold_value[0, ROWS, 1], oracle[0, ROWS, 1])
    assert torch.equal(sham_value[0, ROWS, 1], oracle[0, ROWS, 1])
    assert torch.equal(gold_value[0, ROWS, 0], native_reference(q, k, patched, plan.oracle)[0, ROWS, 0])
    background_v = same_position_values(v, donor, blocks=((4,), (4,)), block_size=BLOCK)
    assert torch.equal(sham_value[0, ROWS, 0], native_reference(q, k, background_v, plan.oracle)[0, ROWS, 0])
    stock_read = native_reference(q, k, v, route)
    assert torch.equal(scored["dense_value_protected"][0], stock_read)
    for mode in ("value_self", "value_self_sham_same_route"):
        output, audit = scored[mode]
        assert torch.equal(output, oracle) and audit["value_self_exact"]
        assert audit["changed_head_writes"] == 0 and audit["head_write_delta_l2_mean"] == 0
    assert all(audit["unselected_query_rows_exact"] for _, audit in scored.values())
    reject(ValueError, lambda: replay_rows(native_reference, q, k, v, plan, "dense_value",
                                           donor=donor * float("nan"), value_blocks=GOLD))
    no_sham = build_route_plan(route, gold_blocks=GOLD, foil_blocks=((3,), (3,)), **params)
    no_output, no_audit = replay_rows(native_reference, q, k, v, no_sham, "dense_value",
                                     donor=donor, value_blocks=GOLD)
    assert no_audit["matched_value_head_rows"] == 0 and no_audit["changed_head_writes"] == 0
    assert torch.equal(no_output, oracle)


def check_custom_forward(route, q, k, v, donor):
    cfg = SimpleNamespace(num_hidden_layers=1, _attn_implementation="sdpa")
    site = SimpleNamespace(layer_idx=0, is_causal=True)

    class Body(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            chosen = donor if hook.mode == "flash" else v
            output, _ = hook.forward(site, q, k, chosen, None, scaling=.5)
            return output[:, -1]

    model = SimpleNamespace(config=cfg, model=Body())
    hook = OracleValueAttention(model, layer=0, query_rows=ROWS, gold_blocks=GOLD,
                                foil_blocks=FOIL, value_blocks=GOLD)
    hook.original = lambda *args, **kwargs: (native_reference(q, k, donor, route), None)
    fake = ModuleType("kam_backbone_block_attention")
    fake.BLOCK, fake.QUERY_TILE = BLOCK, TILE
    fake.block_routes = lambda *args, **kwargs: route.clone()
    fake.block_attention = lambda query, key, value, *args, **kwargs: native_reference(query, key, value, route)
    fake._read_prefill = lambda query, key, value, slots, *args: native_reference(query, key, value, slots)

    def project(ids, pos):
        return model.model(input_ids=ids, position_ids=pos, use_cache=False,
                           attention_mask=torch.ones_like(ids, dtype=torch.bool))

    ids = torch.arange(WIDTH).expand(2, -1).contiguous()
    with patch.dict(sys.modules, {"kam_backbone_block_attention": fake}):
        hook.run("flash", ids, forward=project)
        hook.run("protected", ids, forward=project)
        hook.run("oracle", ids, forward=project)
        hook.run("dense_value", ids, forward=project)
        assert hook.last_audit["matched_value_head_rows"] == 6
        reject(ValueError, lambda: hook.run("oracle", ids.roll(1, -1), forward=project))
        reject(ValueError, lambda: hook.run("oracle", ids, forward=lambda x, p: project(x, p + 1)))
        reject(ValueError, lambda: hook.run("oracle", ids, forward=lambda x, p: project(x.roll(1, -1), p)))
        hook.run("value_self", ids, forward=project)
        assert hook.last_audit["value_self_exact"] and hook.mode is None and hook.visits == 1


if __name__ == "__main__":
    torch.set_num_threads(1)
    bank = fixture()
    check_geometry(*bank)
    check_custom_forward(*bank)
    print("Generated oracle, value-only paired shams, exact no-op and input binding passed.")
