"""Check source swaps, archived parity and explicit absences on invented BF16 reads."""

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import torch

from fixture_stock_mass import ToyDispatch, fixture_cases, generated_qkv, native
from edge_read import same_words
from native_intervene import raw_margins
import edit_source as worker


HEADS = (4, 2, 16)


def reject(callback, fragment):
    try:
        callback()
    except ValueError as error:
        assert fragment in str(error), str(error)
    else:
        raise AssertionError("an altered source-specificity condition reached the outcome tape")


def inputs():
    cases = fixture_cases()
    blocked = deepcopy(cases[0])
    blocked["id"] = "f" * 64
    cases.append(blocked)
    decisions = []
    for case in cases:
        state = case["match_status"]
        decisions.append({"id": case["id"], "distance_status": state,
                          "nearest_distance_rank": 0 if state == "matched" else None,
                          "mass_match_status": state, "best_mass_distance_rank": 3 if state == "matched" else None,
                          "selected_mass_distance_rank": 3 if state == "matched" else None})
    decisions[-1].update(mass_match_status="mass_error_above_20_percent", selected_mass_distance_rank=None)
    return cases, decisions


def infer_factory(cases, hook, calls):
    generator = torch.Generator().manual_seed(738198)
    operands = {width: [tuple(t.bfloat16() for t in generated_qkv(generator, width, HEADS)) for _ in range(32)]
                for width in sorted({case["width"] for case in cases})}
    modules = [SimpleNamespace(layer_idx=i, is_causal=True) for i in range(32)]

    def infer(tokens, mask, *, manual=None):
        width = tokens.size(1)
        assert mask.all() and tokens.shape == (2, width)
        if hook.hooked:
            assert manual is None
            calls.append((hook.case["id"], hook.arm, tuple(hook.case["evidence"])))
        carry = tokens.float()[:, :, None, None] / 64
        for module, (q, k, v) in zip(modules, operands[width], strict=True):
            query = q + carry.transpose(1, 2).bfloat16()
            if hook.hooked:
                current, _ = hook.forward(module, query, k, v, None, scaling=.25)
            else:
                current, _ = native(module, query, k, v, None, dropout=0., scaling=.25)
                if manual and module.layer_idx in worker.LAYERS:
                    receiver, positions = manual
                    erased = v.clone(memory_format=torch.preserve_format)
                    erased[:, :, list(positions), :] = 0
                    clipped, _ = native(module, query, k, erased, None, dropout=0., scaling=.25)
                    current[:, receiver:] = clipped[:, receiver:]
            carry = current.float().mean(dim=(2, 3), keepdim=True)
        return (current[:, -1, 0, :2].float() * 128).round() / 128

    return infer


def signature(txt):
    return sha256(txt.encode()).hexdigest()


def check_mass_authority(cases, decisions):
    geometry_pin = signature("geometry")
    geometry = {"wire_sha256": signature("wire"), "roster_sha256": signature("roster"), "matched_families": 2}
    keys = list(map(str, worker.SEEDS))
    common = {"geometry_manifest_sha256": geometry_pin, "wire_sha256": geometry["wire_sha256"],
              "geometry_roster_sha256": geometry["roster_sha256"], "protocol_sha256": worker.stock.PROTOCOL_SHA256,
              "development_receipt_sha256": worker.stock.DEVELOPMENT_SHA256, "edge_development_receipt_sha256": worker.held.DEVELOPMENT_SHA256,
              "fixed_seeds": list(worker.SEEDS), "layers_one_based": list(range(9, 17)), "query_heads": 32,
              "families": len(cases), "stock_profile_manifest_sha256": signature("stock"),
              "stock_profile_tape_sha256_by_seed": {seed: signature(seed) for seed in keys},
              "job_ids_by_seed": dict(zip(keys, ("1", "2", "3"), strict=True)), "chooser_sha256": signature("chooser")}
    safe = common | {"study": worker.MASS_STUDY, "answer_orientation_opened": False, "edited_outcomes_read": False,
                     "held_input_used": False, "scope": "development unedited stock only", "private_roster_sha256": signature("private"),
                     "mass_matched_families": 1, "mass_unmatched_families": 3, "geometry_matched_families": 2,
                     "mass_match_status_counts": dict(Counter(row["mass_match_status"] for row in decisions))}
    roster = common | {"study": worker.ROSTER_STUDY, "rank_convention": "zero-based original distance order", "rows": decisions}
    assert worker.admit_mass_release(safe, roster, geometry, geometry_pin, cases) is decisions
    bad = deepcopy(roster)
    bad["rows"][0]["selected_mass_distance_rank"] = 0
    reject(lambda: worker.admit_mass_release(safe, bad, geometry, geometry_pin, cases), "selected mass candidate")
    bad = deepcopy(roster)
    bad["rows"][-1]["selected_mass_distance_rank"] = 3
    reject(lambda: worker.admit_mass_release(safe, bad, geometry, geometry_pin, cases), "selected mass candidate")
    reject(lambda: worker.admit_mass_release(safe | {"edited_outcomes_read": True}, roster, geometry, geometry_pin, cases), "stock-only")


def check_replay(cases, decisions):
    hook = worker.development.attention_type(ToyDispatch, head_layout=HEADS)(None)
    calls = []
    infer = infer_factory(cases, hook, calls)
    stock, combined, refs = [], [], []
    for case, decision in zip(cases, decisions, strict=True):
        groups = worker.planned_senders(case, decision)
        expected = []
        for index in range(worker.held.WORLDS):
            tokens, mask = worker.held.mirror_batch(case, index, "cpu")
            expected.append({arm: (raw_margins(infer(tokens, mask, manual=(case["receiver"], positions)))
                                   if positions is not None else None) for arm, positions in groups.items()})
        stock.append([worker.development.signed_margin_words(row[worker.STOCK]) for row in expected])
        combined.append([worker.development.signed_margin_words(row[worker.COMBINED]) for row in expected])
        refs.append(expected)

    def replay(combined_reference=combined):
        return worker.replay(cases, decisions, stock, combined_reference, infer, hook,
                             raw_margins, same_words, nullcontext, "cpu")

    records = replay()
    world_count = 3 * len(cases)
    assert [arm for _, arm, _ in calls[:2*world_count]] == [worker.development.STOCK, worker.development.SELF] * world_count
    assert calls[2*world_count:3*world_count] == [(case["id"], worker.EXISTING_CUT, tuple(sorted(case["anchor"] + case["evidence"])))
                                                for case in cases for _ in range(3)]
    assert len(calls[3*world_count:]) == 3 * (4 + 1 + 2 + 3)
    for case, decision, result, expected in zip(cases, decisions, records, refs, strict=True):
        assert set(result) == {"id", "width", "receivers", "distance_status", "mass_match_status",
                               "nearest_distance_rank", "selected_mass_distance_rank", "sender_counts", "worlds"}
        assert result["id"] == case["id"] and result["selected_mass_distance_rank"] == decision["selected_mass_distance_rank"]
        for world, reference in zip(result["worlds"], expected, strict=True):
            assert world["margins"] == reference
            assert world["audit"][worker.STOCK] == [] and result["sender_counts"][worker.STOCK] == 0
            for arm in worker.ARMS[1:]:
                audit = world["audit"][arm]
                assert (audit is None) == (reference[arm] is None) == (result["sender_counts"][arm] is None)
                if audit is not None:
                    assert len(audit) == 8 and all(row["action"] == "cut" and row["unregistered_receiver_words_exact"] is True
                                                  and len(row["geometry"]["issued_l2"]) == 2 for row in audit)

    calls.clear()
    corrupted = deepcopy(combined)
    corrupted[-1][-1] = worker.development.signed_margin_words([-500., 500.])
    reject(lambda: replay(corrupted), "combined band cut failed")
    assert len(calls) == 3 * world_count


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        cases, decisions = inputs()
        check_mass_authority(cases, decisions)
        check_replay(cases, decisions)
    print("Generated exact stock, same-value, all-world archived cut gate and masked source-only replay passed")
