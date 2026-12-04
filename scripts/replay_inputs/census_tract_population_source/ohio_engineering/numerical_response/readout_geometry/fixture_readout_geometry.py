"""Invented native-state hooks, full paired Ohio shape, and owner custody checks."""

from contextlib import nullcontext
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import grade_readout as grade
from fixture_reduce_numerical_formats import OLD_COUNTIES, exact_records, owner_role
import response_stock as response
from readout_binding import (
    INVENTORIES, OLD_ISSUANCE, OLD_WORKER_TAPE, PAIR_SLOTS, SAFE_NAME, TAPE_NAME, TAPE_STUDY, WORKER_STUDY, metadata,
)
from readout_worker import contrast_rows, observe, score_rows
from reduce_readout import summarize, verify_replay


def fails(call, message):
    try:
        call()
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"expected a closed stop matching {message}")


class ToyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.common_drift = False

    def forward(self, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        self.calls += 1
        assert not use_cache and past_key_values is None and bool(attention_mask.all())
        assert torch.equal(position_ids, torch.arange(input_ids.shape[1]).reshape(1, -1))
        one = torch.ones_like(input_ids)
        hidden = torch.stack(((input_ids % 4)+1, one, position_ids+1, one*0), dim=-1).bfloat16()
        if self.common_drift and int(input_ids[0, -1]) == 25:
            hidden[0, -3, 3] += 0.5
        return SimpleNamespace(last_hidden_state=hidden, past_key_values=None)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ToyDecoder()
        self.lm_head = nn.Linear(4, response.VOCABULARY, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            for ids, factor in zip(INVENTORIES.values(), (1., 2.), strict=True):
                self.lm_head.weight[ids[0]] = torch.tensor([factor, 0., 0.5, 0.])
                self.lm_head.weight[ids[1]] = torch.tensor([0., 1., 0., 0.])
                self.lm_head.weight[ids[2]] = torch.tensor([-factor, 0., -0.5, 0.])


def native_fixture(native):
    model = ToyModel().eval()
    raw = [1, 0]
    stock = native.b1_last_logits(model, raw, device="cpu", mixed_precision=nullcontext)
    observed = observe(model, raw, 1, native, device="cpu", mixed_precision=nullcontext, width=4)
    assert native.same_words(stock, observed.logits) and native.same_words(observed.last, observed.old_index)
    assert not model.model._forward_hooks
    frozen = contrast_rows(model.lm_head.weight, width=4)

    def read(words, index):
        return observe(model, words, index, native, device="cpu", mixed_precision=nullcontext, width=4)

    rows = [{"id": "x", response.ABC: raw, response.PREFILL: raw+[16533, 25]},
            {"id": "y", response.ABC: [1, 2, 3], response.PREFILL: [1, 2, 3, 16533, 25]}]
    before = model.model.calls
    records, widths = score_rows(rows, read, frozen, response, native)
    assert widths == [2, 3] and model.model.calls - before == 8
    first = records[0]
    exact = first["geometry"]
    assert exact["common"] == {"same_words": True, "n_changed_words": 0, "delta_l2": 0., "max_abs": 0.}
    assert exact["displacement_l2"] == math.sqrt(5.)
    for inventory, factor in (("bare", 1.), ("space", 2.)):
        pair = exact["pairs"][inventory][0]
        assert pair["delta"] == factor+1.  # Δh=(1,0,2,0)
        assert pair["cosine"] == pair["delta"]/(pair["row_l2"]*math.sqrt(5.))
        assert first["prompts"]["empty"]["logits"][inventory][0]-first["prompts"]["empty"]["logits"][inventory][1] == pair["empty"]
        assert first["prompts"]["prefill"]["logits"][inventory][0]-first["prompts"]["prefill"]["logits"][inventory][1] == pair["prefill"]

    model.model.common_drift = True
    drifted, _ = score_rows(rows, read, frozen, response, native)
    assert drifted[0]["geometry"]["common"] == {"same_words": False, "n_changed_words": 1, "delta_l2": 0.5, "max_abs": 0.5}
    assert drifted[0]["geometry"]["pairs"] == exact["pairs"]
    assert drifted[0]["prompts"] == first["prompts"]
    assert not model.model._forward_hooks

    def wrong(*_, **__):
        raise ValueError("invented native fault")

    with patch.object(native, "b1_last_logits", wrong):
        fails(lambda: read(raw, 1), "invented native fault")
    assert not model.model._forward_hooks


def crossed_fixture():
    labels, ids = owner_role()
    historical = exact_records(labels)
    owner = grade.earlier.owner_views(labels, OLD_COUNTIES, True)
    records = []
    for row, old in zip(labels["rows"], historical, strict=True):
        gold = INVENTORIES["bare"].index(row["answer_token_id"])
        before, after = old[response.ABC], old[response.PREFILL]
        before["choice_logits"] = [0., 0., 0.]
        before["top1_token_id"] = 2048
        after["choice_logits"] = [0., 0., 0.]
        after["choice_logits"][gold] = 4.
        after["top1_token_id"] = INVENTORIES["space"][gold]
        summaries = {
            "empty": {"logits": {"bare": [0., 0., 0.], "space": [0., 0., 0.]},
                      "full_logsumexp": 6., "top1_token_id": before["top1_token_id"]},
            "prefill": {"logits": {"bare": [0., 0., 0.], "space": after["choice_logits"].copy()},
                        "full_logsumexp": 6., "top1_token_id": after["top1_token_id"]},
        }
        # Algebraically matched scalars from orthogonal inventory contrast rows.
        pairs = {}
        for inventory in INVENTORIES:
            values = summaries["prefill"]["logits"][inventory]
            pairs[inventory] = [{"empty": 0., "prefill": values[a]-values[b], "delta": values[a]-values[b],
                                 "row_l2": 4., "cosine": (values[a]-values[b])/4.}
                                for a, b in PAIR_SLOTS]
        records.append({"id": row["id"], "prompts": summaries,
                        "geometry": {"displacement_l2": 1., "pairs": pairs,
                                     "common": {"same_words": True, "n_changed_words": 0, "delta_l2": 0., "max_abs": 0.}}})
    verified = verify_replay(records, historical, ids)
    result = summarize(verified, owner, ids)
    assert result["exact_archived_replay"] == {"prompt_cells": 1728, "top_ids": 1728, "score_words": 5184}
    assert result["cells"]["empty_space"]["top_menu_tie"] == 864
    assert result["cells"]["prefill_space"]["complete_strict_families"] == 24
    expected = {"estimate": 1., "descriptive_pointwise_95_interval": [1., 1.], "by_position": [1.]*4}
    assert result["paired_contrasts"]["prefill_minus_empty_space"]["complete_strict_rate"] == expected
    assert abs(result["cells"]["empty_space"]["conditional_nll"] - math.log(3.)) < 1e-14
    assert abs(result["cells"]["empty_space"]["log_inventory_mass"] - (math.log(3.) - 6.)) < 1e-14
    assert result["cells"]["prefill_space"]["unrestricted_gold"] == 864
    assert result["readout_geometry"]["by_inventory"]["space"]["strict_both_foil_view_counts"]["represented"]["prefill_only"] == 864
    safe = json.dumps(result, allow_nan=False)
    assert ids[0] not in safe and "choice_logits" not in safe and "county_ids" not in safe

    wrong = deepcopy(records)
    wrong[0]["prompts"]["empty"]["logits"]["bare"][0] = -0.
    fails(lambda: verify_replay(wrong, historical, ids), "score or unrestricted")
    wrong = deepcopy(records)
    wrong[1]["prompts"]["empty"]["top1_token_id"] += 1
    fails(lambda: verify_replay(wrong, historical, ids), "score or unrestricted")
    wrong = deepcopy(records)
    wrong[1]["geometry"]["pairs"]["space"][0]["cosine"] = 0.2
    fails(lambda: verify_replay(wrong, historical, ids), "angle")
    return records, historical, labels, ids


def execution_and_custody(native, stock):
    records, old, labels, ids = crossed_fixture()
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        output = root/"new"
        output.mkdir(mode=0o700)
        role = root/"role"
        args = SimpleNamespace(worker_dir=output, worker_job="22", out=root/"grade.safe.json",
                               role_dir=role, old_worker_dir=root/"archive",
                               old_protocol=root/"old-protocol", old_grade=root/"old-grade",
                               old_role_stage_manifest=root/"role-stage", old_worker_stage_manifest=root/"old-worker-stage",
                               stage_manifest=root/"new-stage", stage_sha256="9"*64, protocol=root/"PROSPECT.md",
                               protocol_sha256="8"*64, response_helper=root/"response", stock_helper=root/"stock",
                               native_helper=root/"native", prior_issuance=root/"prior-issuance",
                               prior_grade=root/"prior-grade", prior_orientation=root/"prior-owner")
        wire = "2"*64
        blind_rows = [{"id": identifier, response.ABC: [7]*(25+i%4)} for i, identifier in enumerate(ids)]
        header = metadata(SimpleNamespace(**vars(args), wire_sha256=wire, issuance_sha256=OLD_ISSUANCE),
                          stock, native, args.worker_job, [25, 28])
        tape = output/TAPE_NAME
        digest = native.write_once(tape, header | {"study": TAPE_STUDY, "records": records})
        args.worker_receipt_sha256 = native.write_once(output/SAFE_NAME, header | {
            "study": WORKER_STUDY, "score_tape_sha256": digest})
        admitted, admitted_pin = grade.authenticate_new(args, stock, native, wire, blind_rows)
        assert admitted_pin == digest and admitted == records

        old_drift = deepcopy(old)
        old_drift[-1][response.PREFILL]["choice_logits"][0] += 1.
        real_signed = grade.prior.signed_json
        orientation_calls = []

        def orientation_spy(path, *rest):
            if path.name == "orientation.private.json":
                orientation_calls.append(path)
                return labels
            return real_signed(path, *rest)

        with patch.object(grade, "load_response", return_value=SimpleNamespace(load_stock_helper=lambda _: stock)), \
                patch.object(stock, "load_native_helper", return_value=native), \
                patch.object(grade, "validate_stage"), patch.object(grade, "old_grade"), \
                patch.object(grade.archive, "authenticate_document"), \
                patch.object(grade.prior, "signed_json", orientation_spy), \
                patch.object(grade.archive, "admit_issuance", return_value=({"worker_wire_sha256": wire,
                             "owner_orientation_sha256": "3"*64}, blind_rows, True, "4"*64)), \
                patch.object(grade.fmt, "admit_prior_reservations", return_value=(OLD_COUNTIES, "5"*64)):
            with patch.object(grade.archive, "admit_worker", return_value=(old_drift, tuple(ids), OLD_WORKER_TAPE)):
                fails(lambda: grade.run(args), "score or unrestricted")
            assert not orientation_calls and not args.out.exists()
            with patch.object(grade.archive, "admit_worker", return_value=(old, tuple(ids), OLD_WORKER_TAPE)):
                grade.run(args)
            assert len(orientation_calls) == 1 and args.out.stat().st_mode & 0o777 == 0o600
            assert ids[0] not in args.out.read_text()
        tape.write_bytes(tape.read_bytes() + b" ")
        fails(lambda: grade.authenticate_new(args, stock, native, wire, blind_rows), "independent commitment")


if __name__ == "__main__":
    import sys

    stock = response.load_stock_helper(Path(sys.argv[1]))
    native = stock.load_native_helper(Path(sys.argv[2]))
    torch.set_num_threads(1)
    native_fixture(native)
    execution_and_custody(native, stock)
    print("invented Ohio prompt×inventory, native word parity, archived replay and owner custody passed")
