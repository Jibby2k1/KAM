"""Invented BF16 decoder and label-free discovery geometry checks."""

from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
from unittest.mock import patch

import torch
from torch import nn

from residual_core import LAYERS, RowExchange, plan_equal_dose
import residual_worker as worker
from residual_worker import NativeReader, load_native, run_case, support_cases
from wire_contract import BOS, CHAT, PREFIX, STUDY, validate_wire


def opaque(*args):
    return sha256(repr(args).encode()).hexdigest()


def generated_case(case_no):
    family = opaque("family", case_no)
    target, foil = case_no % 4, (case_no+1) % 4
    physical = [target] + [i for i in range(4) if i not in (target, foil)]
    spans = [[3+3*i, 6+3*i] for i in range(4)]
    values = [[start+1, start+2] for start, _ in spans]
    base = [BOS, 2+case_no, 3] + [8, 20, 9]*4 + [4, 3, 2, 15, 16] + [*CHAT, *PREFIX]
    assignments = tuple(permutations((5, 6, 7)))
    rows, edges = [], []
    for order in range(6):
        ids = []
        for assignment in assignments:
            rendered = base.copy()
            rendered[18] = 30+order
            for pos, value in zip(physical, assignment, strict=True):
                rendered[values[pos][0]] = value
            identity = opaque("view", case_no, order, assignment)
            ids.append(identity)
            rows.append({"id": identity, "case_id": family, "input_ids": rendered})
        for a, b in combinations(range(6), 2):
            changed = sorted(pos for i, pos in enumerate(physical) if assignments[a][i] != assignments[b][i])
            if len(changed) == 2:
                left, right = sorted((ids[a], ids[b]))
                edges.append({"id": opaque("edge", case_no, left, right), "left": left, "right": right,
                              "kind": "target_swap" if target in changed else "equal_target_swap", "changed_rows": changed})
    item = {"id": family, "target_row": target, "row_spans": spans, "value_spans": values,
            "preoption_index": 17, "answer_prefix_start": 25, "answer_readout_index": 26,
            "pairs": sorted(edges, key=lambda row: row["id"])}
    return rows, item


def wire():
    rows, cases = [], []
    for index in range(24):
        r, c = generated_case(index)
        rows.extend(r)
        cases.append(c)
    return {"study": STUDY, "rows": rows, "cases": cases}


class ToyLayer(nn.Module):
    def __init__(self, tuple_output=False):
        super().__init__()
        self.tuple_output = tuple_output
        self.sentinel = object()

    def forward(self, words):
        if self.tuple_output:
            noncontiguous = words.transpose(1, 2).contiguous().transpose(1, 2)
            return noncontiguous, self.sentinel
        return words


class ToyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(ToyLayer(tuple_output=i == 7) for i in range(24))

    def forward(self, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        assert past_key_values is None and not use_cache and bool(attention_mask.all())
        values = torch.stack((input_ids % 23, position_ids % 4, torch.ones_like(input_ids),
                              torch.zeros_like(input_ids)), dim=-1).bfloat16()
        for layer in self.layers:
            output = layer(values)
            if isinstance(output, tuple):
                assert output[1] is layer.sentinel
                output = output[0]
            values = output
        final = values.clone()
        final[0, -1, 0] = (values[0, :, 0].float() * (1.+position_ids[0, :].float()%8)/16.).sum().bfloat16()
        return SimpleNamespace(last_hidden_state=final, past_key_values=None)


class ToyModel(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.model = ToyDecoder()
        self.lm_head = nn.Linear(4, native.VOCABULARY, dtype=torch.bfloat16, bias=False)
        with torch.no_grad():
            self.lm_head.weight.zero_()
            self.lm_head.weight[362, 0] = 1.
            self.lm_head.weight[426, 0] = 0.5
            self.lm_head.weight[426, 2] = 1.
            self.lm_head.weight[356, 0] = -1.


def fails(call, match):
    try:
        call()
    except ValueError as error:
        assert match in str(error), error
    else:
        raise AssertionError(f"expected fail-closed behavior: {match}")


def binding_fixture():
    payload = wire()
    cases = validate_wire(payload)
    assert len(cases) == 24 and sum(len(case.edges) for case in cases) == 1296
    ids, widths = support_cases(cases)
    assert len(ids) == 2 and widths == [27, 27]
    wrong = deepcopy(payload)
    wrong["rows"][0]["answer_token_id"] = 362
    fails(lambda: validate_wire(wrong), "owner or label")
    wrong = deepcopy(payload)
    wrong["cases"][0]["pairs"][1] = wrong["cases"][0]["pairs"][0]
    fails(lambda: validate_wire(wrong), "duplicate")
    wrong = deepcopy(payload)
    wrong["rows"][0]["input_ids"][15] += 1
    fails(lambda: validate_wire(wrong), "exceeded")
    wrong = deepcopy(payload)
    wrong["cases"][0]["pairs"].pop()
    fails(lambda: validate_wire(wrong), "incomplete fixed")
    return cases[0]


def dose_fixture():
    zero = torch.zeros((1, 3, 4), dtype=torch.bfloat16)
    one, two = torch.ones_like(zero), torch.ones_like(zero)*2
    simple = {"left": {"target": (zero, one), "changed_nontarget": (zero, two)},
              "right": {"target": (one, zero), "changed_nontarget": (two, zero)}}
    admitted = plan_equal_dose(simple)
    assert admitted.eligible and admitted.target_frobenius == 12**0.5/2
    assert torch.equal(admitted.specs["left"]["target"], torch.full_like(zero, .5))
    assert torch.equal(admitted.specs["right"]["changed_nontarget"], torch.full_like(zero, 1.5))
    simple["left"]["target"] = zero, zero
    unavailable = plan_equal_dose(simple)
    assert not unavailable.eligible and not unavailable.specs and unavailable.reason == "zero_or_nonfinite_literal_dose"


def worker_fixture(case, native):
    model = ToyModel(native).eval()
    modules = {layer: model.model.layers[layer-1] for layer in LAYERS}
    reader = NativeReader(model, native, device="cpu", mixed_precision=nullcontext)
    record = run_case(case, reader, modules, native, hidden=4, support=True)
    assert record["support"] and len(record["stock"]) == 36 and len(record["edges"]) == 54
    assert record["forward_count"] == 364
    assert sum(edge["matched_8"] is None for edge in record["edges"]) == 18
    assert sum(edge["matched_8"] is not None and edge["matched_8"]["eligible"] for edge in record["edges"]) == 36
    site = record["edges"][0]["literal"]["8"]["left"]
    assert any(item["audit"]["unchanged_outside_exact"] and item["audit"]["issued_words_exact"] for item in site.values())
    assert all(not layer._forward_hooks for layer in modules.values())
    exchange = RowExchange(modules, case.row_spans, 4)
    with torch.inference_mode():
        def absent():
            with exchange.installed(case.width):
                pass
        fails(absent, "missing or reordered")
    assert all(not layer._forward_hooks for layer in modules.values())


def isolation_fixture(native):
    with TemporaryDirectory() as temporary:
        stage = Path(temporary)
        blind, outputs = stage / "replication-worker", stage / "outputs"
        blind.mkdir(mode=0o700)
        outputs.mkdir(mode=0o700)
        wire_path = blind / "wire.private.json"
        wire_pin = native.write_once(wire_path, wire())
        issuance = blind / "issuance.safe.json"
        safe_pin = native.write_once(issuance, {
            "study": worker.SOURCE_STUDY, "job_id": worker.SOURCE_JOB, "stage_sha256": worker.SOURCE_STAGE_SHA256,
            "geometry_pass": True, "reserved_counts": [48, 24, 24],
            "families_by_position": [6]*4, "model_views_issued": 864,
            "target_swap_pairs_issued": 864, "equal_target_swap_pairs_issued": 432,
            "confirmation_opened_or_regenerated": False, "old_confirmation_role_modified": False,
            "prediction_tape_opened": False, "model_run": False, "artifacts": {"replication_wire_sha256": wire_pin},
        })
        args = SimpleNamespace(stage_manifest=stage / "SOURCE.sha256", wire=wire_path,
                               issuance=issuance, output_dir=outputs / "run",
                               wire_sha256=wire_pin, issuance_sha256=safe_pin)
        with patch.object(worker, "SOURCE_ISSUANCE", safe_pin), patch.object(worker, "REPLICATION_WIRE", wire_pin):
            assert len(worker.admit_wire(args, native)) == 24
            (stage / "confirmation-owner").mkdir()
            fails(lambda: worker.admit_wire(args, native), "separated replication wire")


if __name__ == "__main__":
    torch.set_num_threads(1)
    case = binding_fixture()
    dose_fixture()
    native = load_native(Path(sys.argv[1]))
    worker_fixture(case, native)
    isolation_fixture(native)
    print("invented Texas native replication: 24-case wire, two-way layer-8 edits, matched dose, exact self-copy and donor head passed")
