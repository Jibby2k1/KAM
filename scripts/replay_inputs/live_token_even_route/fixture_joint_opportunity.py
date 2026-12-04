"""Verify local stock-on-moving restoration and blinded opportunity outputs on invented data."""

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch


SCRIPTS = Path(__file__).resolve().parents[2]
if (SCRIPTS / "kam_live_token_factorial.py").is_file():
    sys.path[:0] = [str(SCRIPTS), str(SCRIPTS.parent),
                    str(SCRIPTS / "replay_inputs" / "live_token_even_intervention")]
from even_intervention import same_words
from fixed_support_read import RoutedRead, fp32_value_read
from fixture_native_write_observation import observe
from kam_live_token_factorial import LiveTokenAdapter
from native_write_observation import ObserveNativeWrite
import run_joint_opportunity as worker


def reject(callback, phrase, error_type=ValueError):
    try:
        callback()
    except error_type as error:
        assert phrase in str(error), str(error)
    else:
        raise AssertionError("an invalid generated opportunity was admitted")


def invented_anchors(*, cancel=False, hidden_residual=False):
    probabilities = torch.tensor([.5, .25, .125, .125, 0.])
    redistribution = torch.tensor([.25, .25, .25, .25, 0.])
    moving = torch.tensor([.25, .25, .25, 0., .25])
    stock_weights = probabilities.expand(1, 4, 5).clone()
    odd_weights = torch.stack([redistribution, moving, redistribution if cancel else probabilities, probabilities])[None]
    values = torch.zeros((1, 5, 4))
    values[0, 0] = torch.tensor([4., -4., -4. if cancel else 0., 0.])
    projections = []

    def value_read(weights, bank):
        return fp32_value_read(weights, bank)

    def project(value):
        projections.append(value.clone())
        issued = value.sum(dim=1).bfloat16()
        local_x = torch.full_like(issued, 1024 if hidden_residual else 0)
        return SimpleNamespace(residual=local_x + issued)

    def bundle(weights):
        route = SimpleNamespace(allowed=torch.ones_like(weights, dtype=torch.bool), selected=weights > 0., values=values)
        return SimpleNamespace(final_value=value_read(weights, values), route=route, value_read=value_read, project=project)

    stock, odd = bundle(stock_weights), bundle(odd_weights)
    read = SimpleNamespace(stock=RoutedRead(stock_weights, stock.final_value),
                           odd=RoutedRead(odd_weights, odd.final_value),
                           stable=(stock.route.selected == odd.route.selected).all(-1))
    return stock, odd, read, projections


def check_selective_geometry():
    stock, odd, read, both = invented_anchors()
    assert worker.opportunity_on_anchors(stock, odd, read, (0,))
    # Head 1 moved; it must keep its original -2, never the odd-only -1.
    assert both[0].flatten().tolist() == [1., -2., 0., 0.]
    assert both[1].flatten().tolist() == [2., -2., 0., 0.]
    assert same_words(both[0][:, 1], stock.final_value[:, 1])
    assert not same_words(both[0][:, 1], odd.final_value[:, 1])
    assert not worker.opportunity_on_anchors(stock, odd, read, ())
    assert same_words(both[-2], both[-1])
    assert not worker.opportunity_on_anchors(stock, odd, read, (0, 1, 2, 3))
    reject(lambda: worker.opportunity_on_anchors(stock, odd, read, (1, 1)), "legal bank")
    reject(lambda: worker.opportunity_on_anchors(stock, odd, read, (5,)), "legal bank")

    for cancel, hidden in ((True, False), (False, True)):
        stock, odd, read, projected = invented_anchors(cancel=cancel, hidden_residual=hidden)
        assert not worker.opportunity_on_anchors(stock, odd, read, (0,))
        assert not same_words(*projected)
        if cancel:
            assert torch.equal(projected[0].sum(dim=1), projected[1].sum(dim=1))


def check_native():
    torch.manual_seed(27)
    adapter = LiveTokenAdapter(24, "top4-silu", 781031).eval().bfloat16()
    adapter.query_out.weight.copy_(torch.randn_like(adapter.query_out.weight) * .35)
    adapter.up.weight.copy_(torch.randn_like(adapter.up.weight) * .4)
    observer = ObserveNativeWrite(adapter)
    positive = 0
    for idx in range(14):
        inputs = torch.randn(1, 11 + idx % 2, 24).bfloat16()
        stock, stock_words = observe(adapter, observer, inputs, "stock", autocast=False)
        odd, _ = observe(adapter, observer, inputs, "odd", autocast=False)
        assert not worker.eligible(stock, stock, (0, 2, 4, 6))
        positive += worker.eligible(stock, odd, (0, 2, 4, 6))
        assert same_words(adapter(inputs), stock_words)
    assert positive > 0
    assert not adapter._forward_pre_hooks and not adapter._forward_hooks


def check_confidential():
    # The synthetic score is consumed only for closed replay authentication.
    class Observer:
        calls = 0
        last = None

        @contextmanager
        def installed(self):
            self.calls = 1
            self.last = object()
            yield

    observer = Observer()
    row = {"id": "invented", "cohort": "linked", "expected": 1}
    archived = row | {"correct": True, "margin": .5}
    assert worker.confidential_capture(observer, None, lambda: torch.tensor([[.25, .75]]), row, archived) is observer.last
    reject(lambda: worker.confidential_capture(observer, None, lambda: torch.tensor([[.25, 1.]]), row, archived),
           "original signed score")
    sequence = iter((torch.tensor([[.25, .75]]), torch.tensor([[.5, 1.]])))
    reject(lambda: worker.confidential_capture(observer, None, lambda: next(sequence), row, archived),
           "changed confidential")


def check_tape():
    data = [{"id": identifier, "cohort": cohort, "expected": order}
            for identifier, cohort, order in (("do-not-export-1", "linked", 1), ("do-not-export-2", "unlinked", 0),
                                              ("do-not-export-1", "linked", 0), ("do-not-export-2", "unlinked", 1))]
    families = worker.roster(data)
    assert families == [{"group": 0, "cohort": "linked", "ordinals": [0, 2]},
                        {"group": 1, "cohort": "unlinked", "ordinals": [1, 3]}]
    records, summary = worker.aggregate_bits(families, {0: True, 1: False, 2: True, 3: True})
    assert summary["all"] == {"questions": 2, "presentations": 4, "eligible_presentations": 3,
                              "eligible_both_mirrors": 1}
    assert summary["linked"]["eligible_both_mirrors"] == 1
    assert summary["unlinked"]["eligible_both_mirrors"] == 0
    assert records[1]["eligible"] == [False, True]
    reject(lambda: worker.roster(data[:-1]), "both frozen mirrors")
    reject(lambda: worker.aggregate_bits(families, {0: True, 1: True, 2: True}), "paired presentations")
    reject(lambda: worker.aggregate_bits(families, dict.fromkeys(range(4), 1)), "paired presentations")

    with TemporaryDirectory(prefix="kam-invented-opportunity-") as temp:
        stage = Path(temp)
        fields = {"seed": 731201, "study": worker.STUDY, "family_roster_sha256": sha256(worker.encoded(families)).hexdigest()}
        worker.publish(stage, fields)
        canary_path = stage / "joint-opportunity-canary-731201.safe.json"
        canary = json.loads(canary_path.read_bytes())
        assert canary["tested_presentations"] == 2 and canary["distinct_widths_checked"]
        assert set(canary) == set(fields) | {"phase", "tested_presentations", "distinct_widths_checked"}
        assert not list(stage.glob("*.private.json"))
        worker.publish(stage, fields, records, summary)
        safe = json.loads((stage / "joint-opportunity-731201.safe.json").read_bytes())
        private = stage / "joint-opportunity-731201.private.json"
        assert private.stat().st_mode & 0o777 == 0o600
        assert safe["private_tape_sha256"] == sha256(private.read_bytes()).hexdigest()
        assert json.loads(private.read_bytes())["records"] == records
        assert b"do-not-export" not in private.read_bytes() and b"expected" not in private.read_bytes()
        reject(lambda: worker.publish(stage, fields, records, summary), "File exists", FileExistsError)
        occupied = stage / "joint-opportunity-731211.safe.json"
        occupied.write_bytes(b"prior destination")
        reject(lambda: worker.publish(stage, fields | {"seed": 731211}, records, summary), "File exists", FileExistsError)
        assert occupied.read_bytes() == b"prior destination"
        assert not (stage / "joint-opportunity-731211.private.json").exists()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        check_selective_geometry()
        check_native()
        check_confidential()
        check_tape()
    print("Generated joint opportunity checks passed: stable-only, cancellation, BF16 no-op, replay and blinded custody.")
