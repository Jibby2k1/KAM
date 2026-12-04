"""Generated NOAA factorial prompt, literal token and ordered-score checks."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import torch

import reader_tokens as base
import run_transport_reader as worker
import transport_tokens as transport


def synthetic_panel():
    evidence, requests = [], []
    totals = (0, 10, 13, 124, 456, 1428, 99999)
    for case in range(28):
        context = f"{case+1:064x}"
        rows = []
        for offset, scope in enumerate(product(range(2), repeat=2)):
            index = 4 * case + offset
            rows.append({"observation_id": f"{1000+index:064x}", "scope": list(scope),
                         "amount_tenths": totals[(case + offset) % len(totals)]})
            requests.append({"view_id": f"{2000+index:064x}", "context_id": context, "scope": list(scope)})
        evidence.append({"context_id": context, "observations": rows})
    return {"contexts": evidence}, {"requests": requests}


def reject(call, phrase):
    try:
        call()
    except ValueError as error:
        assert phrase in str(error), str(error)
    else:
        raise AssertionError("a changed NOAA prompt, width or score was accepted")


def test_render(tokenizer, tokenizer_config):
    chat = transport.TransportChat(tokenizer, tokenizer_config)
    evidence, requests = synthetic_panel()
    wire, receipt = transport.payload(evidence, requests, chat)
    decoded = worker.validate_wire(json.loads(wire))
    assert len(decoded["rows"]) == 112 and receipt["presentations"] == 1792
    assert receipt["model_evaluated"] is False and receipt["independent_role_opened"] is False
    assert all(sum(counts.values()) == 224 for counts in receipt["native_width_histograms"].values())
    assert len(receipt["native_width_histograms"]["spaced_literal.full"]) == 1
    assert len(receipt["native_width_histograms"]["decimal_literal.full"]) > 1
    assert worker.display_tokens() == {"letter": [[32, 33], [32, 33]], "literal": [[2822, 9642], [9642, 2822]]}
    assert [chat.raw(value).ids for value in ("No", "Yes")] == [[2822], [9642]]

    native = {(0, 0): 0, (0, 1): 10, (1, 0): 11, (1, 1): 202}
    scope = (0, 1)
    body = transport.render(native, scope, "decimal", "literal", "full", 0)
    assert "Amount 1.0" in body and body.endswith("No\nYes")
    assert "Was at least 1.0 mm of precipitation recorded for station K F and date D S?" in body
    audit = lambda value: transport.audit_body(value, native, scope, "decimal", "literal", "full", 0)
    assert audit(body).endswith(transport.question(scope))
    reject(lambda: audit(body.replace("Amount 1.0", "Amount 1.1")), "native amount")
    reject(lambda: audit(body.replace("No\nYes", "Yes\nNo")), "output order")
    reject(lambda: audit(body.replace("and date D S", "and date C R")), "queried scope")

    drift = deepcopy(decoded)
    drift["rows"][0]["presentations"]["decimal_literal.full"][1].insert(-5, 23)
    reject(lambda: worker.validate_wire(drift), "mirror")
    drift = deepcopy(decoded)
    drift["native_width_histograms"]["spaced_letter.full"].clear()
    reject(lambda: worker.validate_wire(drift), "width histograms")
    drift = deepcopy(decoded)
    drift["display_token_ids_by_order"]["literal"][0].reverse()
    reject(lambda: worker.validate_wire(drift), "frozen NOAA transport wire")
    return decoded


def test_order(wire):
    logits = torch.tensor([[2., 4.], [5., 9.]], dtype=torch.float32)
    assert worker.ordered_margins(logits, "letter") == [2., 4.]
    assert worker.ordered_margins(logits, "literal") == [2., -4.]
    assert worker.ordered_margins(torch.zeros_like(logits), "literal") == [0., 0.]
    reject(lambda: worker.ordered_margins(logits.bfloat16(), "literal"), "finite float32")
    called = Counter()

    def read(pair, vocabulary):
        assert len(pair) == 2 and len(pair[0]) == len(pair[1]) and pair[0][0] == base.USER_PREFIX[0]
        called[vocabulary] += 1
        return worker.ordered_margins(logits, vocabulary)

    records = worker.score_rows(wire["rows"], read)
    assert len(records) == 112 and called == {"letter": 448, "literal": 448}
    assert set(records[0]) == {"id", "margins"}
    assert records[0]["margins"]["decimal_literal.full"] == [2., -4.]
    assert records[0]["margins"]["decimal_letter.full"] == [2., 4.]
    reject(lambda: worker.score_rows(wire["rows"], lambda pair, vocabulary: [0., float("inf")]), "finite")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--tokenizer-config", type=Path, required=True)
    options = parser.parse_args()
    test_order(test_render(options.tokenizer, options.tokenizer_config))
    print("Generated 1,792 transport prompts, numeric and scope parity, exact literal continuation and margin order passed.")
