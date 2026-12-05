#!/usr/bin/env python3
"""Generated native-style checks for both cube axes, ancestry and release."""

from argparse import ArgumentParser
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from fixture_partition import BridgeDecoder
from fixture_propagation_worker import verify_roster
from fixture_transport_corners import MENU, PREFIX, ROWS, Model, Reader, assert_raises
import run_partition
import run_propagation
from run_cube import (CORNERS, PARTITION, PROPAGATION, RECEIPT_NAME, TAPE_NAME, CubeTransport,
                      predecessor, publish, run_case)
from transport_corners import SITES
from up_exchange import same_words


class TripleDecoder(BridgeDecoder):
    def forward(self, **inputs):
        output = super().forward(**inputs)
        colon, prompt, bridge = self.seen[0, [-1, MENU, -2], 0]
        output.last_hidden_state[0, -1, 0] += colon * prompt * bridge
        return output


def verify_hybrids(native):
    model = Model(native.VOCABULARY)
    model.model = TripleDecoder()
    model.eval().requires_grad_(False)
    reader = Reader(model, native)
    stock_words = [128000, 17, 1, 9, 2, 9, 20, 9, 20, 9, 3, 4, 6, *PREFIX]
    donor_words, zero_colon = stock_words.copy(), stock_words.copy()
    donor_words[2] = 2
    zero_colon[2], zero_colon[4] = 2, 0
    sites = {SITES[0]: len(stock_words) - 1, SITES[1]: MENU}
    transport = CubeTransport(model.model.block8, model.model.block16, ROWS, sites, 4)
    host, donor, quiet = (transport.stock(reader, words) for words in (stock_words, donor_words, zero_colon))
    edited = transport.early(reader, host, donor, (0,))
    scores, geometry, zero = transport.cross_cube(reader, host, edited)
    assert reader.calls == 11
    assert {name: result["row_count"] for name, result in geometry.items()} == {"colon": 1, "prompt": MENU + 1, "bridge": 6}
    assert not any(zero.values())
    rate = {}
    for bits in CORNERS:
        a, p, b = map(int, bits)
        c, m, t, r = (4, 6)[a], (5, 6)[p], (3, 4)[b], (-1, 0)[p]
        rate[bits] = c + 2 * m + r + c * m + t + c * m * t
        assert float(scores[bits][32]) == rate[bits]
    assert sum((-1) ** (3 - bit.count("1")) * score for bit, score in rate.items()) == 2

    edited = transport.early(reader, host, quiet, (0, 1))
    scores, _, zero = transport.cross_cube(reader, host, edited)
    assert zero["colon"]
    assert all(same_words(scores["0" + suffix], scores["1" + suffix]) for suffix in ("00", "01", "10", "11"))
    altered = edited.logits.clone()
    altered[-1] = 1
    assert_raises(lambda: transport.cross_cube(reader, host, replace(edited, logits=altered)),
                  "full early-state copy changed")
    assert not model.model.block8._forward_hooks and not model.model.block16._forward_hooks


def verify_county(native):
    case = verify_roster()
    model = Model(native.VOCABULARY).eval().requires_grad_(False)
    modules = {8: model.model.block8, 16: model.model.block16}

    def reader(cap):
        return run_propagation.NativeReader(model, native, device="cpu", mixed_precision=nullcontext,
                                            max_calls=cap, max_heads=2)

    first, _ = run_propagation.run_case(case, reader(1160), modules, hidden=4, support=True)
    second, _ = run_partition.run_case(case, first, reader(656), modules, hidden=4, support=True)
    current = reader(1232)
    row, counts = run_case(case, first, second, current, modules, hidden=4, support=True)
    assert current.calls == row["forward_count"] == 1232 and current.heads == 2
    assert counts == {
        "stock_copy": 36, "early_trajectory": 144, "full_edit_copy": 144, "cube_reads": 864,
        "prior_propagation_stock_equal": 36, "prior_partition_stock_equal": 36,
        "prior_propagation_equal": 576, "prior_partition_equal": 576,
        "support_plain_stock": 2, "support_early_self": 2, "support_late_self": 4, "support_head": 2,
        "zero_colon_checks": 72, "zero_prompt_checks": 72, "zero_bridge_checks": 144,
    }
    assert len(row["stock"]) == len(row["edges"]) == 36
    view = row["edges"][0]["hosts"]["left"]["target"]["cube"]
    assert tuple(view["corners"]) == CORNERS
    assert set(view) == {"corners", "late_geometry", "zero_region_exact"}

    def edited_edge(previous_case):
        return next(edge["hosts"]["left"]["target"] for edge in previous_case["edges"]
                    if edge["id"] == row["edges"][0]["id"])

    invalid = deepcopy(first)
    edited_edge(invalid)["sites"][SITES[0]]["corners"]["10"]["top1_token_id"] += 1
    assert_raises(lambda: run_case(case, invalid, second, reader(1232), modules, hidden=4, support=True),
                  "previous propagation native corners")
    invalid = deepcopy(second)
    edited_edge(invalid)["partition"]["corners"]["01"]["top1_token_id"] += 1
    assert_raises(lambda: run_case(case, first, invalid, reader(1232), modules, hidden=4, support=True),
                  "previous partition native corners")

    with TemporaryDirectory() as directory:
        output = Path(directory) / "generated-cube"
        pin = publish(native, output, {"fixture": True}, [row])
        receipt = native.signed(output / RECEIPT_NAME, pin, owner_private=True)
        body = json.loads(receipt)
        assert "records" not in body
        tape = native.signed(output / TAPE_NAME, body["score_tape_sha256"], owner_private=True)
        assert json.loads(tape)["records"] == [row]
        assert_raises(lambda: publish(native, output, {"fixture": True}, [row]), "already exists")
    return row


def verify_ancestry(native, prior):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        run = root / "results" / f"{prior.name}-{prior.array}-0"
        run.mkdir(parents=True, mode=0o700)
        role = {"fixture": True, "id": "generated county"}
        job, _, _ = prior.shards[0]
        common = {"job_id": job, "array_job_id": prior.array, "shard_index": 0, "stage_sha256": prior.stage_sha256,
                  "protocol_sha256": prior.module.PROTOCOL, "source_wire_sha256": run_propagation.WIRE,
                  "source_issuance_sha256": run_propagation.ISSUANCE, "model_receipt_sha256": native.MODEL_RECEIPT,
                  "precision": native.REFERENCE_PRECISION, "owner_orientation_opened": False,
                  "confirmation_opened": False, "hidden_states_serialized": False}
        if prior.name == "partition":
            _, p_receipt, p_tape = PROPAGATION.shards[0]
            common.update(prior_grade_sha256=PROPAGATION.grade_sha256, prior_native_array_job=PROPAGATION.array,
                          prior_worker_receipt_sha256=p_receipt, prior_score_tape_sha256=p_tape)
        tape = run / prior.module.TAPE_NAME
        tape_pin = native.write_once(tape, common | {"study": prior.module.TAPE_STUDY, "records": [role]})
        receipt_pin = native.write_once(run / prior.module.RECEIPT_NAME,
                                        common | {"study": prior.module.WORKER_STUDY, "score_tape_sha256": tape_pin})
        metadata = {"raw_job_id": job, "shard_index": 0, "worker_receipt_sha256": receipt_pin, "worker_tape_sha256": tape_pin}
        if prior.name == "partition":
            metadata.update(prior_worker_receipt_sha256=p_receipt, prior_score_tape_sha256=p_tape)
        grade = {"grade_job": prior.grade_job, "native_array_job": prior.array, "native_stage_sha256": prior.stage_sha256,
                 "protocol_sha256": prior.module.PROTOCOL, "source_wire_sha256": run_propagation.WIRE,
                 "source_issuance_sha256": run_propagation.ISSUANCE, "model_receipt_sha256": native.MODEL_RECEIPT,
                 "precision": native.REFERENCE_PRECISION, "tokenizer_sha256": native.TOKENIZER_PIN,
                 "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN, "confirmation_opened": False,
                 "individual_records_exported": False, "native_workers": [metadata, None, None]}
        if prior.name == "partition":
            grade.update(prior_grade_sha256=PROPAGATION.grade_sha256, prior_native_array_job=PROPAGATION.array,
                         all_current_and_prior_shards_authenticated_before_labels=True)
        else:
            grade.update(all_native_shards_authenticated_before_labels=True)
        path = root / "public-grade.safe.json"
        pin = native.write_once(path, grade)
        authority = replace(prior, grade_sha256=pin, shards=((job, receipt_pin, tape_pin), *prior.shards[1:]))
        assert predecessor(native, authority, root, path, 0) == {role["id"]: role}
        # A bound legacy artifact can never be silently substituted between the two predecessor stages.
        with tape.open("ab") as stream:
            stream.write(b" ")
        assert sha256(tape.read_bytes()).hexdigest() != tape_pin
        assert_raises(lambda: predecessor(native, authority, root, path, 0), "frozen content digest changed")


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    torch.set_num_threads(1)
    native = run_propagation.load_native(parser.parse_args().native)
    verify_hybrids(native)
    verify_county(native)
    for prior in (PROPAGATION, PARTITION):
        verify_ancestry(native, prior)
    print("Generated Texas cube passed independent predecessor tapes, eight exact corners, third difference, zero regions and B1 budget.")


if __name__ == "__main__":
    main()
