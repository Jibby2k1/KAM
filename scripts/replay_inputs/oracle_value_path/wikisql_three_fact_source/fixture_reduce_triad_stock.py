"""Generated-only source, score custody, option-order and competence checks."""

from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import reduce_triad_stock as owner


source = owner.source


def digest(text):
    return sha256(text.encode()).hexdigest()


def handwritten_scores(expected, tie=False):
    result = [-5., -5., -5.]
    result[(expected + 1) % 3] = 2.
    result[expected] = 2. if tie else 3.
    return result


def synthetic_handoff(folder):
    wire, geometry, orientation = [], [], []
    for i in range(owner.CASES):
        family, case = digest(f"invented triad family {i}"), digest(f"invented triad case {i}")
        width = 160 + 4 * (i % 3)
        receiver = 144
        choices = list(owner.ORDERS[i % 6:] + owner.ORDERS[:i % 6])
        roles = owner.ROLES[i % 4:] + owner.ROLES[:i % 4]
        worlds, labels = [], []
        for role in roles:
            world = []
            for order in choices:
                ids = [128000] + [101] * (width - 1)
                ids[64] = 900 + owner.ROLES.index(role)
                ids[receiver:receiver + 4] = [32, *[201 + value for value in order]]
                world.append(ids)
            worlds.append(world)
            labels.append({"role": role, "expected": [order.index(source.ROLES[role]) for order in choices]})
        wire.append({"id": case, "presentations": worlds})
        geometry.append({"id": case, "width": width, "question_start": 133, "receiver": receiver,
                         "evidence": list(range(64, 128))})
        orientation.append({"id": case, "family": family, "option_orders": choices, "worlds": labels})
    sheets = [{"study": source.STUDY, "rows": rows} for rows in (wire, geometry, orientation)]
    receipt = {**source.source_lineage(owner.RESERVATION_PIN), "status": "source-capacity-pass", "source_only": True,
               "model_evaluated": False, "qualified_independent_components": owner.CASES,
               "required_independent_components": owner.CASES, "selected_reserved_family_overlap": 0,
               "tokenizer_sha256": owner.TOKENIZER_PIN}
    pin, capacity = source.release_handoff(folder, sheets, receipt)
    return pin, capacity, geometry, orientation


def synthetic_history(args):
    adapters = {str(seed): {"adapter_sha256": digest(f"invented adapter {seed}")} for seed in owner.SEEDS}
    edge_pin = source.reserve.write_private(args.edge_development_receipt, {"study": owner.band.LEGACY_STUDY,
                                            "seeds": owner.SEEDS, "references_sha256_by_seed": adapters})
    dev_pin = source.reserve.write_private(args.development_receipt, {"study": owner.band.STUDY, "nominee": "9-16",
        "decision": "one_band_nominated", "eligible_bands": ["9-16"], "development_receipt_sha256": edge_pin,
        "tokenizer_sha256": owner.TOKENIZER_PIN, "fixed_seeds": owner.SEEDS,
        "worker_source_checkpoint_sha256_by_seed": {str(seed): digest(f"invented endpoint {seed}") for seed in owner.SEEDS}})
    return dev_pin, edge_pin


def seal_manifest(args):
    listing = "".join(f"{owner.band.file_pin(args.stage / owner.tape_name(seed), private=True)}  {owner.tape_name(seed)}\n"
                      for seed in owner.SEEDS)
    args.tape_manifest.write_text(listing, encoding="ascii")
    args.tape_manifest.chmod(0o600)
    args.tape_manifest_sha256 = owner.band.file_pin(args.tape_manifest, private=True)


def generated_workers(args, geometry, orientation):
    manifest = source.admit_handoff(args.handoff, owner.HANDOFF_PIN, reservation_manifest_sha256=owner.RESERVATION_PIN)
    fits = owner.fit_authority(args)
    canary = owner.expected_worker(owner.CANARY_SEED, manifest, fits[owner.CANARY_SEED], "canary", 2)
    canary.update(job_id="123", canary_widths=[160, 168], repeated_stock_words_exact=True, repeated_score_word_count=144)
    args.canary_sha256 = source.reserve.write_private(args.canary, canary)
    for fit, seed in enumerate(owner.SEEDS):
        tape = owner.expected_worker(seed, manifest, fits[seed], "stock_only", owner.CASES)
        records = []
        for i, (case, labels) in enumerate(zip(geometry, orientation, strict=True)):
            worlds = []
            for world in labels["worlds"]:
                tie = i == 0 and (world["role"] == "same_answer" or (world["role"] == "alternate_two" and fit == 0))
                worlds.append([handwritten_scores(gold, tie and j == 0) for j, gold in enumerate(world["expected"])])
            records.append({"id": case["id"], "width": case["width"], "scores": worlds})
        tape.update(job_id=args.job_ids[fit], records=records)
        source.reserve.write_private(args.stage / owner.tape_name(seed), tape)
    seal_manifest(args)


def rejects_before_owner(args, reason):
    with patch.object(source, "load_owner", side_effect=AssertionError("historic roles opened before tape authentication")):
        try:
            owner.reduce(args)
        except ValueError as error:
            assert reason in str(error), str(error)
        else:
            raise AssertionError(f"Expected rejection: {reason}")


def test_generated_bundle(folder):
    args = Namespace(handoff=folder / "handoff", stage=folder / "stage", protocol=owner.HERE / "STOCK_PROTOCOL.md",
                     development_receipt=folder / "dev.safe.json", edge_development_receipt=folder / "edge.safe.json",
                     canary=folder / "canary.safe.json", tape_manifest=folder / "triad-stock.sha256", job_ids=["124", "128", "132"])
    args.stage.mkdir(mode=0o700)
    handoff, capacity, geometry, orientation = synthetic_handoff(folder)
    dev, edge = synthetic_history(args)
    with (patch.multiple(owner, HANDOFF_PIN=handoff, SOURCE_CAPACITY_PIN=capacity, DEVELOPMENT_PIN=dev),
          patch.object(owner.band, "DEVELOPMENT_PIN", edge)):
        generated_workers(args, geometry, orientation)
        pass_result = owner.reduce(args)
        assert pass_result["decision"] == "triad_stock_competence_pass"
        assert pass_result["all_three_tapes_authenticated_before_owner_orientation"] is True
        assert pass_result["canary"]["repeated_score_word_count"] == 144
        joint = pass_result["scores"]["genuine_worlds_joint"]
        assert joint["strict_all_three_worlds_all_six_orders"]["correct"] == 143
        assert joint["families_jointly_correct_in_all_three_fits"]["correct"] == 47
        alternative = pass_result["scores"]["worlds"]["alternate_two"]
        assert alternative["accuracy"]["correct"] == 863 and alternative["ties_at_gold_vs_best_rival"] == 1
        assert alternative["by_gold_option_word"]["C"]["accuracy"]["correct"] == 287
        assert alternative["by_option_order"]["(0, 1, 2)"]["accuracy"]["correct"] == 143
        assert pass_result["same_answer_control"]["strict_transitions"]["old_answer_only"]["correct"] == 3
        assert pass_result["same_answer_control"]["strict_all_orders_change"]["mean"] == -1 / 48
        draws = np.random.Generator(np.random.PCG64(805927)).integers(48, size=(20_000, 48))
        reference_margin = 1 - (draws == 0).sum(axis=1) / (48 * 3 * 3 * 6)
        np.testing.assert_allclose(joint["mean_gold_margin"]["paired_95_interval"], np.quantile(reference_margin, [.025, .975]))
        result_text = json.dumps(pass_result, allow_nan=False)
        assert all(row["id"] not in result_text and row["family"] not in result_text for row in orientation)

        target = args.stage / owner.tape_name(owner.SEEDS[2])
        original = target.read_bytes()
        target.write_bytes(original + b" ")
        rejects_before_owner(args, "authenticated JSON input changed")

        def invalid(change, message):
            tape = json.loads(original)
            change(tape)
            target.write_text(json.dumps(tape), encoding="utf-8")
            seal_manifest(args)
            rejects_before_owner(args, message)

        invalid(lambda tape: tape.update(array_index=1), "array identity")
        invalid(lambda tape: tape.update(job_id="124"), "distinct Slurm task IDs")
        invalid(lambda tape: tape.update(job_id="125"), "externally expected Slurm")
        invalid(lambda tape: tape.update(owner_orientation_opened=True), "native flags")
        invalid(lambda tape: tape["records"][0].update(id=tape["records"][1]["id"]), "family order")
        invalid(lambda tape: tape["records"][0]["scores"][0][0].__setitem__(0, float("nan")), "finite genuine")
        invalid(lambda tape: tape["records"][0]["scores"][0][0].__setitem__(0, 1.000000001), "exact float32 word")
        invalid(lambda tape: tape["records"][0]["scores"][0].pop(), "finite genuine")
        target.write_bytes(original)
        seal_manifest(args)

        canary = json.loads(args.canary.read_bytes())
        canary["canary_widths"] = [164, 168]
        args.canary.write_text(json.dumps(canary), encoding="utf-8")
        args.canary_sha256 = owner.band.file_pin(args.canary)
        rejects_before_owner(args, "both native width extremes")


def test_competence_thresholds():
    shape = (owner.CASES, len(owner.SEEDS), len(owner.ROLES), len(owner.ORDERS))
    slots = np.array([[order.index(source.ROLES[role]) for order in owner.ORDERS] for role in owner.ROLES])
    margins = np.ones(shape)
    assert owner.summarize(margins, slots)["stock_competence"]["passed"]
    for fit in range(3):
        margins[fit * 10:(fit + 1) * 10, fit, 0, 0] = 0.
    competence = owner.summarize(margins, slots)["stock_competence"]
    assert not competence["joint_all_three_fits_at_least_20_families"]
    assert not competence["passed"] and all(value for key, value in competence.items()
                                           if key not in ("passed", "joint_all_three_fits_at_least_20_families"))

    margins = np.ones(shape)
    margins[:25, 0, 0, 0] = 0.
    competence = owner.summarize(margins, slots)["stock_competence"]
    assert not competence["joint_each_fit_at_least_50_percent"] and not competence["passed"]
    assert competence["pooled_joint_at_least_60_percent"] and competence["joint_all_three_fits_at_least_20_families"]


def main():
    test_competence_thresholds()
    with TemporaryDirectory(prefix="generated-triad-stock-grader-") as tmp:
        test_generated_bundle(Path(tmp))
    print("Generated triad stock custody, six-order margins, ties, and competence thresholds passed")


if __name__ == "__main__":
    main()
