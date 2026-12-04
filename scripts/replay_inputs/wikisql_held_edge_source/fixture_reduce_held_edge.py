"""Generated owner-custody fixture for competence release and the held paired contrast."""

from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import materialize_held as handoff
import reduce_held_edge as reducer


N = 4
WIDTH = 20
RECEIVER = 11


def digest(label):
    return sha256(label.encode()).hexdigest()


def invented_source():
    tokens, geometry, orientation = [], [], []
    for index in range(N):
        handle = digest(f"synthetic case {index}")
        roles = reducer.WORLDS[index % 3:] + reducer.WORLDS[:index % 3]
        factual = [index % 2, 1 - index % 2]
        worlds = [{"role": role, "expected": factual[::-1] if role == "changed" else factual} for role in roles]
        token_row = [128000, *range(1, WIDTH)]
        mirror = token_row[:RECEIVER] + token_row[RECEIVER:][::-1]
        tokens.append({"id": handle, "presentations": [[token_row, mirror] for _ in worlds]})
        geometry.append({"id": handle, "width": WIDTH, "question_start": 7, "preoption": RECEIVER - 1,
                         "receiver": RECEIVER, "evidence": [1, 2], "background": [3, 4]})
        orientation.append({"id": handle, "family": digest(f"synthetic family {index}"), "worlds": worlds})
    return tuple({"study": handoff.STUDY, "rows": rows} for rows in (tokens, geometry, orientation))


def dose_audit(sham):
    base = {"selected_rows": WIDTH - RECEIVER, "changed_rows": [[32] * (WIDTH - RECEIVER)] * 2,
            "raw_l2": [2., 2.], "issued_l2": [2., 2.], "within_one_percent_raw_norm": [True, True]}
    if sham:
        base.update(issued_l2=[2., 2.04], within_one_percent_raw_norm=[True, False],
                    within_one_percent_result_norm=[True, False], result_norm_compatible_in_real_geometry=[True, True],
                    cosine_to_flash_delta=[0., .005], donor_result_norm=[4., 4.], sham_result_norm=[4., 4.08])
    return base


def world_record(role, expected, case, fit, bad_stock):
    same_answer = role == "sham"
    gold = {reducer.STOCK: -1. if bad_stock and case > 0 else .9,
            reducer.REMOVAL: .10 if same_answer else .05,
            reducer.ROTATED: .28 if same_answer else .65 + .04 * case + .03 * fit,
            reducer.BACKGROUND: .4}
    return {"margins": {arm: [(2 * label - 1) * value for label in expected] for arm, value in gold.items()},
            "audit": {arm: [dose_audit(arm == reducer.ROTATED)] * len(reducer.LAYERS) for arm in reducer.ARMS[1:]}}


def make_workers(stage, source, manifest, root_pin, bad_stock=False):
    stage.mkdir(mode=0o700)
    pins = {}
    for fit, (seed, (adapter, parent_adapter)) in enumerate(reducer.FITS.items()):
        identity = {"seed": seed, "array_index": fit, "job_id": str(12345 + fit), "paired_components": N,
                    "source_capacity_sha256": handoff.CAPACITY_SHA256, "handoff_sha256": root_pin,
                    "wire_sha256": manifest["files_sha256"][handoff.WORKER_WIRE],
                    "geometry_sha256": manifest["files_sha256"][handoff.WORKER_GEOMETRY],
                    "development_receipt_sha256": reducer.DEVELOPMENT_SHA256, "protocol_sha256": reducer.PROTOCOL_SHA256,
                    "adapter_sha256": adapter, "source_checkpoint_sha256": parent_adapter,
                    "worlds_per_case": 3, "mirrors_per_world": 2}
        records, baseline = [], []
        for i, label in enumerate(source[2]["rows"]):
            world = [world_record(item["role"], item["expected"], i, fit, bad_stock) for item in label["worlds"]]
            records.append({"id": label["id"], "width": WIDTH, "worlds": world})
            baseline.append({"id": label["id"], "width": WIDTH,
                             "worlds": [entry["margins"][reducer.STOCK] for entry in world]})
        worker = stage / f"held-flash-{seed}"
        worker.mkdir(mode=0o700)
        stock = {"study": reducer.STOCK_STUDY, **identity, "records": baseline}
        stock_pin = handoff.frozen.write(worker / f"held-flash-stock-{seed}.private.json", stock)
        complete = {"study": reducer.STUDY, "phase": "full", **identity, "layers": list(reducer.LAYERS),
                    "same_value_replay_exact": True, "stock_logits_exact": True, "stock_margins_exact": True,
                    "same_value_replay_components": 1, "stock_reference_sha256": stock_pin, "records": records}
        pins[seed] = handoff.frozen.write(worker / f"held-flash-{seed}.private.json", complete)
    return pins


def main():
    with TemporaryDirectory(prefix="kam-held-edge-grade-fixture-") as directory:
        root = Path(directory)
        owner = root / "empty"
        owner.mkdir(mode=0o700)
        source = invented_source()
        root_pin = handoff.atomic_release(owner, source, handoff.CAPACITY_SHA256, expected=N)
        bundle = owner / "handoff"
        manifest = reducer.sealed_json(bundle / handoff.MANIFEST, root_pin)
        stage = root / "pass"
        tape_pins = make_workers(stage, source, manifest, root_pin)
        result = reducer.grade(bundle, root_pin, stage, tape_pins, expected=N)
        contrast = result["contrasts"][reducer.PRIMARY]
        assert result["decision"] == "held_primary_pass"
        assert math.isclose(contrast["factual_and_changed"]["mean"], .69)
        assert math.isclose(contrast["worlds"]["sham"]["mean"], .18)
        assert result["scores"][reducer.STOCK]["strict_factual_changed_joint"]["correct"] == 12
        assert result["scores"][reducer.STOCK]["strict_author_original_answer"]["stale_author_answer_on_changed"]["correct"] == 0
        assert result["geometric_sham_audit"]["by_layer"]["0"]["flag_counts"]["local_dose_within"]["all"] == 36
        out = json.dumps(result, allow_nan=False)
        assert all(row["id"] not in out and row["family"] not in out for row in source[2]["rows"])

        failed_path = root / "below-competence"
        failed_pins = make_workers(failed_path, source, manifest, root_pin, bad_stock=True)
        failed = reducer.grade(bundle, root_pin, failed_path, failed_pins, expected=N)
        assert failed["decision"] == "stop_held_stock_competence" and not failed["treatment_interpreted"]
        assert set(failed["scores"]) == {"flash"} and "contrasts" not in failed and "geometric_sham_audit" not in failed

        original = reducer.sealed_json
        read_files = []

        def track(path, pin):
            read_files.append(path.name)
            return original(path, pin)

        seed = next(iter(reducer.FITS))
        invalid = tape_pins | {seed: "0" * 64}
        with patch.object(reducer, "sealed_json", side_effect=track):
            try:
                reducer.grade(bundle, root_pin, stage, invalid, expected=N)
            except ValueError as error:
                assert "unexpected file digest" in str(error)
            else:
                raise AssertionError("invalid worker bytes were accepted")
        assert handoff.OWNER_ORIENTATION not in read_files
    print("Generated owner seals, bootstrap, exact strict counts, dose, competency stop and pre-orientation tape rejection passed.")


if __name__ == "__main__":
    main()
