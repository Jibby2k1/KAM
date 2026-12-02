"""Exercise the entire synthetic receipt contract, including terminal-first verification."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import seal_e380
from project_e380 import MODES, QUESTIONS, SOURCE_SHA, STUDY, stage_key, write
from read_e380 import ANSWER_IDS, REGISTRY_PIN, SLOTS, binding


def prepare(root):
    blind, results = root / "blind", root / "results"
    blind.mkdir()
    results.mkdir()
    (blind / "wire.json").touch()
    geometry = [{"mode": mode, "width": 64, "rows": QUESTIONS, "batches": 409} for mode in MODES]
    receipt = {"study": STUDY, "protocol_sha256": stage_key(), "source_sha256": SOURCE_SHA,
               "tokenizer_files": {}, "answer_token_ids": ANSWER_IDS, "rows": 3 * QUESTIONS,
               "wire_sha256": "1" * 64, "geometry": geometry, "answer_key_transferred": False}
    args = Namespace(blind=blind, results=results, stage_sha256="a" * 64,
                     receipt_sha256=write(blind / "receipt.json", receipt))
    for index, _ in enumerate(SLOTS):
        path = results / f"run-{index:02d}"
        path.mkdir()
        scope = binding(args, receipt, index)
        memory = {"peak_allocated_bytes": 42, "peak_reserved_bytes": 68}
        primary = write(path / "admission.json", {**scope, "memory": memory, "setup_s": 1.,
                        "projected_s": 80., "native_wire_opened_before_admission": False,
                        "qualification": [{**lane, "reference_max_abs_error": 0., "timed_seconds": [.2, .2],
                                           "checks": {test: True for test in seal_e380.CHECKS}} for lane in geometry]})
        prediction = write(path / "predictions.json", {**scope, "admission_sha256": primary,
                           "registry_sha256": REGISTRY_PIN, "memory": memory, "application_s": 70.,
                           "frozen_model_sha256": "e" * 64, "adapter_sha256": str(index)*64 if index else None,
                           "logits": [[.25, -.25]]*(3*QUESTIONS),
                           "timing": [{key: row[key] for key in ("mode", "width", "batches")}
                                      | {"first_batch_exact": True, "summed_seconds": 9.} for row in geometry]})
        write(path / "terminal.json", {**scope, "status": "complete", "native_key_accessed": False,
              "rows": 3*QUESTIONS, "admission_sha256": primary, "predictions_sha256": prediction})
    return args


def main():
    with TemporaryDirectory() as work:
        args = prepare(Path(work))
        result, private = seal_e380.seal(args)
        assert len(result["readers"]) == 7 and private == []
        assert all(row["scoring_s_per_mode"] == {mode: 9. for mode in MODES} for row in result["readers"])
        replay, scores = seal_e380.seal(args, include_predictions=True)
        assert len(scores) == 7 and len(scores[0]) == 3*QUESTIONS and replay == result
        (args.results / "run-06" / "terminal.json").unlink()
        seen = []
        original = seal_e380.doc

        def terminal_only(path, *args, **kwargs):
            seen.append(path.name)
            return original(path, *args, **kwargs)

        with patch.object(seal_e380, "doc", terminal_only):
            try:
                seal_e380.seal(args)
            except ValueError:
                assert seen == ["terminal.json"]*6
            else:
                raise RuntimeError("seal admitted a missing terminal")
    print("E380 generated seven-reader custody, timing, score replay and terminal-first fixture pass.")


if __name__ == "__main__":
    main()
