"""Exercise the entire synthetic receipt contract, including terminal-first verification."""
from argparse import Namespace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import seal_e389
from common_e389 import BATCH, BLOB, LOCK, MODES, QUESTIONS, STUDY, stage_key, write
from read_e389 import ANSWER_IDS, REGISTRY_PIN, SLOTS, assert_geometry, binding, pairwise_decisions


def prepare(root):
    blind, results = root / "blind", root / "results"
    blind.mkdir()
    results.mkdir()
    (blind / "blind-wire.json").touch()
    geometry = [{"mode": mode, "width": 64, "rows": QUESTIONS, "batches": (QUESTIONS+BATCH-1)//BATCH} for mode in MODES]
    receipt = {"study": STUDY, "protocol_sha256": stage_key(), "source_sha256": "b" * 64,
               "source_lock_sha256": LOCK, "source_git_blob_sha1": BLOB,
               "tokenizer_files": {k: "c" * 64 for k in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")}, "answer_token_ids": ANSWER_IDS, "rows": len(MODES) * QUESTIONS,
               "wire_sha256": "1" * 64, "geometry": geometry, "answer_key_transferred": False}
    args = Namespace(blind=blind, results=results, stage_sha256="a" * 64,
                     receipt_sha256=write(blind / "reader-receipt.json", receipt))
    for index, _ in enumerate(SLOTS):
        path = results / f"run-{index:02d}"
        path.mkdir()
        scope = binding(args, receipt, index)
        memory = {"peak_allocated_bytes": 42, "peak_reserved_bytes": 68}
        primary = write(path / "admission.json", {**scope, "memory": memory, "setup_s": 1.,
                        "projected_s": 80., "native_wire_opened_before_admission": False,
                        "qualification": [{**lane, "reference_max_abs_error": 0., "timed_seconds": [.2, .2],
                                           "checks": {test: True for test in seal_e389.CHECKS}} for lane in geometry]})
        prediction = write(path / "predictions.json", {**scope, "admission_sha256": primary,
                           "registry_sha256": REGISTRY_PIN, "memory": memory, "application_s": 70.,
                           "frozen_model_sha256": "e" * 64, "adapter_sha256": str(index)*64 if index else None,
                           "logits": [
                                {"ordinal": i, "mode": mode, "bucket": 64, "logits": [.25, -.25, 0., .5]}
                                for i, mode in product(range(QUESTIONS), MODES)],
                           "timing": [{key: row[key] for key in ("mode", "width", "batches")}
                                      | {"first_batch_exact": True, "summed_seconds": 9.} for row in geometry]})
        write(path / "terminal.json", {**scope, "status": "complete", "native_key_accessed": False,
              "rows": len(MODES)*QUESTIONS, "admission_sha256": primary, "predictions_sha256": prediction})
    return args


def main():
    assert pairwise_decisions([1, 1, 2, 0]) == (0, -1, 1, -1, 1, 1)
    try:
        assert_geometry([{"mode": MODES[0], "width": 64, "rows": QUESTIONS, "batches": 1}])
    except ValueError:
        pass
    else:
        raise RuntimeError("invalid batch geometry was admitted")
    with TemporaryDirectory() as work:
        args = prepare(Path(work))
        result, private = seal_e389.seal(args)
        assert len(result["readers"]) == 7 and private == []
        assert all(row["scoring_s_per_mode"] == {mode: 9. for mode in MODES} for row in result["readers"])
        replay, scores = seal_e389.seal(args, include_predictions=True)
        assert len(scores) == 7 and len(scores[0]) == len(MODES)*QUESTIONS and replay == result
        (args.results / "run-06" / "terminal.json").unlink()
        seen = []
        original = seal_e389.doc

        def terminal_only(path, *args, **kwargs):
            seen.append(path.name)
            return original(path, *args, **kwargs)

        with patch.object(seal_e389, "doc", terminal_only):
            try:
                seal_e389.seal(args)
            except ValueError:
                assert seen == ["terminal.json"]*6
            else:
                raise RuntimeError("seal admitted a missing terminal")
    print("E389 generated seven-reader custody, timing, score replay and terminal-first fixture pass.")


if __name__ == "__main__":
    main()
