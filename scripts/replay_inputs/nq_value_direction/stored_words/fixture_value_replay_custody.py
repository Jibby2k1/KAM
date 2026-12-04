"""Check whole-roster CPU seals and frozen tensor provenance on invented records."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from fixture_engineering_statistics import manufactured
import reader_metric_custody as base
from reader_metric_statistics import BANKS, HOSTS, SEEDS, SIGNS
from value_direction_custody import ARMS
from value_replay_custody import open_seal, read_fit, write_fit, write_grade, write_seal


def rejected(call, reason):
    try:
        call()
    except ValueError as exc:
        assert reason in str(exc), exc
    else:
        raise AssertionError("invalid staged authority accepted")


def receipt(path, seed):
    pin = base._sha(path.read_bytes())
    value = base._read(path, pin)
    return base.FitReceipt(seed, value["job_id"], pin, value["tape_sha256"])


def toy_payload(path, _source, _fit, _rows, designs):
    path.write_bytes(designs)
    path.chmod(0o600)
    return {"tensor_tape_sha256": base._sha(designs), "tensor_tape_bytes": len(designs),
            "basis_words_sha256": "6"*64, "articles": 16, "tensors": 961}


def main():
    scores = manufactured()
    roster = [{k: item[k] for k in ("id", "width")} for item in scores[SEEDS[0]]]
    metadata = {seed: {"stage_sha256": "a"*64, "protocol_sha256": "b"*64, "seed": seed} for seed in SEEDS}
    grad = {host: dict.fromkeys(BANKS, "f"*64) for host in HOSTS}
    ends = {bank: {a: {host: dict.fromkeys(SIGNS, "e"*64) for host in HOSTS} for a in ARMS} for bank in BANKS}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        physical, rows_by_seed = [], {}
        for i, seed in enumerate(SEEDS):
            rows = [{**source, "passed": True, "reason_codes": [], "target_rms": .25, "geometry": score["geometry"],
                     "audit": {}, "gradient_words": grad, "endpoint_words": ends, "bank_rows": dict.fromkeys(BANKS, 2),
                     "position_sha256": dict.fromkeys(BANKS, "c"*64), "shadow_stock_sha256": dict.fromkeys(HOSTS, "d"*64)}
                    for source, score in zip(roster, scores[seed], strict=True)]
            rows_by_seed[seed] = rows
            result = write_fit(root, "geometry", str(1001+i), roster, metadata[seed], rows, None,
                               tensor_writer=toy_payload, designs=f"invented exact words for {seed}".encode())
            physical.append(receipt(result, seed))
        seal = write_seal(root, "2001", roster, metadata, physical)
        seal_pin = base._sha(seal.read_bytes())
        fits, frozen = open_seal(root, "2001", seal_pin, metadata[SEEDS[0]], roster)
        assert set(fits) == set(SEEDS) and set(frozen) == set(map(str, SEEDS))
        finished = []
        for i, seed in enumerate(SEEDS):
            pin = frozen[str(seed)]["tensor_tape_sha256"]
            result = write_fit(root, "score", str(3001+i), roster, metadata[seed], scores[seed], seal_pin, tensor_source=pin)
            finished.append(receipt(result, seed))
            rejected(lambda: read_fit(root, "score", finished[-1], roster, metadata[seed], seal_pin, tensor_source="7"*64),
                     "changed its role")
        final = write_grade(root, "4001", roster, metadata, finished, "2001", seal_pin)
        safe = base._read(final, base._sha(final.read_bytes()))
        assert safe["frozen_words_used"] and safe["individual_scores_exported"] is False
        assert not any(row["id"] in final.read_text() for row in roster)
        path = root / f"geometry-{SEEDS[0]}" / "design-words.private.pt"
        path.write_bytes(path.read_bytes() + b"!")
        rejected(lambda: write_grade(root, "4002", roster, metadata, finished, "2001", seal_pin),
                 "mode, owner, link or extent")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows_by_seed = deepcopy(rows_by_seed)
        rows_by_seed[SEEDS[0]][0].update(passed=False, reason_codes=["invented_only"], endpoint_words={})
        fit_receipts = []
        for i, seed in enumerate(SEEDS):
            valid = i != 0
            result = write_fit(root, "geometry", str(5001+i), roster, metadata[seed], rows_by_seed[seed], None,
                               tensor_writer=toy_payload, designs=b"invented distinct words" if valid else None)
            fit_receipts.append(receipt(result, seed))
        seal = write_seal(root, "6001", roster, metadata, fit_receipts)
        rejected(lambda: open_seal(root, "6001", base._sha(seal.read_bytes()), metadata[SEEDS[0]], roster),
                 "lacks the entire")
    print("Invented v2 receipts passed complete-role sealing, wrong-source rejection and aggregate custody.")


if __name__ == "__main__":
    main()
