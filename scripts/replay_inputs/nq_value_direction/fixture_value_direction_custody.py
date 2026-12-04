"""Independent exact source and full-roster custody checks on invented tapes."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from fixture_engineering_statistics import manufactured
import reader_metric_custody as parent
from reader_metric_statistics import BANKS, HOSTS, SEEDS, SIGNS
from value_direction_custody import ARMS, open_seal, read_fit, write_fit, write_grade, write_seal


def rejected(fn, message):
    try:
        fn()
    except ValueError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError("invalid receipt accepted")


def receipt(path, seed):
    info = parent._read(path, parent._sha(path.read_bytes()))
    return parent.FitReceipt(seed, info["job_id"], parent._sha(path.read_bytes()), info["tape_sha256"])


def main():
    mock_scores = manufactured()
    sources = [{k: row[k] for k in ("id", "width")} for row in mock_scores[SEEDS[0]]]
    identities = {seed: {"seed": seed, "stage_sha256": "d" * 64, "protocol_sha256": "f" * 64}
                  for seed in SEEDS}
    g_words = {host: dict.fromkeys(BANKS, "a" * 64) for host in HOSTS}
    endpoint_words = {bank: {arm: {host: dict.fromkeys(SIGNS, "b" * 64) for host in HOSTS}
                             for arm in ARMS} for bank in BANKS}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        geometry, passed = {}, {}
        for k, seed in enumerate(SEEDS):
            geometry[seed] = rows = [
                {**row, "passed": True, "reason_codes": [], "target_rms": .25, "geometry": report["geometry"],
                 "audit": {}, "gradient_words": g_words, "endpoint_words": endpoint_words}
                for row, report in zip(sources, mock_scores[seed], strict=True)]
            path = write_fit(root, "geometry", str(1001 + k), sources, identities[seed], rows, None)
            passed[seed] = receipt(path, seed)
            assert read_fit(root, "geometry", passed[seed], sources, identities[seed]) == rows
        seal = write_seal(root, "2001", sources, identities, passed.values())
        seal_pin = parent._sha(seal.read_bytes())
        opened = open_seal(root, "2001", seal_pin, identities[SEEDS[0]])
        assert opened["common_by_width"] == {"2k-4k": 8, "4k-8k": 8}
        rejected(lambda: open_seal(root, "2001", "c" * 64, identities[SEEDS[0]]), "failed its exact digest")
        scored = []
        for k, seed in enumerate(SEEDS):
            path = write_fit(root, "score", str(3001 + k), sources, identities[seed], mock_scores[seed], seal_pin)
            scored.append(receipt(path, seed))
        final = write_grade(root, "4001", sources, identities, scored, "2001", seal_pin)
        safe = parent._read(final, parent._sha(final.read_bytes()))
        assert safe["held_role_opened"] is safe["individual_scores_exported"] is False
        assert not any(row["id"] in final.read_text() for row in sources)

        tape = root / f"score-{SEEDS[0]}" / "scores.private.json"
        tape.write_bytes(tape.read_bytes() + b"\n")
        rejected(lambda: write_grade(root, "4002", sources, identities, scored, "2001", seal_pin),
                 "failed its exact digest")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        incomplete = deepcopy(geometry)
        row = incomplete[SEEDS[0]][0]
        row.update(passed=False, reason_codes=["synthetic_stop"], endpoint_words={})
        checked = []
        for k, seed in enumerate(SEEDS):
            path = write_fit(root, "geometry", str(5001 + k), sources, identities[seed], incomplete[seed], None)
            checked.append(receipt(path, seed))
        failed_seal = write_seal(root, "6001", sources, identities, checked)
        rejected(lambda: open_seal(root, "6001", parent._sha(failed_seal.read_bytes()), identities[SEEDS[0]]),
                 "does not admit the full engineering roster")
    print("invented custody passed exact receipts, complete seal, tamper detection and one-row stop")


if __name__ == "__main__":
    main()
