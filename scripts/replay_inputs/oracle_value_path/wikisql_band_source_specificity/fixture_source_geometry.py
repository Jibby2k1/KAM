"""Exercise exact top-eight matching and the blind source wire on invented cases."""

from itertools import combinations
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import source_geometry as source


def reject(run, message):
    try:
        run()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("invalid source geometry was accepted")


def brute_force(evidence, pool, caliper, limit):
    possible = []
    for path in combinations(pool, len(evidence)):
        distances = [abs(a - b) for a, b in zip(evidence, path, strict=True)]
        if max(distances) <= caliper:
            possible.append((sum(distances), path))
    return sorted(possible)[:limit]


def check_exact_dp():
    random = Random(817483)
    for _ in range(1_000):
        evidence = sorted(random.sample(range(30), random.randint(1, 5)))
        pool = sorted(random.sample(range(30), random.randint(1, 10)))
        caliper = random.randint(0, 20)
        limit = random.randint(1, 8)
        assert source.ranked_backgrounds(evidence, pool, caliper=caliper, limit=limit) == brute_force(
            evidence, pool, caliper, limit)
    evidence = [4, 8, 12]
    pool = [2, 6, 10, 14]
    assert source.ranked_backgrounds(evidence, pool, caliper=2) == [
        (6, (2, 6, 10)), (6, (2, 6, 14)), (6, (2, 10, 14)), (6, (6, 10, 14))]
    assert source.ranked_backgrounds([3, 4], [1, 39], caliper=5) == []
    reject(lambda: source.ranked_backgrounds([3, 2], [1, 4]), "sorted distinct")


def make_case(index, width, evidence_blocks, foil_blocks, gold, sham):
    question, receiver = width - 32, width - 12
    original = [position for block in evidence_blocks for position in source.position_span(block, question)]
    case = {"id": f"{index:064x}", "width": width, "preoption": receiver - 1, "receiver": receiver, "evidence": original}
    geometry = {"width": width, "question_start": question, "evidence_blocks": evidence_blocks,
                "foil_blocks": foil_blocks, "gold_span": gold, "sham_span": sham}
    return case, geometry


def generated_groups():
    cases = [
        make_case(1, 704, [0, 2], [1, 3, 4, 5, 6, 7], [140, 142], [87, 89]),
        make_case(2, 704, [0], [1, 3, 4, 5, 6, 7], [14, 16], [87, 89]),
        make_case(3, 1024, list(range(8)), list(range(8, 14)), [140, 142], [530, 532]),
        make_case(4, 896, [0, 2], list(range(6, 12)), [140, 142], [418, 420]),
    ]
    matched, empty, few, caliper = (source.build_row(*s) for s in cases)
    assert [m["match_status"] for m, _ in (matched, empty, few, caliper)] == ["matched", *source.FAILURES]
    row = matched[0]
    assert row["anchor"] == list(range(1, 64)) and row["evidence"] == list(range(128, 192))
    assert len(row["backgrounds"]) == 8
    assert all({87, 88}.isdisjoint(candidate["positions"]) for candidate in row["backgrounds"])
    assert all(set(candidate["positions"]).isdisjoint(row["anchor"] + row["evidence"])
               for candidate in row["backgrounds"])
    bad_receiver = cases[0][0] | {"receiver": cases[0][0]["receiver"] + 1}
    reject(lambda: source.build_row(bad_receiver, cases[0][1]), "receiver bounds changed")
    bad_foil = cases[0][1] | {"foil_blocks": [0, 1, 3, 4, 5, 6, 7]}
    reject(lambda: source.build_row(cases[0][0], bad_foil), "sender or foil geometry changed")

    geometries = [matched, empty, few, caliper] * 12
    rows = [case | {"id": f"{number:064x}"} for number, (case, _) in enumerate(geometries, 1)]
    return rows, [audit for _, audit in geometries]


def freeze_fixture(root):
    rows, audit = generated_groups()
    records = []
    for row in rows:
        worlds = []
        for index in range(3):
            shared = [128000] + [3 + index] * (row["width"] - 2)
            worlds.append([shared + [20], shared + [21]])
        records.append({"id": row["id"], "views": {"aligned_short": worlds}})
    wire = root / "wire.private.json"
    wire_pin = source.write(wire, {"study": source.LAYOUT_STUDY, "rows": records})
    stage = root / "geometry"
    stage.mkdir(mode=0o700)
    pins = {"strict_layout_sha256": source.LAYOUT_PIN, "wire_sha256": wire_pin}
    manifest_pin, manifest = source.freeze(stage, rows, audit, pins)
    assert manifest["matched_families"] == 12 and manifest["failure_counts"] == dict.fromkeys(source.FAILURES, 12)
    assert manifest["nearest_matched_positions"] == 12 * 64
    assert manifest["candidate_counts"] == {0: 36, 8: 12}
    admitted, blind = source.load_worker(stage, manifest_pin, wire)
    assert admitted["source_only"] is True and admitted["contains_answer_orientation"] is False
    assert len(blind) == 48 and set(blind[0]) == source.GEOMETRY_KEYS | {"worlds"}
    assert blind[3]["worlds"] == records[3]["views"]["aligned_short"]
    assert blind[0]["backgrounds"] == rows[0]["backgrounds"]
    for candidate in blind:
        assert not {"role", "answer", "expected", "family"}.intersection(candidate)
    reject(lambda: source.load_worker(stage, "0" * 64, wire), "commitment mismatch")
    with (stage / source.ROSTER).open("ab") as file:
        file.write(b" ")
    reject(lambda: source.admit_roster(stage, manifest_pin), "commitment mismatch")
    invalid = rows[0] | {"backgrounds": rows[0]["backgrounds"][::-1]}
    reject(lambda: source.validate_row(invalid), "unique distance and lexical order")


def check():
    source.checked_parent_code()
    check_exact_dp()
    with TemporaryDirectory(prefix="invented-wikisql-source-specificity-") as temporary:
        freeze_fixture(Path(temporary))
    print("Verified 1,000 exact top-k assignments and a generated 48-case blind source roster.")


if __name__ == "__main__":
    check()
