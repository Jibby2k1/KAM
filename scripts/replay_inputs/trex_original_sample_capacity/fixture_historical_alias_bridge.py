"""Invented custody, normalization and role-binding checks for the T-REx bridge."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata
from unittest.mock import patch

import historical_alias_bridge as bridge


def legacy_modules(path):
    return bridge._modules(path)


def write_json(path, payload):
    data = (json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n").encode()
    path.write_bytes(data)
    path.chmod(0o600)
    return sha256(data).hexdigest()


def historical_manifests(root, history, graph):
    by_role, start = {}, 0
    for role in (*history.BASE, *history.NATIVE):
        count, = [n for existing, _, n in history.REGISTRY.values() if existing == role]
        by_role[role] = range(start, start + count)
        start += count
    assert start == 880

    def row(i):
        return {"id": i, "title_sha256": graph.digest(graph.legacy_title(f"Study_Ｔitle {i}")),
                "question_sha256": graph.digest(f"which topic {i}"), "input_sha256": graph.digest(f"input {i}")}

    pins = {}
    for filename, (role, _, count) in history.REGISTRY.items():
        rows = [row(i) for i in by_role.get(role, range(count))]
        if role == "question_prior":
            value = {"panels": {"calibration": rows[:count // 2], "test": rows[count // 2:]}}
        elif role in history.PAIR_ROLES:
            key = "cases" if role == "cached_readers" else "pairs"
            value = {key: [{"supported": a, "unanswerable": b} for a, b in zip(rows[::2], rows[1::2], strict=True)]}
        else:
            value = {"cases": rows}
        pins[filename] = (role, write_json(root / filename, value), count)
    return pins


def try_bad(callback, reason=None):
    try:
        callback()
    except (bridge.BridgeError, OSError) as exc:
        assert reason is None or str(exc) == reason
    else:
        raise AssertionError("improper admission")


def test(legacy_dir):
    graph, history, project = legacy_modules(legacy_dir)
    with TemporaryDirectory() as named:
        root = Path(named)
        manifests = root / "manifests"
        manifests.mkdir(mode=0o700)
        registry = historical_manifests(manifests, history, graph)
        with patch.object(history, "REGISTRY", registry), patch.object(bridge, "_modules", return_value=(graph, history, project)):
            nqpins = (*bridge._old_nq_pins(history), next(iter(project.NQ_SOURCES.values())))
            hotpins = (*project.HOTPOT_ARCHIVE.values(), *project.HOTPOT_PUBLISHER)
            nq = graph.article_keys(publisher_id=8, page="Study_Ｔitle 8", question="which topic 8",
                                    complete_body="Whole grounded body.", witnessed_sentences=("Whole known witness.",),
                                    rendered_input_legacy=graph.digest("input 8"))
            hotpot = graph.article_keys(page="Hot_Article", complete_body="Shared Café. Sentinel!",
                                        witnessed_sentences=("An annotated witness!",))
            two = graph.article_keys(page="Two Article", complete_body="Shared Café. Sentinel!")
            evidence = frozenset((graph.text_key("legacy_title", graph.legacy_title("Evidence_Only")),))
            sources = [project.Projection(project.NQ_ROLE, nqpins, (nq,), "partial_projection", {}),
                       project.Projection(project.HOTPOT_ROLE, hotpins, (hotpot,), "verified_projection", {}),
                       project.Projection(project.EVIDENCE_ROLE, (project.EVIDENCE_FIT,), (evidence,), "partial_projection", {}),
                       project.Projection(bridge.FIT64, (project.LOCKED_ROLES[bridge.FIT64][0],), (two,), "verified_projection", {}),
                       project.Projection("invented_unrelated_role", ("0" * 64,), (hotpot,), "verified_projection", {})]
            ledger, _ = project.capsule(sources, {})
            file = root / "extra-history.private.json"
            file_pin = write_json(file, ledger)
            args = {"legacy_code_dir": legacy_dir, "nq_manifest_dir": manifests, "ledger_path": file, "ledger_sha256": file_pin}
            exact = bridge.load_bridge(**args)
            assert exact.match("study title 8", "other words") == {("nq", "article_title")}
            title = "Study＿Ｔitle\u00a08"
            trex_title = " ".join(unicodedata.normalize("NFKC", title.replace("_", " ")).casefold().split())
            assert trex_title == "study_title 8" and graph.legacy_title(title) == "study title 8"
            assert exact.match(title, "other words") == {("nq", "article_title")}
            assert exact.match("study title 8", "Whole grounded body.", ["whole KNOWN witness."]) == {
                ("nq", "article_title"), ("nq", "body_exact"), ("nq", "evidence_sentence_exact")}
            assert exact.match("HOT ARTICLE", "shared CAFE\u0301.   sentinel!", ["AN annotated witness!"]) == {
                ("hotpotqa", "article_title"), ("hotpotqa", "body_exact"), ("2wiki", "body_exact"),
                ("hotpotqa", "evidence_sentence_exact")}
            assert exact.match("Evidence Only", "invented") == {("hotpotqa", "article_title")}
            assert exact.match("Other", "Shared Café Sentinel!", ["An annotated witness?"]) == set()
            assert exact.match("Other", "prefix: Shared Café. Sentinel!", ["Shared Café. Sentinel!"]) == set()
            assert exact.match("Other", "invented", ["Hot Article"]) == set()
            assert exact.match("Other", "Shared Café. Sentinel!") == {("hotpotqa", "body_exact"), ("2wiki", "body_exact")}
            report = exact.coverage()
            assert report["named_sources"][bridge.NQ_MANIFESTS]["distinct_keys"]["article_title"] == 880
            assert report["roles"]["nq"]["article_title"] == {"status": "partial", "identities": 880}
            assert report["roles"]["hotpotqa"]["evidence_sentence_exact"]["identities"] == 1
            assert all(value == {"status": "unavailable", "identities": 0} for value in report["roles"]["maven"].values())
            encoded = json.dumps(report)
            for secret in ("Study_", "Native_Name", "Whole grounded", "invented_unrelated_role", "An annotated witness", graph.digest("evidence only")):
                assert secret not in encoded
            report["roles"]["nq"].clear()
            assert exact.coverage()["roles"]["nq"]

            try_bad(lambda: bridge.load_bridge(**(args | {"ledger_sha256": "1" * 64})), "ledger_pin_mismatch")
            invalid = root / "forged.private.json"
            nq_row = next(row for row in ledger["entries"] if row["role"] == project.NQ_ROLE)
            nq_row["keys"] = sorted([[kind, "9"] if kind == "nq_id" else [kind, word] for kind, word in nq_row["keys"]])
            forged = write_json(invalid, ledger)
            try_bad(lambda: bridge.load_bridge(**(args | {"ledger_path": invalid, "ledger_sha256": forged})),
                    "historical_nq_source_anchor_mismatch")
            nq_row["keys"] = sorted([[kind, "8"] if kind == "nq_id" else [kind, word] for kind, word in nq_row["keys"]])
            record = next(row for row in ledger["sources"] if row["role"] == project.HOTPOT_ROLE)
            record["authority_sha256"] = sorted(project.HOTPOT_ARCHIVE.values())
            record["status"] = "partial_projection"
            forged = write_json(invalid, ledger)
            try_bad(lambda: bridge.load_bridge(**(args | {"ledger_path": invalid, "ledger_sha256": forged})),
                    "unexpected_legacy_comparable_namespace")
            record["authority_sha256"] = ["2" * 64]
            forged = write_json(invalid, ledger)
            try_bad(lambda: bridge.load_bridge(**(args | {"ledger_path": invalid, "ledger_sha256": forged})),
                    "legacy_capsule_source_authority")
            file.chmod(0o644)
            try_bad(lambda: bridge.load_bridge(**args), "ledger_file_not_owner_only_or_size")
            file.chmod(0o600)
            link = root / "link.private.json"
            link.symlink_to(file)
            try_bad(lambda: bridge.load_bridge(**(args | {"ledger_path": link})))
            try_bad(lambda: bridge.load_bridge(**(args | {"ledger_sha256": None})), "missing_independent_ledger_pin")
            only_titles = bridge.load_bridge(legacy_code_dir=legacy_dir, nq_manifest_dir=manifests)
            assert only_titles.match("study title 8", "Whole grounded body.") == {("nq", "article_title")}
            assert only_titles.coverage()["roles"]["nq"]["body_exact"]["status"] == "unavailable"
            assert bridge.load_bridge(legacy_code_dir=legacy_dir).match("study title 8", "Whole grounded body.") == set()

        bad_code = root / "changed"
        bad_code.mkdir()
        for name in bridge.CODE_PINS:
            source = (legacy_dir / f"{name}.py").read_bytes()
            (bad_code / f"{name}.py").write_bytes(source + (b"\n" if name == "history_inventory" else b""))
        try_bad(lambda: bridge.load_bridge(legacy_code_dir=bad_code), "legacy_code_pin_mismatch")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-code-dir", required=True, type=Path)
    test(parser.parse_args().legacy_code_dir)
    print("invented historical alias bridge fixture passed")
