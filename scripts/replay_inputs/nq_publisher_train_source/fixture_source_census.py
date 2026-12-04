"""Generated file custody, transitive across-prefix exclusion and first-passing roster."""

from collections import Counter
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from fixture_train_annotation import invented
import run_source_census as census
import source_components as graph


def reject(action, expected):
    try:
        action()
    except ValueError as exc:
        assert expected in str(exc)
    else:
        raise AssertionError("accepted a broken source fixture")


def basic(n, band, **override):
    return {"example_id": n, "question_text": f"invented query number {n}", "document_title": f"Invented Page {n}",
            "document_url": f"https://en.wikipedia.org/wiki/Invented_Page_{n}?oldid=5",
            "document_tokens": [{"token": f"Invented entire article {n} anchored for the fixture.", "html_token": False}],
            "fixture_band": band, **override}


def tokens_example():
    row = invented()
    # Establish the prequalification exact-source witness function separately.
    witnesses, status = census.known_witness_sentences(row, row["document_tokens"])
    assert status in ("no_informative_witness", "informative_witness_projected")
    assert all(sentence.endswith((".", "!", "?")) for sentence in witnesses)
    assert census.known_witness_sentences({**row, "annotations": None}, row["document_tokens"])[1] == "annotation_coordinates_unavailable"
    modified = json.loads(json.dumps(row))
    modified["annotations"][0]["long_answer"]["end_byte"] += 1
    assert census.known_witness_sentences(modified, row["document_tokens"])[1] == "annotation_coordinates_partial"
    words = "Near the waterfront local volunteers built a striking reading room.".split()
    html = " ".join(words)
    offsets, current = [], 0
    for word in words:
        offsets.append({"token": word, "html_token": False, "start_byte": current, "end_byte": current + len(word)})
        current += len(word) + 1
    coordinates = {"start_token": 0, "end_token": len(words), "start_byte": 0, "end_byte": len(html)}
    example = {"document_html": html, "annotations": [{"long_answer": {**coordinates, "candidate_index": 0}}],
               "long_answer_candidates": [coordinates]}
    assert census.known_witness_sentences(example, offsets) == ((html,), "informative_witness_projected")


def setup_shards(root):
    first_low = [basic(n, "2k-4k") for n in range(1, 56)]
    first_high = [basic(n, "4k-8k") for n in range(201, 256)]
    bridge = basic(500, None, question_text=first_low[0]["question_text"], document_title="Old Alias",
                   document_url="https://en.wikipedia.org/wiki/Old_Alias?oldid=99")
    rows = [first_low, first_high, [bridge] + [basic(n, "2k-4k") for n in range(100, 103)],
            [basic(n, "4k-8k") for n in range(300, 303)], [basic(9999, "2k-4k")], [basic(9998, "4k-8k")]]
    registry = []
    for number, content in enumerate(rows):
        name = f"test-{number}.jsonl.gz"
        raw = gzip.compress(b"".join(census.json_bytes(item) for item in content), mtime=0)
        (root / name).write_bytes(raw)
        registry.append((name, len(raw), sha256(raw).hexdigest()))
    metadata = {"study": census.META_STUDY, "objects": [
        {"name": name, "bytes": size, "sha256": pin, "generation": "12", "crc32c": None} for name, size, pin in registry]}
    return registry, metadata


def exercise(root):
    registry, metadata = setup_shards(root)
    verified = census.metadata_rows(metadata, 6, registry)
    bad = {**metadata, "objects": metadata["objects"].copy()}
    bad["objects"][0] = {**bad["objects"][0], "bytes": 10000}
    reject(lambda: census.metadata_rows(bad, 6, registry), "disagrees")
    reject(lambda: census.decode_json(b'{"x":1,"x":2}'), "duplicate")
    ledger = {"study": census.LEDGER_STUDY, "sources": [{"role": "known_role", "authority_sha256": ["a" * 64],
                                                       "status": "partial_projection"}],
              "entries": [{"role": "known_role", "keys": [[key.namespace, key.value] for key in sorted(graph.article_keys(page="Old Alias"))]}],
              "unavailable": [{"role": "known_role", "reason": "historical_body_unavailable"}]}
    known, coverage = census.parse_extra(ledger)
    assert coverage["named_sources"]["known_role"]["entries"] == 1
    assert coverage["unavailable"] == {"known_role": "historical_body_unavailable"}
    invalid = json.loads(json.dumps(ledger))
    invalid["entries"][0]["keys"][0][0] = "unscoped_identity"
    reject(lambda: census.parse_extra(invalid), "unknown identity")
    invocations = Counter()
    opened = []

    def render(row):
        n = row["example_id"]
        invocations[n] += 1
        width_band = row["fixture_band"]
        assert width_band is not None  # The unqualified bridge is excluded by the graph first.
        return "eligible", {"example_id": str(n), "band": width_band,
                            "prompt_width": 4000 if width_band == "2k-4k" else 5500, "receiver": 200,
                            "views_sha256": {"intact": "1" * 64, "removed": "2" * 64, "sham": "3" * 64},
                            "target_sha256": "4" * 64, "geometry": {"fixture_only": True}}

    with ExitStack() as stack:
        def reader(name):
            opened.append(name)
            return census.open_shard(stack, root, name, verified[name])

        prefixes, roster, results = census.run_prefixes(reader, 6, known, render, registry)
    assert len(opened) == 4 and [row["prefix"] for row in prefixes] == [2, 4]
    assert prefixes[0]["known_scope_independent_candidates_by_width"] == {"2k-4k": 55, "4k-8k": 55}
    assert prefixes[1]["known_scope_independent_candidates_by_width"] == {"2k-4k": 57, "4k-8k": 58}
    assert prefixes[1]["blocked_components_by_known_role"] == {"known_role": 1}
    assert invocations[1] == 1 and census.source_reference(registry[0][0], 1) not in results and max(invocations.values()) == 1
    lineage = dict.fromkeys(("protocol_sha256", "metadata_sha256", "history_ledger_sha256", "tokenizer_sha256",
                            "tokenizer_config_sha256", "graph_sha256", "geometry_sha256", "annotation_sha256"), "a" * 64)
    safe = {**lineage, "first_passing_prefix": 4}
    receipt_only = root / "capacity"
    census.publish(receipt_only, safe, roster, results)
    assert [x.name for x in receipt_only.iterdir()] == ["source-capacity.safe.json"]
    key = bytes(range(32))
    sealed = root / "sealed"
    pin = census.publish(sealed, safe, roster, results, key)
    record = json.loads((sealed / "source-capacity.safe.json").read_bytes())
    assert pin == sha256((sealed / "source-capacity.safe.json").read_bytes()).hexdigest()
    assert record["provisional_membership_sealed"] and len(record["membership_files_sha256"]) == 2
    roles = {}
    for name, counts in (("engineering", 8), ("confirmation", 48)):
        path = sealed / f"{name}.private.json"
        assert path.stat().st_mode & 0o777 == 0o600
        assert sha256(path.read_bytes()).hexdigest() == record["membership_files_sha256"][name]
        role = json.loads(path.read_bytes())
        assert role["membership_key_sha256"] == record["membership_key_sha256"]
        assert Counter(row["band"] for row in role["rows"]) == {band: counts for band in graph.BANDS}
        assert all(set(row) == {"case_hmac", "band", "source_member", "line_ordinal", "geometry_sha256"} for row in role["rows"])
        roles[name] = {row["case_hmac"] for row in role["rows"]}
    assert not roles["engineering"] & roles["confirmation"]
    reject(lambda: census.publish(sealed, safe, roster, results, key), "already exists")
    reject(lambda: census.open_shard(ExitStack(), root, registry[0][0], {**verified[registry[0][0]], "sha256": "f" * 64}), "compressed bytes")


def main():
    os.umask(0o077)
    tokens_example()
    with TemporaryDirectory() as directory:
        exercise(Path(directory))
    print("invented immutable gzip prefixes, pre-eligibility bridge, first-pass seal, optional ledger and private custody passed")


if __name__ == "__main__":
    main()
