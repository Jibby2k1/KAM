"""Generated formats, authenticated membership and selective local Parquet reads only."""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import fresh_nq_geometry as geometry
import nq_parquet_source as parquet
import run_source_census as census
from materialize_fresh_spans import (
    BANDS, KEY_DOMAIN, LINEAGE, ROLES, SOURCE_STUDY, admit_role_seals, case_id, digest,
    materialize, registered_source, selected_parquet_rows, write_once,
)


KEY = bytes(range(32))
A, B = "a" * 64, "b" * 64


def payload(identity):
    band = BANDS[int(identity > 56)]
    width = 2100 if band == BANDS[0] else 4100
    shell = list(geometry.HEADER) + [20] * (width - len(geometry.HEADER) - len(geometry.SUFFIX)) + list(geometry.SUFFIX)
    ranges = {"removed": [12, 14], "sham": [16, 18], "donor": [20, 22]}
    shell[20:22] = [912, 913]
    views = {"intact": shell}
    for world in ("removed", "sham"):
        low, high = ranges[world]
        views[world] = shell[:low] + [912, 913] + shell[high:]
    target = [101, 102]
    return {
        "example_id": str(identity), "band": band, "prompt_width": width, "receiver": 32, "target": target,
        "target_sha256": geometry.ids_sha(target), "views": views,
        "views_sha256": {world: geometry.ids_sha(view) for world, view in views.items()},
        "geometry": {
            "canonical_visible_alias_counts": [1, 0, 1], "annotated_witness": {"prompt_tokens": ranges["removed"]},
            "edits_relative_to_intact_article": {key: {"prompt_tokens": value} for key, value in ranges.items()},
        },
    }


def fixture_receipt():
    registered = tuple((f"train-{i:05d}-of-00287.parquet", 23, A) for i in range(24))
    chosen = registered[:6]
    metadata = {name: {"path": f"default/{name}", "bytes": size, "sha256": pin} for name, size, pin in registered}
    names = [name for name, _, _ in chosen]
    key_stamp = sha256(KEY_DOMAIN + KEY).hexdigest()
    receipt = {key: A for key in LINEAGE} | {
        "study": SOURCE_STUDY, "status": "provisional_capacity_pass", "source_container": "official_hf_default_train_parquet",
        "overlap_scope": "authenticated_known_roles_only", "hf_revision": parquet.REVISION,
        "hf_original_builder_sha256": parquet.BUILDER_SHA256, "metadata_sha256": parquet.AUTHORITY_SHA256,
        "registered_prefix_plan": list(parquet.PREFIX_PLAN), "first_passing_prefix": 6,
        "provisional_membership_sealed": True, "worker_tokens_materialized": False,
        "mechanism_or_score_used": False, "model_run": False, "original_gcs_member_byte_equivalence_claimed": False,
        "tokenizer_sha256": census.TOKENIZER_PIN, "tokenizer_config_sha256": census.TOKENIZER_CONFIG_PIN,
        "source_metadata": [metadata[name] for name in names], "membership_key_sha256": key_stamp,
        "prefixes": [{"prefix": 6, "shards": names, "provisional_gate_passed": True, "by_shard": {
            name: {"rows_first_pass": 200, "rows_second_pass": 200} for name in names
        }}],
    }
    qualified, ranking = {}, {band: [] for band in BANDS}
    for identity in range(1, 113):
        result = payload(identity)
        name, ordinal = names[identity % len(names)], identity
        reference = census.source_reference(name, ordinal)
        qualified[reference] = ("eligible", census.capture_geometry(result, {"example_id": identity}, name, ordinal))
        ranking[result["band"]].append(reference)
    commitment, role_rows = census.sealed_roles(ranking, qualified, KEY)
    assert key_stamp == commitment
    by_role = {
        role: {"study": census.MEMBERSHIP_STUDY, **{name: receipt[name] for name in LINEAGE}, "role": role,
               "candidate_scope": "provisional_known_overlap_only", "first_passing_prefix": 6,
               "membership_key_sha256": commitment, "rows": rows}
        for role, rows in role_rows.items()
    }
    receipt["membership_files_sha256"] = {role: digest(value) for role, value in by_role.items()}
    return receipt, by_role, registered, metadata


def synthetic_parquet_row(i):
    return {
        "id": str(i), "document": {"title": f"Invented article {i}", "url": "https://en.wikipedia.org/wiki/Invented",
                                  "html": "w", "tokens": [{"token": "w", "is_html": False, "start_byte": 0, "end_byte": 1}]},
        "question": {"text": "Invented?", "tokens": ["Invented", "?"]},
        "long_answer_candidates": [{"start_token": 0, "end_token": 1, "start_byte": 0, "end_byte": 1, "top_level": True}],
        "annotations": [{
            "id": str(981 + i), "long_answer": {"candidate_index": 0, "start_token": 0, "end_token": 1,
                                                 "start_byte": 0, "end_byte": 1},
            "short_answers": [{"start_token": 0, "end_token": 1, "start_byte": 0, "end_byte": 1, "text": "test"}],
            "yes_no_answer": -1,
        }],
    }


class FreshSpanFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, cls.roles, cls.registry, cls.meta = fixture_receipt()

    def counts(self):
        return registered_source(self.source, self.registry, self.meta, KEY)

    def bind(self, role):
        return {"role": role, "protocol_sha256": A, "source_protocol_sha256": A, "source_receipt_sha256": B,
                "membership_sha256": digest(self.roles[role]), "source_registry_sha256": parquet.AUTHORITY_SHA256}

    def test_role_separate_exact_geometry_and_aggregate(self):
        roles = admit_role_seals(self.source, self.roles, self.counts())
        for role in ROLES:
            seen = set()

            def read(member, ordinals):
                seen.update((member, ordinal) for ordinal in ordinals)
                return {i: {"example_id": i} for i in ordinals}

            material = materialize(roles[role], read, lambda row: ("eligible", payload(row["example_id"])),
                                   KEY, self.bind(role))
            wire, ranges, safe = material
            self.assertEqual(seen, {(r["source_member"], r["line_ordinal"]) for r in roles[role]["rows"]})
            self.assertEqual([row["id"] for row in wire["rows"]], [row["case_hmac"] for row in roles[role]["rows"]])
            self.assertEqual([row["id"] for row in ranges["rows"]], [row["id"] for row in wire["rows"]])
            self.assertEqual(safe["articles_by_width"], dict.fromkeys(BANDS, ROLES[role]))
            self.assertEqual(safe["ranges_sha256"], digest(ranges))
            self.assertEqual(safe["wire_sha256"], digest(wire))
            self.assertEqual(safe["exact_same_donor_pairs"], 2 * ROLES[role])
            self.assertNotIn(wire["rows"][0]["id"], str(safe))
            self.assertFalse(safe["model_run"])
            with TemporaryDirectory() as directory:
                out = Path(directory) / role
                write_once(out, material)
                self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE((out / "token-wire.private.json").stat().st_mode), 0o600)
                with self.assertRaisesRegex(ValueError, "already exists"):
                    write_once(out, material)

    def test_roles_missing_reference_prefix_and_key_fail(self):
        counts = self.counts()
        with self.assertRaisesRegex(ValueError, "key commitment"):
            registered_source(self.source, self.registry, self.meta, b"z" * 32)
        invalid = deepcopy(self.roles)
        invalid["confirmation"]["rows"][0] = deepcopy(invalid["engineering"]["rows"][0])
        with self.assertRaisesRegex(ValueError, "share"):
            admit_role_seals(self.source, invalid, counts)
        invalid = deepcopy(self.roles)
        invalid["confirmation"]["rows"][-1]["line_ordinal"] = 0
        with self.assertRaisesRegex(ValueError, "one-based"):
            admit_role_seals(self.source, invalid, counts)
        malformed = deepcopy(self.source)
        malformed["prefixes"][-1]["by_shard"].pop(next(iter(counts)))
        with self.assertRaisesRegex(ValueError, "omits"):
            registered_source(malformed, self.registry, self.meta, KEY)

    def test_ordinal_target_drift_and_hit_only_after_end_reject(self):
        eng = self.roles["engineering"]

        def read(_, ordinals):
            return {i: {"example_id": i} for i in ordinals}

        def drift(row):
            item = payload(row["example_id"])
            item["target"][0] = 127
            item["target_sha256"] = geometry.ids_sha(item["target"])
            return "eligible", item

        with self.assertRaisesRegex(ValueError, "geometry digest"):
            materialize(eng, read, drift, KEY, self.bind("engineering"))
        with self.assertRaisesRegex(ValueError, "identity"):
            materialize(eng, lambda _, ords: {i: {"example_id": i + 1} for i in ords}, drift, KEY, self.bind("engineering"))
        with self.assertRaisesRegex(ValueError, "row ordinal"):
            materialize(eng, lambda _, ords: {i: {"example_id": i} for i in ords[1:]}, drift, KEY,
                        self.bind("engineering"))

    def test_row_groups_open_only_for_selected_ordinals(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        name = "train-00001-of-00287.parquet"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / name
            pq.write_table(pa.Table.from_pylist([synthetic_parquet_row(i) for i in range(6)]), file, row_group_size=2)
            data = file.read_bytes()
            meta = {"path": f"default/{name}", "bytes": len(data), "sha256": sha256(data).hexdigest()}
            with ExitStack() as stack:
                member = parquet.open_train_shard(stack, root, name, meta)
                decoded = []
                real = parquet.restore_example

                def track(row):
                    decoded.append(row["id"])
                    return real(row)

                with patch.object(parquet, "restore_example", track):
                    selected = selected_parquet_rows(member, (6, 1), 6)
                self.assertEqual(decoded, ["0", "5"])
                self.assertEqual([selected[o]["example_id"] for o in (6, 1)], [5, 0])
                for bad in ((0,), (7,), (6, 6)):
                    with self.assertRaisesRegex(ValueError, "one-based"):
                        selected_parquet_rows(member, bad, 6)


if __name__ == "__main__":
    unittest.main()
