"""Generated-only legacy replay and transitive extension checks."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
import unittest

import prefix27_capacity as extension


census, graph = extension.census, extension.graph


class InventedShard:
    def __init__(self, name, records):
        self.name = name
        self.records = records
        self.passes = 0

    def rows(self):
        self.passes += 1
        yield from enumerate(self.records, 1)


def invented_row(number, *, title=None, query=None, band=0):
    article = title or f"Fixture Page {number}"
    question = query or f"Unique fixture query about entry {number}?"
    return {"example_id": number, "document_title": article,
            "document_url": "https://en.wikipedia.org/wiki/" + article.replace(" ", "_"),
            "question_text": question, "band": band}


def render(original):
    band = original["band"]
    if band is None:
        return "annotation_ineligible", None
    pin = sha256(str(original["example_id"]).encode()).hexdigest()
    return "eligible", {"example_id": str(original["example_id"]), "band": graph.BANDS[band],
                        "prompt_width": 2850 + 2000 * band, "receiver": 2800 + 2000 * band,
                        "views_sha256": pin, "target_sha256": pin, "geometry": {"generated": True}}


def old_fixture():
    names = [f"fixture-{i:02}.parquet" for i in range(27)]
    # ≥56 independent eligible families per band makes the legacy role draw real.
    old_inputs = {name: [invented_row(1 + 6 * i + j, band=j % 2) for j in range(6)]
                  for i, name in enumerate(names[:24])}
    old_shards = [InventedShard(name, entries) for name, entries in old_inputs.items()]
    first_audit, projected, rows = {}, [], {}
    for shard in old_shards:
        stats = Counter()
        for ordinal, content in shard.rows():
            row, audit = census.project(shard.name, ordinal, content)
            projected.append(row)
            rows[row.ref] = content
            stats.update(audit)
            stats["rows_first_pass"] += 1
        first_audit[shard.name] = dict(stats)
    known = (graph.Reservation("fixture_history", frozenset((graph.Key("nq_id", "1"),))),)
    old_summary, ranked, records = census.assess_prefix(old_shards, projected, first_audit, known, render)
    key = bytes(range(32))
    key_digest, members = census.sealed_roles(ranked, records, key)
    historical_receipt = {field: f"invented-{field}" for field in extension.LINEAGE}
    historical_receipt["prefixes"] = [{"prefix": 6}, {"prefix": 12},
                                      {"prefix": 24, "shards": names[:24], **old_summary}]
    role_bytes = {role: census.json_bytes({"study": census.MEMBERSHIP_STUDY,
                                          **{field: historical_receipt[field] for field in extension.LINEAGE},
                                          "role": role, "candidate_scope": "provisional_known_overlap_only",
                                          "first_passing_prefix": 24, "membership_key_sha256": key_digest,
                                          "rows": items})
                  for role, items in members.items()}

    def source_for(item):
        return rows[census.source_reference(item["source_member"], item["line_ordinal"])]

    engineering = source_for(members["engineering"][0])
    confirm = source_for(members["confirmation"][0])
    fresh_old = rows[ranked[graph.BANDS[0]][56]]
    extra = {
        names[24]: [invented_row(2001, title=engineering["document_title"], query=fresh_old["question_text"], band=None),
                    invented_row(2002, band=0)],
        names[25]: [invented_row(2003, title=engineering["document_title"], query=confirm["question_text"], band=None),
                    invented_row(2004, band=1)],
        names[26]: [invented_row(2005, band=0), invented_row(2006, title="Fixture Page 2005", band=1)],
    }
    shards = [InventedShard(name, items) for name, items in (old_inputs | extra).items()]
    return shards, historical_receipt, role_bytes, key, key_digest, known


class Tests(unittest.TestCase):
    def test_shares_geometry_and_globally_reserves_bridge(self):
        args = old_fixture()
        seen = Counter()

        def count_render(row):
            seen[row["example_id"]] += 1
            return render(row)

        result = extension.execute(*args, count_render)
        shards, prior, _, _, _, _ = args
        self.assertEqual([shard.passes for shard in shards], [2] * 27)
        self.assertEqual(result["prefix27"]["candidate_rows"], 150)
        self.assertEqual(result["prefix24_replayed_subtree_sha256"], extension.canon_digest(prior["prefixes"][-1]))
        self.assertEqual(result["geometry_rows_rendered_once_shared"], len(seen))
        self.assertEqual(set(seen.values()), {1})
        for number in (1, 2001, 2003):
            self.assertNotIn(number, seen)
        self.assertEqual(result["expanded_components_bridging_both_prior_roles"], 1)
        self.assertEqual(result["expanded_prior_role_components_touching_appended_members"], 1)
        by_width = result["prefix27"]["known_scope_independent_candidates_by_width"]
        self.assertEqual(sum(by_width.values()), (143 - 112 - 1) + 3)
        self.assertEqual(result["predecessor_expanded_distinct_components"], 111)
        self.assertNotIn("provisional_gate_passed", result["prefix27"])
        for secret in ("case_hmac", "geometry_sha256", "publisher_id", "source_member", "line_ordinal"):
            self.assertNotIn(f'"{secret}"', census.json_bytes(result).decode())

    def test_rejects_old_graph_count_or_member_drift(self):
        shards, prior, roster, key, key_digest, history = old_fixture()
        changed = deepcopy(prior)
        changed["prefixes"][-1]["candidate_rows"] += 1
        with self.assertRaisesRegex(ValueError, "24-member subtree"):
            extension.execute(shards, changed, roster, key, key_digest, history, render)

        wrong = dict(roster)
        members = census.decode_json(wrong["engineering"])
        members["rows"][0]["geometry_sha256"] = "f" * 64
        wrong["engineering"] = census.json_bytes(members)
        with self.assertRaisesRegex(ValueError, "geometry or ranking changed"):
            extension.execute(shards, prior, wrong, key, key_digest, history, render)

        members["rows"][0]["case_hmac"] = "a" * 64
        wrong["engineering"] = census.json_bytes(members)
        with self.assertRaisesRegex(ValueError, "failed HMAC"):
            extension.execute(shards, prior, wrong, key, key_digest, history, render)
        with self.assertRaisesRegex(ValueError, "both original"):
            extension.execute(shards, prior, {"engineering": roster["engineering"]}, key, key_digest, history, render)

    def test_split_expected_member_count(self):
        shards, prior, roster, key, key_digest, history = old_fixture()
        with self.assertRaisesRegex(ValueError, "exactly 27"):
            extension.execute(shards[:-1], prior, roster, key, key_digest, history, render)
        with self.assertRaisesRegex(ValueError, "leading members"):
            extension.execute([shards[1], shards[0], *shards[2:]], prior, roster, key, key_digest, history, render)
        self.assertEqual(sum(row[1] for row in extension.TAIL), extension.ADD_BYTES)
        self.assertLess(extension.PREFIX_BYTES, extension.BYTE_CAP)


if __name__ == "__main__":
    unittest.main()
