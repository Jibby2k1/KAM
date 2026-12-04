"""Generated examples for fixed source lineage, bridges and role boundaries."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fixture_prefix27_capacity import InventedShard, invented_row, render
from fixture_prefix27_role_issuer import measure_fixture
import prefix45_intake as current

prior, prefix, census, graph = current.prior, current.prefix, current.census, current.graph


def source_fixture(*, enough=True):
    predecessor, replay = measure_fixture(enough=True)
    shards, original, roles24, key24, pin24, known = predecessor
    key27 = b"y"*32
    commitment27 = sha256(prior.KEY_DOMAIN + key27).hexdigest()
    safe27, roster27 = prior.make_role(replay,key27,commitment27,current.PRIOR_PROTOCOL,issue=True)
    capacity27 = replay.aggregate | {"scope_limits": ["invented"]}
    safe27.update(role_issuer_sha256=current.PRIOR_ISSUER,
                  capacity_implementation_sha256=prior.OLD_PREFIX_IMPLEMENTATION,
                  complete_original_capacity_receipt_reproduced=True,scope_limits=["invented"],
                  predecessor_reserved_components=capacity27["predecessor_expanded_distinct_components"])

    def previous_raw(row):
        return next(shard.records[row["line_ordinal"]-1] for shard in shards if shard.name == row["source_member"])

    first, last = [previous_raw(roster27["rows"][i]) for i in (0,-1)]
    bridge = invented_row(9001,title=first["document_title"],query=last["question_text"],band=None)
    linked_to_bridge = invented_row(9002,title=last["document_title"],band=0)
    mixed0,mixed1 = invented_row(9003,band=0),invented_row(9004,title="Fixture Page 9003",band=1)
    shard_factory = []
    for index in range(18):
        alone = [invented_row(5000+10*index+j,band=j%2 if enough else 0) for j in range(6)]
        if index == 0:
            alone += [bridge,linked_to_bridge,mixed0,mixed1]
        shard_factory.append(InventedShard(f"fixture-extra-{index:02}.parquet",alone))
    return (shards+shard_factory, original, roles24, key24, pin24, known,capacity27,roster27,key27,safe27)


class Prefix45(unittest.TestCase):
    key = b"z"*32
    lineage = {"protocol_sha256": current.PROTOCOL}

    def replay(self, *, enough=True, render_callback=render):
        inputs = source_fixture(enough=enough)
        shards, original, roles24, key24, pin24, known, cap, members, key27, safe = inputs
        for shard in shards:
            shard.passes = 0
        selected = current.admit_predecessor(cap,safe,members,safe["membership_sha256"],key24,key27,
                                            scope_limits=["invented"])
        result = current.execute(shards,original,roles24,key24,pin24,known,cap,selected,key27,render_callback)
        self.assertEqual([shard.passes for shard in shards],[1]*27+[2]*18)
        return result

    def test_transitive_bridge_before_rendering_and_exact_balanced_roles(self):
        tested = Counter()

        def observe(row):
            tested[row["example_id"]] += 1
            return render(row)

        ranked,qualified,roots,audit = self.replay(render_callback=observe)
        self.assertEqual(audit["new_rank_rows_rendered"], len(tested))
        self.assertFalse({9001,9002}.intersection(tested))
        self.assertTrue(all(5000 <= number <= 9004 and count == 1 for number,count in tested.items()))
        self.assertEqual(audit["eligible_components_with_candidates_in_both_bands"],1)
        bridges = audit["reserved_component_bridges"]
        self.assertEqual(bridges["expanded_components_merging_independent_prefix27_confirmations"],1)
        self.assertEqual(bridges["expanded_components_merging_any_independent_reserved_pair"],1)
        self.assertEqual(bridges["merged_prior_component_pairs"],1)
        self.assertEqual(bridges["old_independent_reserved_components"]-bridges["expanded_distinct_reserved_components"],1)
        self.assertEqual(audit["prefix27_role_pointers_resolved"],96)
        self.assertEqual(audit["original_role_pointers_resolved"],112)
        payload, safe = current.make_roles(ranked,qualified,roots,self.key,issue=True,lineage=self.lineage)
        self.assertTrue(safe["source_capacity_passed"])
        seen = set()
        for role,count in current.ROLE_COUNTS.items():
            rows = payload[role]["rows"]
            self.assertEqual(Counter(row["band"] for row in rows),dict.fromkeys(graph.BANDS,count))
            self.assertTrue({row["component_hmac"] for row in rows}.isdisjoint(seen))
            self.assertTrue(all(row["source_member"].startswith("fixture-extra") for row in rows))
            seen.update(row["component_hmac"] for row in rows)
        with TemporaryDirectory() as directory:
            out = Path(directory)/"seal"
            current.write_results(out,safe,payload)
            self.assertEqual({x.name for x in out.iterdir()},
                             {"source-intake.safe.json","basis.private.json","optimizer.private.json","development.private.json"})
            self.assertEqual({x.stat().st_mode & 0o777 for x in out.iterdir()},{0o600})
            safe_content = (out/"source-intake.safe.json").read_bytes()
            self.assertNotIn(b"case_hmac",safe_content)
            self.assertNotIn(b"line_ordinal",safe_content)
            self.assertNotIn(b"fixture-",safe_content)
            with self.assertRaisesRegex(ValueError,"unused"):
                current.write_results(out,safe,payload)

    def test_dry_run_under_capacity_and_key_independent_priority(self):
        ranked,qualified,roots,_ = self.replay(enough=False)
        empty,safe = current.make_roles(ranked,qualified,roots,self.key,issue=True,lineage=self.lineage)
        self.assertFalse(safe["source_capacity_passed"])
        self.assertEqual(empty,{})
        result = self.replay()
        def release(key,issue):
            return current.make_roles(*result[:3],key,issue=issue,lineage=self.lineage)
        dry,safe = release(self.key,False)
        self.assertTrue(safe["source_capacity_passed"])
        self.assertFalse(safe["membership_issued"])
        first,_ = release(self.key,True)
        other,_ = release(b"n"*32,True)
        self.assertEqual(dry,{})
        fields = ("band","source_member","line_ordinal","geometry_sha256")
        for role in current.ROLE_COUNTS:
            self.assertEqual([[x[field] for field in fields] for x in first[role]["rows"]],
                             [[x[field] for field in fields] for x in other[role]["rows"]])
            self.assertNotEqual([x["case_hmac"] for x in first[role]["rows"]],
                                [x["case_hmac"] for x in other[role]["rows"]])

    def test_fail_closed_role_digest_scope_and_changed_component(self):
        shards, original, roles24, key24, pin24, known,cap,members,key27,safe = source_fixture()
        pin = safe["membership_sha256"]
        changed = deepcopy(members)
        changed["rows"][0]["component_hmac"] = "a"*64
        with self.assertRaisesRegex(ValueError,"pointer bytes"):
            current.admit_predecessor(cap,safe,changed,pin,key24,key27,scope_limits=["invented"])
        with self.assertRaisesRegex(ValueError,"reservation lineage"):
            current.admit_predecessor(cap,safe | {"role":"different_role"},members,pin,key24,key27,
                                      scope_limits=["invented"])
        with self.assertRaisesRegex(ValueError,"key or disjoint"):
            current.execute(shards,original,roles24,key24,pin24,known,cap,changed["rows"],key27,render)
        drift = deepcopy(cap)
        drift["prefix27"]["candidate_components"] += 1
        with self.assertRaisesRegex(ValueError,"identity graph differs"):
            current.execute(shards,original,roles24,key24,pin24,known,drift,members["rows"],key27,render)
        with patch.object(current,"PRIOR_PROTOCOL","3"*64), self.assertRaisesRegex(ValueError,"reservation lineage"):
            current.admit_predecessor(cap,safe,members,pin,key24,key27,scope_limits=["invented"])


if __name__ == "__main__":
    unittest.main()
