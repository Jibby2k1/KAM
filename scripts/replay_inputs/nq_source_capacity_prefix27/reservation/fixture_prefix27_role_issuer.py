"""Invented prefix-27 closure, role and safe-output tests."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import prefix27_role_issuer as role
from fixture_prefix27_capacity import invented_row, old_fixture, render


def measure_fixture(*, enough):
    args = old_fixture()
    if enough:
        for group, shard in enumerate(args[0][-3:]):
            shard.records.extend(invented_row(3000 + 100*group + offset, band=offset % 2) for offset in range(36))
    measured = role.replay_with_inventory(*args, render)
    old = role.prefix.execute(*args, render)
    if measured.aggregate != old:
        raise AssertionError("new transparent inventory differs from the old source-only computation")
    return args, measured


class Roles(unittest.TestCase):
    role_key = bytes(reversed(range(32)))
    role_protocol = "a"*64
    receipt_path = None

    @classmethod
    def setUpClass(cls):
        cls.args, cls.replay = measure_fixture(enough=True)
        cls.small_args, cls.small = measure_fixture(enough=False)

    def propose(self, replay=None, key=None, issue=True):
        key = self.role_key if key is None else key
        return role.make_role(self.replay if replay is None else replay, key, role.digest(role.KEY_DOMAIN+key),
                              self.role_protocol, issue=issue)

    def test_one_balanced_source_only_role_and_dry_run(self):
        safe, member = self.propose()
        self.assertTrue(safe["source_capacity_passed"])
        self.assertEqual(safe["minimum_by_width"], {"2k-4k": 48, "4k-8k": 48})
        self.assertEqual(safe["sealed_by_width"], safe["minimum_by_width"])
        self.assertEqual(safe["remaining_by_width"],
                         {band: safe["source_capacity_by_width"][band]-48 for band in role.graph.BANDS})
        self.assertEqual(safe["membership_sha256"], role.digest(role.census.json_bytes(member)))
        self.assertEqual(len(member["rows"]), 96)
        self.assertEqual({key for row in member["rows"] for key in row},
                         {"case_hmac", "component_hmac", "band", "source_member", "line_ordinal", "geometry_sha256"})

        ranks = role.rank_roster(self.replay)
        expected = [ref for band in role.graph.BANDS for ref in ranks[band][:48]]
        refs = [role.census.source_reference(row["source_member"], row["line_ordinal"]) for row in member["rows"]]
        self.assertEqual(refs, expected)
        self.assertEqual(len({row["component_hmac"] for row in member["rows"]}), 96)
        self.assertEqual(self.replay.aggregate["expanded_components_bridging_both_prior_roles"], 1)
        self.assertEqual({shard.passes for shard in self.args[0]}, {4})
        self.assertTrue(all(self.replay.by_ref[ref][1].roles == frozenset() for ref in refs))
        safe_bytes = role.census.json_bytes(safe)
        for tag in (b'"case_hmac"', b'"component_hmac"', b'"source_member"', b'"line_ordinal"', b'"geometry_sha256"'):
            self.assertNotIn(tag, safe_bytes)
        for key in ("scoring_authorized", "model_run", "held_scores_opened", "answer_labels_issued",
                    "worker_tokens_materialized"):
            self.assertIs(safe[key], False)

        dry, absent = self.propose(issue=False)
        self.assertIsNone(absent)
        self.assertTrue(dry["source_capacity_passed"])
        self.assertFalse(dry["membership_issued"])
        self.assertEqual(dry["source_capacity_by_width"], dry["remaining_by_width"])
        self.assertNotIn("membership_sha256", dry)

    def test_no_under_capacity_role_and_key_only_pseudonymizes(self):
        safe, member = self.propose(replay=self.small)
        self.assertFalse(safe["source_capacity_passed"])
        self.assertIsNone(member)
        key_2 = b"r"*32
        _, original = self.propose()
        _, rekeyed = self.propose(key=key_2)
        fields = ("band", "source_member", "line_ordinal", "geometry_sha256")
        self.assertEqual([[r[k] for k in fields] for r in original["rows"]],
                         [[r[k] for k in fields] for r in rekeyed["rows"]])
        self.assertTrue(set(row["case_hmac"] for row in original["rows"]).isdisjoint(
            row["case_hmac"] for row in rekeyed["rows"]))
        with self.assertRaisesRegex(ValueError, "distinct and independently committed"):
            old_key = self.args[3]
            role.membership_key_secret(old_key, role.digest(role.KEY_DOMAIN+old_key), old_key)
        with self.assertRaisesRegex(ValueError, "independently committed"):
            role.membership_key_secret(key_2, role.digest(role.KEY_DOMAIN+self.role_key), self.args[3])

    def test_reject_cross_band_duplicate_and_receipt_drift(self):
        replay = deepcopy(self.replay)
        upper, lower = role.graph.BANDS[1], role.graph.BANDS[0]
        ref = replay.ranked[lower][0]
        replay.ranked[upper] = replay.ranked[upper][1:] + (ref,)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.propose(replay)
        aggregate = self.replay.aggregate
        authentic_bytes = role.census.json_bytes(aggregate)
        expected_small = aggregate["prefix27"]["known_scope_independent_candidates_by_width"]
        with patch.object(role, "CAPACITY_PIN", role.digest(authentic_bytes)), \
             patch.object(role, "EXPECTED_CAPACITY", expected_small):
            role.verify_replay(aggregate, authentic_bytes)
            changed = aggregate | {"geometry_rows_rendered_once_shared": -1}
            with self.assertRaisesRegex(ValueError, "whole canonical"):
                role.verify_replay(changed, authentic_bytes)

    def test_owner_publication(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            safe, member = self.propose(issue=True)
            target = root/"sealed"
            safe_sha = role.write_outputs(target, safe, member)
            self.assertEqual(role.digest((target/"reservation.safe.json").read_bytes()), safe_sha)
            self.assertEqual(role.digest((target/"membership.private.json").read_bytes()), safe["membership_sha256"])
            self.assertEqual({file.stat().st_mode & 0o777 for file in target.iterdir()}, {0o600})
            with self.assertRaisesRegex(ValueError, "fresh owner output"):
                role.write_outputs(target, safe, member)
            dry, absent = self.propose(issue=False)
            role.write_outputs(root/"audit-only", dry, absent)
            self.assertEqual([x.name for x in (root/"audit-only").iterdir()], ["reservation.safe.json"])

    def test_actual_public_receipt_envelope_only(self):
        if self.receipt_path is None:
            self.skipTest("optional archived aggregate path was not supplied")
        raw = self.receipt_path.read_bytes()
        parent = role.census.decode_json(raw)
        measured_keys = set(self.replay.aggregate)
        staged = role.Replay({key: parent[key] for key in measured_keys}, {}, {}, {})
        metadata = {Path(row["path"]).name: row for row in parent["additional_train_metadata"]}
        ancestry = {"scope_limits": parent["scope_limits"], "additional_known_history": parent["history_coverage"],
                    "historical_nq": {"roles": dict.fromkeys(parent["old_public_nq_manifest_role_names"])}}
        replayed = role.original_receipt(staged, ancestry, metadata, parent["old_key_commitment_sha256"])
        role.verify_replay(replayed, raw)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--public-receipt", type=Path)
    args, unittest_args = cli.parse_known_args()
    Roles.receipt_path = args.public_receipt
    unittest.main(argv=[Path(__file__).name, *unittest_args])
