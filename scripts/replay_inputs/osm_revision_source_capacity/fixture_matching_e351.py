"""Independent exhaustive matching and full generated custody fixtures."""
from datetime import datetime, timedelta
from functools import lru_cache
from gzip import compress
from itertools import combinations
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import capture_e351 as cap
import matching_e351 as model
import owner_e351 as owner
from fixture_capture_e351 import Endpoint, action, packet, pin_synthetic, spot, stamp, synthetic_archive, xml
from projection_e351 import Observation, SCALE


DUMMY_WINDOW = "A"
DUMMY_SEQ = 4_100_000


def obs(node, version, *, name=None, cls="library", state=DUMMY_SEQ, window=DUMMY_WINDOW,
        changeset=0, lat=SCALE, lon=3*SCALE, action_name="modify", visible=True, ref=None,
        tags=0, nonid=0, reason="", second=None):
    second = version if second is None else second
    row = Observation(node, version, action_name, stamp(datetime(2023,1,1) + timedelta(seconds=second)), changeset,
                      visible, lat, lon, cls, name if name else f"fixture name {node}", ref,
                      f"tags-{tags}", f"nonid-{nonid}", reason)
    return model.Occurrence(window, state, row)


def kind(a, b):
    return model.classify(a, b)


def generated_edge(a, b, hash_key):
    return model.Edge(a, b, hash_key, None, None)


def exhaustive_oracle(edges, n):
    adjacent = [[] for _ in range(n)]
    for e in edges:
        adjacent[e.first].append((e.second, e.key))
        adjacent[e.second].append((e.first, e.key))

    @lru_cache(None)
    def solve(active):
        if not active:
            return ()
        root_bit = active & -active
        root = root_bit.bit_length() - 1
        active ^= root_bit
        candidates = [solve(active)]
        for v, text in adjacent[root]:
            if active >> v & 1:
                picks = tuple(sorted((text, *solve(active ^ (1 << v)))))
                candidates.append(picks)
        return min(candidates, key=lambda result: (-len(result), result))

    return solve((1 << n) - 1)


class Check(TestCase):
    def test_exact_max_and_lex_ties_against_independent_exhaustive_graphs(self):
        classic_triangle = [generated_edge(0, 1, "2"), generated_edge(0, 2, "1"), generated_edge(1, 2, "3")]
        selected, count = model.exact_lex_matching(classic_triangle)
        self.assertEqual((count, [x.key for x in selected]), (1, ["1"]))
        # Greedily taking the first rank would leave cardinality one.
        chain = [generated_edge(0,1,"2"), generated_edge(1,2,"1"), generated_edge(2,3,"3")]
        self.assertEqual([e.key for e in model.exact_lex_matching(chain)[0]], ["2","3"])
        rng = Random(351243)
        for i in range(144):
            n = 2 + i % 9
            threshold = (i % 11 + 1) / 12
            endpoints = list(combinations(range(n), 2))
            rng.shuffle(endpoints)
            result = [generated_edge(a, b, f"{j:02d}") for j, (a, b) in enumerate(endpoints)
                      if rng.random() < threshold]
            expect = exhaustive_oracle(result, n)
            selected, count = model.exact_lex_matching(list(reversed(result)))
            self.assertEqual((tuple(e.key for e in selected), count), (expect, len(expect)))

    def test_pair_boundaries_clock_duplicates_and_changed_precedence(self):
        a = obs(1, 1, lat=100_000)
        def b(**opts):
            return obs(1, opts.pop("version",2), **{"state": DUMMY_SEQ + 1,"lat":100_000, **opts})
        self.assertEqual(kind(a, b(lat=110_000)), "changed")
        self.assertEqual(kind(a, b(lat=110_001)), "changed_outside_coordinate_guard")
        self.assertEqual(kind(a, b(lat=109_999,tags=1)), "changed_coordinates_and_tags")
        self.assertEqual(kind(a, b(tags=1)), "stable_without_nonidentity_change")
        self.assertEqual(kind(a, b(tags=1,nonid=1)), "stable")
        self.assertEqual(kind(a, b(second=1)), "same_second_node_versions")
        self.assertEqual(kind(a, b(state=DUMMY_SEQ)), "same_archive_file")
        self.assertEqual(kind(a, b(version=3)), "skipped_node_versions")
        self.assertEqual(kind(a, b(ref="one")), "changed_class_name_or_ref")
        self.assertEqual(kind(a, b(window="B")), "cross_window_endpoints")
        c = obs(1,3,state=DUMMY_SEQ+2,lat=110_000,tags=1,nonid=1)
        a_copy = model.Occurrence("A", DUMMY_SEQ+1, a.row)
        bad_copy = obs(2,1,lat=110_000,tags=1)
        rows = [a, a_copy, b(tags=1,nonid=1), c, obs(2,1), bad_copy,
                obs(2,2,state=DUMMY_SEQ+1,lat=110_000), obs(2,3,state=DUMMY_SEQ+2,action_name="delete",
                visible=False,reason="not_modify_action"), obs(2,4,state=DUMMY_SEQ+3)]
        candidates, receipt = model.candidates_from_ordered(rows)
        self.assertEqual(receipt["dual_role_nodes_reserved_to_changed"], 1)
        self.assertEqual(receipt["identical_duplicate_occurrences"], 1)
        self.assertEqual(receipt["conflicting_duplicate_versions"], 1)
        self.assertEqual(receipt["visible_reappearances_after_delete"], 1)
        self.assertEqual(candidates[1].selected.node, 1)
        self.assertEqual(candidates[1].selected.role, "changed")
        self.assertEqual(candidates[1].selected.earlier.row.version, 2)
        self.assertIsNone(candidates[2].selected)

    def test_dependency_merging_tile_name_changeset_and_family_window_gate(self):
        w1 = model.Candidate(1, {"A"}, {135}, {("library", "one", 1, 1)}, None)
        w2 = model.Candidate(2, {"A"}, {999}, {("library", "different", 1, 1)}, None)
        w3 = model.Candidate(3, {"B"}, {135}, {("library", "seam", 4, 1439)}, None)
        w4 = model.Candidate(4, {"B"}, set(), {("library", "seam", 5, 0)}, None)
        w5 = model.Candidate(5, {"C"}, set(), {("library", "different", 4, 2)}, None)
        parent, windows = model.families({v.node:v for v in (w1,w2,w3,w4,w5)})
        self.assertEqual(parent, {1:1,2:1,3:1,4:1,5:5})
        self.assertEqual(dict(windows), {1:{"A","B"},5:{"C"}})

    def test_three_families_can_form_odd_cycle_with_role_overlap(self):
        # Each family has different underlying nodes for the two scientific roles.
        source = []
        for group in range(3):
            local = (1+group)*SCALE
            cs = group+1
            first = (group+1)*10
            source.extend((
                obs(first,1,lat=local,changeset=cs),
                obs(first,2,lat=local+10,changeset=cs,state=DUMMY_SEQ+1),
                obs(first+1,1,lat=local,changeset=cs),
                obs(first+1,2,lat=local,changeset=cs,tags=1,nonid=1,state=DUMMY_SEQ+2),
            ))
        ds, _ = model.candidates_from_ordered(source)
        roots, windows = model.families(ds)
        edges, _ = model.edge_roster(ds,roots,windows)
        restrained, best = model.exact_lex_matching(edges)
        self.assertEqual((len(windows),len(edges),best),(3,3,1))
        members = [cap.Member("A","commissioning",DUMMY_SEQ+j,"2025-01-01T00:00:00Z","mock",1) for j in range(3)]
        model.verify_matches(restrained, edges, roots, windows, members, best)
        with self.assertRaisesRegex(model.MatchStop,"independent_matching_witness_invalid"):
            model.verify_matches(edges[:2], edges, roots, windows, members, 2)

    def owner_fixture(self, directory, active, *, broken=False, drop_witness=False):
        gz_list = []
        for i, (name, _, low, high) in enumerate(cap.EXPECTED_WINDOWS):
            for j in range(low, high+1):
                stage = j-low
                units = []
                if name in active and stage in (0,1):
                    for slot in range(4):
                        node = 1000*i + slot + 1
                        when = stamp(datetime(2023, 4, 1, 0, 0, second=stage+1))
                        base = i*15+slot+1
                        changed_feature = slot < 2
                        coordinate = str(base) + (".0001" if changed_feature and stage else ".0000")
                        side = '<tag k="walk-in" v="yes"/>' if not changed_feature and stage else ""
                        units.append(spot(node=node, version=stage+1, name=f"Fixture {node}", lat=coordinate,
                                          lon="0.0000", inner=side, when=when)
                                     .replace(b'changeset="22"', f'changeset="{node}"'.encode()))
                gz_list.append(compress(xml(action("modify", b"".join(units))),mtime=0))
        args = pin_synthetic(*synthetic_archive(None,sizes=[len(gz) for gz in gz_list]))
        scope = cap.authenticate(*args, cap.AUTH)
        responses = [packet(gz) for gz in gz_list]
        if broken:
            responses[-1] = packet(gz_list[-1],status=403)
        simulated = Endpoint(responses)
        def make(lock,bound):
            return cap.DirectCapture(lock,bound,connection=simulated.connect,now=simulated.now,pause=simulated.sleep)
        if drop_witness:
            original = owner.write_private
            def fail_late(path,doc):
                if path.name == "qualified-matches.owner-only.json":
                    raise OSError("generated write failure")
                return original(path,doc)
            with patch.object(owner,"write_private",fail_late):
                return owner.collect_and_grade(directory,args[0],scope,factory=make)
        return owner.collect_and_grade(directory,args[0],scope,factory=make)

    def test_end_to_end_mock_positive_and_count_only_negative(self):
        with TemporaryDirectory() as folder:
            home = Path(folder)
            good_dir = home/"source_positive"
            good, receipt_pin = self.owner_fixture(good_dir, {"A","B","C"})
            self.assertEqual(good["status"],"source_eligible")
            self.assertEqual(good["matching"]["matched_pairs_by_window"], {"A":2,"B":2,"C":2,"D":0})
            self.assertEqual(good["matching"]["exact_maximum_disjoint_changed_stable_matches"],6)
            self.assertTrue(good["source_gate_passed"])
            self.assertEqual(cap.digest((good_dir/"aggregate.safe.json").read_bytes()),receipt_pin)
            self.assertNotIn("Fixture ",json.dumps(good))
            self.assertNotIn("2023-04",json.dumps(good))
            self.assertEqual(set(p.name for p in good_dir.iterdir()),
                {"aggregate.safe.json","objects.owner-only.json","qualified-matches.owner-only.json"})
            self.assertEqual((good_dir.stat().st_mode & 0o777),0o700)
            witness = good_dir/"qualified-matches.owner-only.json"
            self.assertEqual((witness.stat().st_mode & 0o777),0o600)
            self.assertEqual(len(json.loads(witness.read_bytes())["source_match_witness"]),6)

            negdir = home/"source_none"
            negative, _ = self.owner_fixture(negdir, {"A","B"})
            self.assertEqual(negative["status"],"source_capacity_stop")
            self.assertTrue(negative["body_capture_complete"])
            self.assertFalse(negative["source_gate_passed"])
            self.assertEqual(set(p.name for p in negdir.iterdir()),{"aggregate.safe.json","objects.owner-only.json"})

    def test_end_to_end_scope_stops_leave_no_partial_witness_or_object_list(self):
        with TemporaryDirectory() as folder:
            home = Path(folder)
            incomplete = home/"source_incomplete"
            no, _ = self.owner_fixture(incomplete, {"A","B","C"}, broken=True)
            self.assertEqual(no["status"],"capture_hard_stop")
            self.assertFalse(no["body_capture_complete"])
            self.assertFalse(no["source_gate_passed"])
            self.assertEqual(set(p.name for p in incomplete.iterdir()),{"aggregate.safe.json"})
            self.assertEqual(no["wire_and_object_census"]["verified_diff_objects"],63)
            not_committed = home/"cannot_write_owner_witness"
            result, _ = self.owner_fixture(not_committed, {"A","B","C"}, drop_witness=True)
            self.assertFalse(result["source_gate_passed"])
            self.assertEqual(result["status"],"capture_hard_stop")


if __name__ == "__main__":
    main(verbosity=2)
