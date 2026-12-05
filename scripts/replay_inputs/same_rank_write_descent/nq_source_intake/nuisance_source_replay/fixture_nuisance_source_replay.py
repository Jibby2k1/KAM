"""Invented full source-graph replay, exact exclusions, and quota-only release."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fixture_prefix27_capacity import InventedShard,invented_row,old_fixture,render
import nuisance_source_replay as fresh


intake,prefix,graph,prior,census=fresh.intake,fresh.prefix,fresh.graph,fresh.prior,fresh.census
KEY27,KEY45,FRESH_KEY=b"A"*32,b"B"*32,b"C"*32


def fixture():
    old,safe24,old_ptrs,key24,pin24,known=old_fixture()
    # The original generated old fixture intentionally joins two reservations.
    # This fixed replay uses 208 distinct prior families to match the new scope.
    for i,shard in enumerate(old[-3:]):
        shard.records=[invented_row(5000+100*i+j,band=j%2) for j in range(64)]
    measured27=prior.replay_with_inventory(old,safe24,old_ptrs,key24,pin24,known,render)
    _,reserve27=prior.make_role(measured27,KEY27,sha256(prior.KEY_DOMAIN+KEY27).hexdigest(),
                                fresh.intake.PRIOR_PROTOCOL,issue=True)
    old_protected=next(shard.records[reserve27["rows"][0]["line_ordinal"]-1]
                       for shard in old if shard.name==reserve27["rows"][0]["source_member"])
    names=[f"fixture-new-{i:02}.parquet" for i in range(18)]
    added=[InventedShard(name,[]) for name in names]
    sequence=[invented_row(10000+j,band=0) for j in range(84)]
    sequence += [invented_row(20000+j,band=1) for j in range(86)]
    for index,row in enumerate(sequence):
        added[index%18].records.append(row)
    protected_alias=invented_row(99999,title=old_protected["document_title"],band=0)
    added[0].records.append(protected_alias)
    closed27=reserve27["rows"]
    all_shards=old+added

    # Build the earlier owner artifacts from independently frozen generated data.
    # The synthetic new source above has exactly the same prior aggregate widths.
    # Track the representative inventory before building a 64-record intake seal.
    raw_graph=first_graph(all_shards,safe24,old_ptrs,key24,pin24,known,closed27)
    earlier=raw_graph[0]
    ranked,qualified,refs,_=intake.new_intake(added,raw_graph[1],earlier,render)
    lineage=dict.fromkeys(fresh.source_membership.LINEAGE,"a"*64)
    existing_sources,counts=intake.make_roles(ranked,qualified,refs,KEY45,issue=True,lineage=lineage)
    assert counts["eligible_components_by_width"]==fresh.BEFORE
    used=existing_sources["basis"]["rows"][0]
    original=next(shard.records[used["line_ordinal"]-1] for shard in all_shards if shard.name==used["source_member"])
    current_alias=invented_row(99998,title=original["document_title"],band=None)
    added[-1].records.append(current_alias)

    safe45=intake.execute(all_shards,safe24,old_ptrs,key24,pin24,known,measured27.aggregate,closed27,KEY27,render)[3]
    safe45.update(lineage | counts)
    pointers=fresh.source_membership.admit_pointers(existing_sources,safe45,set(names))
    return (all_shards,safe24,old_ptrs,key24,pin24,known,measured27.aggregate,closed27,KEY27,safe45,pointers,KEY45)


def first_graph(shards,original,old_ptrs,key24,pin24,known,closed27):
    projections,first=prefix.first_projection(shards)
    names=[shard.name for shard in shards]
    rows24=[row for name in names[:24] for row in projections[name]]
    rows27=[row for name in names[:27] for row in projections[name]]
    all_rows=[row for name in names for row in projections[name]]
    old_graph=graph.build_components(rows24,known)
    older,_=prefix.reserve_roles(old_graph,original,old_ptrs,key24,pin24)
    graph27=graph.build_components(rows27,known+older)
    refs=intake.resolve_prefix27(graph27,closed27,KEY27,first)
    held=intake.reservations_for(graph27,refs,intake.PRIOR_ROLE)
    return graph.build_components(all_rows,known+older+held),first


class SourceReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs=fixture()
        for shard in cls.inputs[0]:
            shard.passes=0

    def test_exact_graph_and_only_fresh_geometry(self):
        for shard in self.inputs[0]:
            shard.passes=0
        seen = Counter()

        def capture(row):
            seen[row["example_id"]]+=1
            return render(row)

        expanded,audit,closure=fresh.replay_graph(*self.inputs)
        ranks,candidates,refs,rendered=intake.new_intake(self.inputs[0][27:],audit,expanded,capture)
        self.assertEqual([shard.passes for shard in self.inputs[0]],[1]*27+[2]*18)
        self.assertEqual(closure["protected_explicit_components"],272)
        self.assertEqual(closure["prefix27_confirmation_components_protected"],96)
        self.assertEqual(closure["prefix45_current_components_protected"],64)
        self.assertEqual({k:len(v) for k,v in ranks.items()},fresh.REMAINDER)
        self.assertFalse({99998,99999}.intersection(seen))
        self.assertTrue(all(n==1 for n in seen.values()))
        self.assertEqual(rendered["new_rank_rows_rendered"],106)
        roles,summary=fresh.form_roles(ranks,{key:candidates[ref] for key,ref in refs.items()},FRESH_KEY,
                                      issue=True,lineage={"protocol_sha256":fresh.PROTOCOL})
        self.assertTrue(summary["exact_unused_capacity_replayed"])
        self.assertEqual(summary["sealed_counts_by_role_and_width"],
                         {"engineering":{"2k-4k":4,"4k-8k":4},"evaluation":{"2k-4k":12,"4k-8k":12}})
        seen_members=set()
        for role,n in fresh.COUNTS.items():
            rows=roles[role]["rows"]
            self.assertEqual(len(rows),2*n)
            self.assertFalse(seen_members.intersection((row["source_member"],row["line_ordinal"]) for row in rows))
            seen_members.update((row["source_member"],row["line_ordinal"]) for row in rows)
        with TemporaryDirectory() as scratch:
            out=Path(scratch)/"new"
            safe=fresh.publish(out,summary,roles)
            self.assertEqual(sha256((out/"fresh-source.safe.json").read_bytes()).hexdigest(),safe)
            self.assertEqual(set(file.name for file in out.iterdir()),
                             {"engineering.private.json","evaluation.private.json","fresh-source.safe.json"})
            for file in out.iterdir():
                self.assertEqual(file.stat().st_mode & 0o777,0o600)

    def test_pointer_and_graph_changes_fail_closed(self):
        changed=list(self.inputs)
        changed[-2]=deepcopy(changed[-2])
        changed[-2]["optimizer"][0]["component_hmac"]="3"*64
        with self.assertRaisesRegex(ValueError,"failed old case, component"):
            fresh.replay_graph(*changed)
        changed=list(self.inputs)
        changed[-3]=deepcopy(changed[-3])
        changed[-3]["reserved_component_bridges"]["merged_prior_component_pairs"]+=1
        with self.assertRaisesRegex(ValueError,"past 208"):
            fresh.replay_graph(*changed)

    def test_geometry_drift_never_issues_partial_and_key_only_opaques(self):
        expanded,audit,_=fresh.replay_graph(*self.inputs)
        ranks,candidates,refs,_=intake.new_intake(self.inputs[0][27:],audit,expanded,render)
        by_root={root:candidates[ref] for root,ref in refs.items()}
        drift=deepcopy(ranks)
        drift["2k-4k"].pop()
        kwargs={"issue":True,"lineage":{}}
        missing,summary=fresh.form_roles(drift,by_root,FRESH_KEY,**kwargs)
        self.assertFalse(summary["exact_unused_capacity_replayed"])
        self.assertFalse(summary["membership_issued"])
        self.assertEqual(missing,{})
        left,safe=fresh.form_roles(ranks,by_root,FRESH_KEY,**kwargs)
        right,_=fresh.form_roles(ranks,by_root,b"R"*32,**kwargs)
        for role,count in fresh.COUNTS.items():
            self.assertNotEqual(left[role],right[role])
            fixed=lambda role_pointer: [(r["source_member"],r["line_ordinal"]) for r in role_pointer["rows"]]
            self.assertEqual(fixed(left[role]),fixed(right[role]))
            anchors=[]
            first=0 if role=="engineering" else 4
            for band in graph.BANDS:
                anchors.extend((by_root[int(root)].shard,by_root[int(root)].ordinal) for root in ranks[band][first:first+count])
            self.assertEqual(fixed(left[role]),anchors)
        dry,dry_safe=fresh.form_roles(ranks,by_root,FRESH_KEY,issue=False,lineage={})
        self.assertEqual(dry,{})
        self.assertTrue(dry_safe["exact_unused_capacity_replayed"])
        self.assertNotIn(b"case_hmac",census.json_bytes(safe))
        self.assertNotIn(b"line_ordinal",census.json_bytes(safe))


if __name__=="__main__":
    unittest.main()
