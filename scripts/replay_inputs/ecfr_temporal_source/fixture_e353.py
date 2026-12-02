"""Generated source-boundary checks for the proposed eCFR normalized projection."""
from dataclasses import replace
from datetime import date
from unittest import TestCase, main

from boundary_e353 import (
    Capture, Event, FRAMES, Key, MAX_METADATA_PAGE_BYTES, MAX_SNAPSHOT_BYTES,
    ProjectedPage, Section, changed_and_stable, complete_metadata, iso_day,
    lookup, norm_text, payload_hash, select_issue, typed_shams,
)


DAY = date(2022, 5, 12)
OLD = date(2022, 5, 11)
K1 = Key(34,"668","668.1")
K2 = Key(34,"668","668.2")
K3 = Key(34,"668","668.3")
K4 = Key(34,"668","668.4")
K5 = Key(34,"668","668.5")
TOY_A = payload_hash("source witness A")
TOY_B = payload_hash("source witness B")


def segment(key,heading,body,*,doc=None,subpart="A",other=None):
    para = tuple(norm_text(value) for value in body)
    return Section(key,subpart,norm_text(heading),para,payload_hash([heading,para,other]),doc)


def capture(day,sections):
    return Capture(34,"668",day,255,True,payload_hash(str(day)),tuple(sections))


class SyntheticSupply(TestCase):
    def test_canonical_nfc_text_and_exact_iso_day(self):
        self.assertEqual(norm_text("Cafe\u0301\u00a0\n X"),"Café X")
        self.assertNotEqual(norm_text("Clause A"),norm_text("clause a"))
        self.assertEqual(iso_day("2022-05-12"),DAY)
        for text in ("20220512","2022-05-12T00:00:00Z","2022-02-30"):
            with self.assertRaises(ValueError):
                iso_day(text)

    def test_complete_pages_and_conflicts(self):
        a = Event(K1,DAY,OLD,True,False)
        b = Event(K2,DAY,OLD,False,False)
        conflict = replace(b,removed=True)
        pages = (ProjectedPage(1,400,4,False,(a,b)),ProjectedPage(2,417,4,True,(a,conflict)))
        good, dups, excluded = complete_metadata(pages,(34,"668",2022))
        self.assertEqual((good,dups,excluded),((a,),1,frozenset({(K2,DAY)})))
        for mutation in (replace(pages[1],publisher_total=5),replace(pages[1],page=3),
                         replace(pages[1],proved_complete_final_page=False),
                         replace(pages[1],response_bytes=MAX_METADATA_PAGE_BYTES+1)):
            with self.assertRaises(ValueError):
                complete_metadata((pages[0],mutation),(34,"668",2022))
        with self.assertRaisesRegex(ValueError,"scope_changed"):
            complete_metadata(pages,(34,"668",2020))

    def test_locked_blocks_and_deterministic_date_choice(self):
        self.assertEqual((len(FRAMES["commissioning"]),len(FRAMES["replication"])),(4,6))
        self.assertFalse(set(t for t,_,_ in FRAMES["commissioning"]) &
                         set(t for t,_,_ in FRAMES["replication"]))
        a,b=(Event(K1,OLD,OLD,True,False),Event(K2,DAY,OLD,True,False))
        self.assertEqual(select_issue([b,a]),OLD)
        self.assertEqual(select_issue([a,b,Event(K3,DAY,OLD,True,False)]),DAY)
        self.assertIsNone(select_issue([replace(b,removed=True),replace(a,substantive=False)]))

    def test_complete_capture_and_true_stable_shams(self):
        old_target=segment(K1,"Prior title",("old value",),doc=TOY_A)
        target=segment(K1,"New title",("new value",),doc=TOY_A)
        stable=segment(K2,"Stable",("stable value",),doc=TOY_B)
        fake_stable=segment(K3,"Similar",("stable other",))
        shared_doc=segment(K4,"Similar",("stable other",),doc=TOY_A)
        before=capture(OLD,[old_target,stable,fake_stable,shared_doc])
        after=capture(DAY,[target,stable,replace(fake_stable,complete_payload_sha256=payload_hash("altered")),shared_doc])
        events=(Event(K1, DAY, OLD, True, False,source_document_sha256=TOY_A),)
        changed, controls = changed_and_stable(before,after,DAY,events,frozenset())
        self.assertEqual(changed,{K1:(True,True)})
        self.assertEqual(set(controls),{K2,K4})
        self.assertEqual(typed_shams(target,controls,{TOY_A}),(K2,))
        changed, controls = changed_and_stable(before,after,DAY,events,frozenset({(K1,DAY),(K2,DAY)}))
        self.assertEqual((changed,set(controls)),({}, {K4}))
        for faulty in (replace(after,complete_part=False),replace(after,part="669"),
                       replace(after,returned_bytes=MAX_SNAPSHOT_BYTES+1),replace(after,retained_date=OLD),
                       replace(after,sections=after.sections+(stable,))):
            with self.assertRaises(ValueError):
                changed_and_stable(before,faulty,DAY,events,frozenset())

    def test_two_clock_independence_absence_and_same_day_block(self):
        first=Event(K1,date(2022,5,2),date(2022,4,30),True,False,TOY_A,
                    date(2022,4,30),date(2022,4,27))
        second=Event(K1,DAY,date(2022,5,9),True,False,TOY_B,
                     date(2022,5,9),date(2022,5,4))
        changes=((first,"retained A"),(second,"retained B"))
        self.assertIsNone(lookup(changes,K1,date(2022,5,1)))
        self.assertIsNone(lookup(changes,K5,DAY))
        self.assertEqual(lookup(changes,K1,OLD,date(2022,5,10)),"retained A")
        self.assertEqual(lookup(changes,K1,DAY,date(2022,5,8)),"retained A")
        self.assertEqual(lookup(changes,K1,DAY,date(2022,5,10)),"retained B")
        self.assertEqual(lookup(changes,K1,DAY),"retained B")
        with self.assertRaisesRegex(ValueError,"ambiguous_same_day"):
            lookup(changes+((second,"conflicting section value"),),K1,DAY)
        unknown = replace(second,source_effective=None,source_publication=None)
        with self.assertRaisesRegex(ValueError,"not_source_qualified"):
            lookup(((first,"retained A"),(unknown,"retained B")),K1,DAY,date(2022,5,20))
        with self.assertRaisesRegex(ValueError,"unattributed"):
            replace(second,source_document_sha256=None)


if __name__ == "__main__":
    main(verbosity=2)
