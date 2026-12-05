"""Generated role eligibility, disk separation and true same-donor checks."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import hmac
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fixture_learning_roles import fixture_words
import materialize_nuisance_role as n


KEY=b"r"*32
PROTOCOL="b"*64
KEY_PIN=sha256(n.intake.KEY_DOMAIN+KEY).hexdigest()


def fixture():
    source_registry=tuple({"path":f"default/train-{index:05d}-of-00287.parquet","bytes":10+index,"sha256":"e"*64}
                          for index in range(45))
    members=[Path(item["path"]).name for item in source_registry[27:]]
    safe={"study":n.intake.STUDY,"protocol_sha256":n.intake.PROTOCOL,"implementation_sha256":n.SOURCE_CODE,
          "publisher_registry_sha256":n.prefix.AUTHORITY,"prefix45_source_roster_sha256":n.digest(list(source_registry)),
          "prefix45_intake_sha256":n.intake.SOURCE45,"prefix45_intake_implementation_sha256":n.previous.INTAKE_PIN,
          "prefix27_reservation_sha256":n.intake.RECORD27,"prefix27_membership_sha256":n.intake.POINTER27,
          "prior_original_seal_sha256":n.prefix.OLD_SEAL,"history_ledger_sha256":n.prefix.LEDGER,
          "tokenizer_sha256":n.census.TOKENIZER_PIN,"tokenizer_config_sha256":n.census.TOKENIZER_CONFIG_PIN,
          "fresh_key_sha256":KEY_PIN,"prefix":45,"new_member_first_rank":28,"new_member_last_rank":45,
          "protected_explicit_components":272,"older_protected_explicit_components":208,
          "prefix27_confirmation_components_protected":96,"prefix45_current_components_protected":64,
          "explicit_component_partition_changed":False,"prefix24_prefix27_prefix45_replayed":True,
          "eligible_unused_components_by_width":n.intake.REMAINDER,"expected_unused_components_by_width":n.intake.REMAINDER,
          "exact_unused_capacity_replayed":True,"membership_issued":True,"sealed_counts_by_role_and_width":n.ROLE_COUNTS,
          "previous_basis_reference":n.intake.BASIS_REFERENCE,**n.intake.intake.FLAGS,**n.CLOSURE}
    payloads,raw={},{}
    for i,(role,count) in enumerate(n.intake.COUNTS.items()):
        pointers=[]
        for j,band in enumerate(n.graph.BANDS):
            member=members[2*i+j]
            for ordinal in range(1,count+1):
                identity=j*100+i*15+ordinal
                raw[member,ordinal]={"example_id":identity}
                words=fixture_words(identity)
                case=n.census.capture_geometry(words,raw[member,ordinal],member,ordinal)
                require_band=case.band
                assert require_band==band
                pointers.append({"case_hmac":hmac.digest(KEY,n.intake.CASE_DOMAIN+str(identity).encode(),"sha256").hex(),
                                 "component_hmac":hmac.digest(KEY,n.intake.COMPONENT_DOMAIN+str(identity).encode(),"sha256").hex(),
                                 "band":band,"source_member":member,"line_ordinal":ordinal,"geometry_sha256":case.pitch})
        payloads[role]={"study":n.intake.ROLE_STUDY,"role":role,"prefix":45,
                        **{name:safe[name] for name in n.LINEAGE},"rows":pointers}
    safe["memberships_sha256"]={role:n.digest(payload) for role,payload in payloads.items()}
    return source_registry,safe,payloads,raw


class Materializer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry,cls.safe,cls.payloads,cls.raw=fixture()
        cls.safe_pin=n.digest(cls.safe)
        with patch.object(n,"FRESH_KEY_SHA",KEY_PIN), patch.object(n.intake,"CURRENT_SOURCE_ROSTER",cls.safe["prefix45_source_roster_sha256"]):
            cls.appended=n.admit_source(cls.safe,cls.safe_pin,cls.registry,KEY)

    def realize(self,role,*,renderer=None):
        pointers=n.admit_role(self.payloads[role],self.safe,role,self.appended)
        exact=n.registration_for(self.safe,role,protocol_sha256=PROTOCOL,safe_sha256=self.safe_pin)
        read=[]
        def select(member,ordinals):
            read.extend((member,ordinal) for ordinal in ordinals)
            return {i:self.raw[member,i] for i in reversed(ordinals)}
        output,safe=n.materialize(pointers,source_reader=select,key=KEY,lineage=exact,
                                  render=renderer if renderer else lambda item: ("eligible",fixture_words(item["example_id"])))
        return pointers,read,output,safe

    def test_exact_each_role_separate_geometry_and_label_files(self):
        selected=set()
        for role,required in (("engineering",8),("evaluation",24)):
            pointers,read,files,safe=self.realize(role)
            self.assertEqual(len(read),required)
            self.assertEqual(set(read),{(p["source_member"],p["line_ordinal"]) for p in pointers})
            self.assertFalse(selected.intersection(read))
            selected.update(read)
            self.assertEqual(safe["exact_source_case_and_geometry_replayed"],required)
            self.assertEqual(safe["exact_native_donor_ranges_replayed"],required)
            self.assertEqual(safe["max_native_input_length"],4102)
            self.assertFalse(safe["target_labels_in_worker_wire"])
            tokens,ranges,orientation=(files[name] for name in ("worker/tokens.private.json","worker/ranges.private.json",
                                                              "owner/orientation.private.json"))
            self.assertEqual(ranges["wire_sha256"],n.digest(tokens))
            self.assertEqual(orientation["ranges_sha256"],n.digest(ranges))
            observed_order=set()
            for pointer,tape,positions,labels in zip(pointers,tokens["rows"],ranges["rows"],orientation["rows"],strict=True):
                row=self.raw[pointer["source_member"],pointer["line_ordinal"]]
                source=fixture_words(row["example_id"])
                old_ranges=n.previous.legacy.represented_span_geometry(source)
                self.assertEqual(tape["id"],positions["id"])
                self.assertEqual(positions["id"],labels["id"])
                self.assertNotEqual(tape["id"],pointer["case_hmac"])
                self.assertNotIn("target",tape)
                self.assertNotIn("target_sha256",positions)
                views=dict(zip(labels["view_roles"],tape["views"],strict=True))
                spans=dict(zip(labels["span_roles"],positions["spans"],strict=True))
                self.assertEqual(views,{k:source["views"][name] for k,name in n.previous.SHORT_NAMES.items()})
                self.assertEqual(spans,{k:old_ranges[name] for k,name in n.previous.BANKS.items()})
                self.assertEqual(source["target"],labels["target"])
                self.assertEqual(sorted(positions["spans"]),positions["spans"])
                observed_order.add(tuple(labels["view_roles"]))
            self.assertGreater(len(observed_order),1)
            with TemporaryDirectory() as directory:
                root=Path(directory)/role
                result=n.write(root,files,safe)
                self.assertEqual(result,n.digest(safe))
                self.assertEqual({str(path.relative_to(root)) for path in root.rglob("*.json")},
                                 set(files)|{"materialization.safe.json"})
                self.assertTrue(all(path.stat().st_mode & 0o777==0o600 for path in root.rglob("*.json")))

    def test_cross_role_old_rank_bad_key_and_source_gate_stop(self):
        with self.assertRaisesRegex(ValueError,"selected exact source role"):
            n.admit_role(self.payloads["engineering"],self.safe,"evaluation",self.appended)
        with self.assertRaisesRegex(ValueError,"distinct materialization"):
            n.registration_for(self.safe,"evaluation",protocol_sha256=n.intake.PROTOCOL,safe_sha256=self.safe_pin)
        changed=deepcopy(self.payloads["evaluation"])
        changed["rows"][0]["source_member"]=Path(self.registry[0]["path"]).name
        altered=deepcopy(self.safe)
        altered["memberships_sha256"]["evaluation"]=n.digest(changed)
        with self.assertRaisesRegex(ValueError,"outside appended"):
            n.admit_role(changed,altered,"evaluation",self.appended)
        with patch.object(n,"FRESH_KEY_SHA",KEY_PIN), patch.object(n.intake,"CURRENT_SOURCE_ROSTER",self.safe["prefix45_source_roster_sha256"]):
            with self.assertRaisesRegex(ValueError,"scope, roles, key"):
                n.admit_source(self.safe,self.safe_pin,self.registry,b"x"*32)
            trap=self.safe|{"exact_unused_capacity_replayed":False}
            with self.assertRaisesRegex(ValueError,"scope, roles, key"):
                n.admit_source(trap,n.digest(trap),self.registry,KEY)

    def test_exact_answer_and_case_hmac_prevent_drift(self):
        def drift(row):
            changed=fixture_words(row["example_id"])
            changed["target"][0]+=42
            changed["target_sha256"]=n.prefix.geometry.ids_sha(changed["target"])
            return "eligible",changed
        with self.assertRaisesRegex(ValueError,"native geometry, target"):
            self.realize("engineering",renderer=drift)
        rows=n.admit_role(self.payloads["engineering"],self.safe,"engineering",self.appended)
        bindings=n.registration_for(self.safe,"engineering",protocol_sha256=PROTOCOL,safe_sha256=self.safe_pin)
        with self.assertRaisesRegex(ValueError,"source case HMAC"):
            n.materialize(rows,source_reader=lambda _,ordinals:{i:{"example_id":8000+i} for i in ordinals},
                          render=lambda row:("eligible",fixture_words(row["example_id"])),key=KEY,lineage=bindings)


if __name__=="__main__":
    unittest.main()
