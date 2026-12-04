"""Exercise exact new-role replay and selective reads with entirely invented data."""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import hmac
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import materialize_learning_roles as material
from fixture_materialize_fresh_spans import payload as native_payload, synthetic_parquet_row

intake,census,graph = material.intake,material.census,material.graph
KEY = b"g"*32
PROTOCOL = "c"*64
REGISTRATION_PIN = "d"*64


def fixture_words(identity):
    value = native_payload(identity)
    value["geometry"]["question_first_prompt_token"] = 26
    value["target"] = [501+identity%11,503,504]
    value["target_sha256"] = material.prefix.geometry.ids_sha(value["target"])
    return value


def generated_seal():
    registry = tuple({"path":f"default/train-{i:05d}-of-00287.parquet","bytes":500+i,"sha256":"a"*64}
                     for i in range(45))
    valid = [Path(row["path"]).name for row in registry[27:]]
    prefix = material.prefix
    safe = {"study":intake.STUDY,"protocol_sha256":intake.PROTOCOL,"implementation_sha256":material.INTAKE_PIN,
            "publisher_registry_sha256":prefix.AUTHORITY,"original_source_seal_sha256":prefix.OLD_SEAL,
            "prefix27_capacity_sha256":intake.prior.CAPACITY_PIN,"history_ledger_sha256":prefix.LEDGER,
            "prefix27_reservation_sha256":"5"*64,"prefix27_membership_sha256":"6"*64,
            "tokenizer_sha256":census.TOKENIZER_PIN,"tokenizer_config_sha256":census.TOKENIZER_CONFIG_PIN,
            "intake_key_sha256":sha256(intake.KEY_DOMAIN+KEY).hexdigest(),
            "expanded_source_roster_sha256":material.digest(list(registry)),
            "prefix":45,"new_member_first_rank":28,"new_member_last_rank":45,
            "compressed_bytes":intake.acquired.TOTAL_BYTES,"new_member_compressed_bytes":intake.acquired.NEW_BYTES,
            "overlap_scope":intake.prior.SCOPE,"predecessor_held_membership_changed":False,
            "prefix27_role_pointers_resolved":96,"original_role_pointers_resolved":112,
            "all_45_graph_rows_projected_before_geometry":True,"predecessor_graph_exact":True,
            "source_capacity_passed":True,"membership_issued":True,"sealed_by_role_and_width":material.ROLE_COUNTS,
            "required_components_by_width":dict.fromkeys(graph.BANDS,intake.MINIMUM),**intake.FLAGS}
    source, pointers = {}, {}
    for i,(role,count) in enumerate(intake.ROLE_COUNTS.items()):
        rows = []
        for j,band in enumerate(graph.BANDS):
            for k in range(count):
                ordinal = 1+k
                member = valid[2*i+j]
                identity = 1+i*18+k if j == 0 else 101+i*18+k
                raw = source[member,ordinal] = {"example_id":identity}
                candidate = census.capture_geometry(fixture_words(identity),raw,member,ordinal)
                assert candidate.band == band
                rows.append({"case_hmac":hmac.digest(KEY,intake.CASE_DOMAIN+str(identity).encode("ascii"),"sha256").hex(),
                             "component_hmac":hmac.digest(KEY,intake.COMPONENT_DOMAIN+str(identity).encode("ascii"),"sha256").hex(),
                             "band":band,"source_member":member,"line_ordinal":ordinal,"geometry_sha256":candidate.pitch})
        pointers[role] = {"study":intake.POINTER_STUDY, **{name:safe[name] for name in material.LINEAGE},
                          "role":role,"prefix":45,"rows":rows}
    safe["membership_sha256_by_role"] = {role:material.digest(value) for role,value in pointers.items()}
    safe_pin = material.digest(safe)
    registration = {"study":material.REGISTRATION,"protocol_sha256":PROTOCOL,"source_seal_sha256":safe_pin,
                    "source_roster_sha256":safe["expanded_source_roster_sha256"],"intake_implementation_sha256":material.INTAKE_PIN,
                    "membership_sha256_by_role":safe["membership_sha256_by_role"],"role_counts_by_width":material.ROLE_COUNTS,
                    "authorize_training_labels_for":["basis","optimizer"],
                    "development_orientation_owner_only":True,"model_execution_authorized":False,"scoring_authorized":False}
    return registry,safe,registration,pointers,source


class RoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry,cls.safe,cls.registration,cls.pointers,cls.raw = generated_seal()
        cls.safe_pin = material.digest(cls.safe)
        cls.appended = material.admit_source(cls.registry,cls.safe,cls.safe_pin,KEY)
        cls.approved = material.admit_pointers(cls.pointers,cls.safe,cls.appended)
        cls.lineage = {"protocol_sha256":PROTOCOL,"registration_sha256":REGISTRATION_PIN,"source_seal_sha256":cls.safe_pin,
                       "source_roster_sha256":cls.safe["expanded_source_roster_sha256"]}

    def materialize(self, *, render=None, reader=None):
        chosen_read = reader if reader is not None else lambda member,ids: {i:self.raw[member,i] for i in reversed(ids)}
        chosen_render = render if render is not None else lambda raw: ("eligible",fixture_words(raw["example_id"]))
        return material.materialize(self.approved,source_reader=chosen_read,render=chosen_render,
                                    key=KEY,lineage=self.lineage,safe=self.safe)

    def test_distinct_roles_exact_world_ranges_and_no_dev_answers(self):
        addresses = []

        def record(member,ordinals):
            addresses.extend((member,i) for i in ordinals)
            return {i:self.raw[member,i] for i in reversed(ordinals)}

        files,safe = self.materialize(reader=record)
        self.assertEqual(Counter(addresses),Counter(list(self.raw)))
        self.assertEqual(safe["materialized_cases"],64)
        expected_roles = {"basis":16,"optimizer":32,"development":16}
        self.assertEqual({role:lens["cases"] for role,lens in safe["materialized_by_role"].items()},expected_roles)
        self.assertEqual(safe["max_native_input_length"],4102)
        self.assertFalse(safe["predecessor_source_or_membership_opened"])
        for role in ("basis","optimizer","development"):
            path = role + ("/worker" if role == "development" else "")
            tokens,ranges = [files[f"{path}/{name}.private.json"] for name in ("tokens","ranges")]
            self.assertEqual(ranges["wire_sha256"],material.digest(tokens))
            for i,(pointer,tape,position) in enumerate(zip(self.approved[role],tokens["rows"],ranges["rows"],strict=True)):
                raw = self.raw[pointer["source_member"],pointer["line_ordinal"]]
                sample = fixture_words(raw["example_id"])
                self.assertEqual(tape["id"],position["id"])
                self.assertNotEqual(tape["id"],pointer["case_hmac"])
                self.assertEqual(tape["width_band"],pointer["band"])
                self.assertEqual(position["receiver"],sample["receiver"])
                if role == "development":
                    labels = files["development/owner/orientation.private.json"]["rows"][i]
                    self.assertEqual(tape["id"],labels["id"])
                    self.assertNotIn("target",tape)
                    self.assertNotIn("spans",tape)
                    self.assertNotIn("view_roles",tape)
                    self.assertEqual(sample["target"],labels["target"])
                    views = dict(zip(labels["view_roles"],tape["views"],strict=True))
                    banks = dict(zip(labels["span_roles"],position["spans"],strict=True))
                else:
                    self.assertEqual(sample["target"],tape["target"])
                    views,banks = tape["views"],position["spans"]
                self.assertEqual(views,{k:sample["views"][name] for k,name in material.SHORT_NAMES.items()})
                native = material.legacy.represented_span_geometry(sample)
                self.assertEqual(banks,{k:native[name] for k,name in material.BANKS.items()})
        with TemporaryDirectory() as root:
            result = Path(root)/"released"
            receipt = material.publish(result,files,safe)
            self.assertEqual(receipt,material.digest(safe))
            self.assertEqual({str(path.relative_to(result)) for path in result.rglob("*.json")},
                             set(files)|{"materialization.safe.json"})
            self.assertTrue(all(path.stat().st_mode & 0o777 == 0o600 for path in result.rglob("*.json")))

    def test_unregistered_scope_role_pointer_drift_and_old_ordinal_stop(self):
        material.admit_registration(self.registration,self.safe,protocol_sha256=PROTOCOL,
                                    source_seal_sha256=self.safe_pin)
        bad_registration = self.registration | {"authorize_training_labels_for":["basis","optimizer","development"]}
        with self.assertRaisesRegex(ValueError,"different source, role or purpose"):
            material.admit_registration(bad_registration,self.safe,protocol_sha256=PROTOCOL,
                                        source_seal_sha256=self.safe_pin)
        with self.assertRaisesRegex(ValueError,"source intake scope"):
            material.admit_source(self.registry,self.safe,self.safe_pin,b"x"*32)
        drift = deepcopy(self.pointers)
        drift["optimizer"]["rows"][0]["source_member"] = Path(self.registry[0]["path"]).name
        with self.assertRaisesRegex(ValueError,"pointer commitment"):
            material.admit_pointers(drift,self.safe,self.appended)
        spoof = self.safe | {"membership_sha256_by_role": {role:material.digest(value) for role,value in drift.items()}}
        with self.assertRaisesRegex(ValueError,"outside the fixed appended"):
            material.admit_pointers(drift,spoof,self.appended)
        drift["optimizer"]["rows"][0] = deepcopy(self.pointers["basis"]["rows"][0])
        spoof["membership_sha256_by_role"]["optimizer"] = material.digest(drift["optimizer"])
        with self.assertRaisesRegex(ValueError,"share a source ordinal"):
            material.admit_pointers(drift,spoof,self.appended)

    def test_failed_case_hash_recorded_target_and_extra_row(self):
        with self.assertRaisesRegex(ValueError,"case HMAC"):
            self.materialize(reader=lambda _,ids: {i:{"example_id":4000+i} for i in ids})
        with self.assertRaisesRegex(ValueError,"other ordinals"):
            self.materialize(reader=lambda _,ids: {**{i:{"example_id":4000+i} for i in ids},-1:{"example_id":5}})

        def drift(raw):
            edited = fixture_words(raw["example_id"])
            edited["target"][0] += 10
            edited["target_sha256"] = material.prefix.geometry.ids_sha(edited["target"])
            return "eligible",edited

        with self.assertRaisesRegex(ValueError,"geometry did not reproduce"):
            self.materialize(render=drift)

    def test_real_selective_footer_and_shard_bytes_with_invented_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            name = "train-00300-of-00287.parquet"
            path = root/name
            pq.write_table(pa.Table.from_pylist([synthetic_parquet_row(i) for i in range(1,10)]),
                           path,row_group_size=3)
            path.chmod(0o600)
            content = path.read_bytes()
            admitted = {name:{"path":f"default/{name}","bytes":len(content),"sha256":sha256(content).hexdigest()}}
            selective = material.selected_authenticated_reader(root,admitted,stack)
            self.assertEqual({i:row["example_id"] for i,row in selective(name,(8,2)).items()},
                             {2:2,8:8})
            with self.assertRaisesRegex(ValueError,"outside this materialization"):
                selective("train-00001-of-00287.parquet",(1,))
            with self.assertRaisesRegex(ValueError,"outside the authenticated member"):
                selective(name,(10,))


if __name__ == "__main__":
    unittest.main()
