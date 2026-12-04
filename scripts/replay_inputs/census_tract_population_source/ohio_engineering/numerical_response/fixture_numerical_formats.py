"""Generated-only exact Llama format and owner-exclusion fixtures."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType
import json
from unittest.mock import patch
from unittest import TestCase, main
import json

from llama_tokenizer_canary import invented_counties
import numerical_formats as n
from ohio_projection import Tract
import ohio_roles as original


OLD_KEY, NEW_KEY = b'o'*32,b'n'*32
QUOTAS = (1,1,1,1)


def older_rows(rows):
    shifted = []
    for tract in rows:
        county = f"{int(tract.county)-4:05d}"
        code = county+tract.code[5:]
        shifted.append(Tract(county,code,"1400000US"+code,tract.logrecno,tract.population,tract.population))
    return tuple(shifted)


class FormatsTest(TestCase):
    def setUp(self):
        self.codec = n.NumericalCodec(self.model_root)
        self.rows = tuple(row for county in invented_counties() for row in county)
        self.old_rows = older_rows(self.rows)
        former = original.select_ohio(self.old_rows,owner_key=OLD_KEY,codec=self.codec,candidate_limit=1,
                                     max_tokens=160,quotas=QUOTAS)
        self.old_orientation = original.role_payload(former,OLD_KEY,self.codec.option_ids)[2]
        self.excluded = n.enrolled_counties(self.old_orientation,count=4)
        self.old_key_sha = sha256(OLD_KEY).hexdigest()

    def choose(self, key=NEW_KEY, reservations=None):
        return n.nominate_fresh(self.rows+self.old_rows,old_counties=self.excluded if reservations is None else reservations,
                                old_key_sha256=self.old_key_sha,fresh_key=key,codec=self.codec,
                                quotas=QUOTAS,enforce_old_count=4)

    def test_same_roles_same_menus_and_token_geometry(self):
        selected = self.choose()
        self.assertTrue(selected.audit["source_passed"])
        self.assertFalse(self.excluded & {entry.candidate.county for _, entry in selected.assigned})
        wire, owner, safe = n.assemble_formats(selected,NEW_KEY,self.codec)
        self.assertTrue(safe["prefill_available"])
        self.assertEqual(safe["views_per_format"],144)
        self.assertEqual(len(owner["source_families"]),4)
        self.assertEqual([row["id"] for row in wire["rows"]],[row["id"] for row in owner["rows"]])
        for worker, key in zip(wire["rows"],owner["rows"],strict=True):
            self.assertEqual(set(worker),{"id",n.ABC,n.PREFILL,n.DIRECT})
            self.assertEqual(worker[n.PREFILL],worker[n.ABC]+n.PREFILL_WORDS)
            self.assertEqual(len(worker[n.ABC]),len(worker[n.DIRECT]))
            original_text, direct_text = (self.codec.user_text(worker[arm]) for arm in (n.ABC,n.DIRECT))
            self.assertEqual(original_text[len(n.ORIGINAL_INSTRUCTION):],direct_text[len(n.DIRECT_INSTRUCTION):])
            values = original.independent_read(original_text)[2]
            expected = values[self.codec.option_ids.index(key["answer_token_id"])]
            self.assertEqual(key["numeric_population"],expected)
            self.assertEqual(key["prefill_abc_token_id"],n.PREFILL_OPTIONS[self.codec.option_ids.index(key["answer_token_id"])])
        first = wire["rows"][0]
        text = self.codec.wrap(self.codec.user_text(first[n.ABC]))+n.PREFILL_LITERAL
        self.assertTrue(all(tuple(self.codec.raw(text+letter).ids)[:len(first[n.PREFILL])] != first[n.PREFILL]
                            for letter in "ABC"))

    def test_optional_prefill_fails_closed_as_full_arm(self):
        selected = self.choose()
        prefix = self.codec.prefill
        count = 0

        def missing_one(codec, body, encoded):
            nonlocal count
            count += 1
            if count == 1:
                raise n.PrefillUnavailable("generated_test_only")
            return prefix(body,encoded)

        with patch.object(self.codec,"prefill",MethodType(missing_one,self.codec)):
            wire,owner,safe = n.assemble_formats(selected,NEW_KEY,self.codec)
        self.assertEqual(safe["unavailable_prefill_views"],1)
        self.assertFalse(safe["prefill_available"])
        self.assertTrue(all(n.PREFILL not in row for row in wire["rows"]))
        self.assertTrue(all("prefill_abc_token_id" not in row for row in owner["rows"]))
        self.assertEqual(len(wire["rows"]),144)

    def test_prior_enrollment_and_key_custody(self):
        broken = deepcopy(self.old_orientation)
        broken["rows"].pop()
        with self.assertRaisesRegex(ValueError,"complete source roster"):
            n.enrolled_counties(broken,count=4)
        with self.assertRaisesRegex(ValueError,"independent key"):
            self.choose(key=OLD_KEY)
        with self.assertRaisesRegex(ValueError,"full old county reservation"):
            self.choose(reservations=())
        self.assertFalse(self.excluded.intersection({x.county for x in self.rows}))

    def test_old_owner_role_digest_and_complete_reservation(self):
        source = self.old_orientation["source_families"][0]
        family_ids, counties, source_rows, views = set(), set(), [], []
        for position in range(24):
            county = f"39{901+position:03d}"
            handle = f"{position+100:064x}"
            family_ids.add(handle)
            counties.add(county)

            def same_shape(old_row):
                code = county+old_row["code"][5:]
                return old_row | {"county":county,"code":code,"geoid":"1400000US"+code}

            source_rows.append(source | {"family":handle,"county":county,"position":position//6,
                "carrier_rows":[same_shape(row) for row in source["carrier_rows"]],"foil_row":same_shape(source["foil_row"])})
            views.extend({"family":handle} for _ in range(36))
        orientation = {"study":original.STUDY,"rows":views,"source_families":source_rows}
        self.assertEqual(len(family_ids),24)

        def seal(path,value):
            raw = json.dumps(value).encode()
            path.write_bytes(raw)
            path.chmod(0o600)
            return sha256(raw).hexdigest()

        with TemporaryDirectory() as temp:
            root = Path(temp)
            labels, issue, grade = root/"fake.owner.json", root/"fake.issue.json", root/"fake.grade.json"
            owner_sha = seal(labels,orientation)
            issue_sha = seal(issue,{"protocol_sha256":n.PRIOR_PROTOCOL_SHA256,"geometry_pass":True,
                "geometry":{"selected_families":24,"owner_key_sha256":self.old_key_sha},
                "artifacts":{"owner_label_sha256":owner_sha}})
            grade_sha = seal(grade,{"role_protocol_sha256":n.PRIOR_PROTOCOL_SHA256,"source_issuance_sha256":issue_sha,
                                    "technical_checks_passed":True,"texas_role_opened":False})
            with patch.multiple(n,PRIOR_ISSUANCE_SHA256=issue_sha,PRIOR_GRADE_SHA256=grade_sha,PRIOR_OWNER_SHA256=owner_sha):
                self.assertEqual(n.admit_prior_reservations(issue,grade,labels),(frozenset(counties),self.old_key_sha))
                labels.write_bytes(labels.read_bytes()+b" ")
                with self.assertRaisesRegex(ValueError,"signed_source_json_drift"):
                    n.admit_prior_reservations(issue,grade,labels)

    def test_complete_native_integer_only(self):
        for text,value in (("1",1),("1357",1357),("401822019",401822019)):
            tail = tuple(self.codec.raw(text).ids)
            for terminal in n.STOP_TOKENS:
                self.assertEqual(n.canonical_decimal(tail+(terminal,), self.codec),(value,"exact_integer_reply"))
        for text in ("Answer: 1357"," 1357","1357 ","1357\n","1357 persons","1,357","01357","+1357",
                     "1357.0","١٣٥٧","１３５７","0","1234567890","1357 9812"):
            with self.subTest(text=text):
                tail = tuple(self.codec.raw(text).ids)
                self.assertIsNone(n.canonical_decimal(tail+(n.STOP_TOKENS[0],),self.codec)[0])
        correct_prefix = tuple(self.codec.raw("1357").ids)
        self.assertEqual(n.canonical_decimal(correct_prefix,self.codec),(None,"missing_native_terminal"))
        self.assertEqual(n.canonical_decimal(correct_prefix+(n.STOP_TOKENS[0],19,n.STOP_TOKENS[1]),self.codec),
                         (None,"token_after_terminal"))
        self.assertEqual(n.canonical_decimal((128000,)+correct_prefix+(n.STOP_TOKENS[0],),self.codec),
                         (None,"reserved_token_inside_reply"))
        individually = tuple(self.codec.raw(digit).ids[0] for digit in "123456789")
        self.assertEqual(len(individually),9)
        self.assertEqual(n.canonical_decimal(individually+(n.STOP_TOKENS[0],),self.codec),(123456789,"exact_integer_reply"))
        self.assertEqual(n.canonical_decimal(individually+(21,),self.codec),(None,"missing_native_terminal"))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--model-root",required=True,type=Path)
    FormatsTest.model_root = cli.parse_args().model_root
    main(argv=["fixture_numerical_formats.py"])
