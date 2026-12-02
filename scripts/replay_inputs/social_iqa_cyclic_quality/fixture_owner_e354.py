"""Full generated custody replay using pinned original E350 arithmetic and key code."""
from argparse import ArgumentParser
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
from zipfile import ZipFile

import owner_e354 as m

ROOT = Path(__file__).resolve().parent
ACTUAL = None
DATA = [(0, "mock context one"), (1, "mock context one"), (2, "mock context two"),
        (1, "mock context three"), (1, "mock context three")]
LABELS = [y for y, _ in DATA]
N, G = len(DATA), len(set(c for _, c in DATA))


def pin_name(label):
    return m.digest(label.encode())


def source_fixture(source, nprefix):
    from source_boundary import KEY, PROMPTS, Release, sealed_reader_bundle
    bag = BytesIO()
    questions = [{"context": context, "question": f"Generated question {i}?",
                  "answerA":"one", "answerB":"two", "answerC":"three"} for i, (_,context) in enumerate(DATA)]
    with ZipFile(bag,"w") as f:
        f.writestr(PROMPTS,b"".join(ACTUAL.acquire.enc(q) for q in questions))
        f.writestr(KEY,"".join(f"{code+1}\n" for code in LABELS).encode())
        f.writestr("socialiqa-train-dev/train.jsonl",b"opaque generated training canary")
    raw = bag.getvalue()
    release = Release(len(raw),m.digest(raw),len(DATA))
    prompts, groups, authority = sealed_reader_bundle(raw,release)
    ACTUAL.acquire.seal(source/"original-bundle.owner.zip",raw)
    source_doc = {
        **authority, "status":"official_validation_prompt_source_qualified", "dataset_official_test_opened":False,
        "owner_opaque_archive_bundled_sha256":m.digest(raw),
        "owner_groups_sha256":ACTUAL.acquire.seal(source/"validation-context-groups.owner.json",
                                                   ACTUAL.acquire.enc(list(groups))),
        "generated_fixture_marker":nprefix,
    }
    pin = ACTUAL.acquire.seal(source/"source.safe.json",ACTUAL.acquire.enc(source_doc))
    return raw, release, source_doc, list(groups), [[len(v) for v in p.options] for p in prompts], pin


def format_scores(i, metric, chars, *, tie_mismatch=False):
    fixture = []
    for ordinal, mode, j in metric.coordinates(N):
        row = {"ordinal":ordinal, "mode":mode, "solution":j}
        if mode in metric.CONTINUATION:
            row.update(chars=chars[ordinal][j], target_tokens=1, logprob_sum=-float(j+1))
        else:
            permutation = mode.removeprefix("letter-")
            gold = LABELS[ordinal]
            raw = [4.0 if j == gold else float((j+1)/4) for j in m.local.CANDIDATES]
            shifts = {"012": -1, "021": 2, "102": -4, "120": 5, "201": -1, "210": 1}
            raw = [x + shifts[permutation] + i*2 for x in raw]
            if tie_mismatch and ordinal == 0 and i == 6:
                hard = {p: raw for p in m.local.ALL}
                hard.update(dict(zip(m.local.EVEN,[(-2**55,0,-2),(0,-2**55,-2),(0,-1,-2**57)])))
                hard.update({p: (0,0,0) for p in m.local.ODD})
                raw = hard[permutation]
            row["logits"] = [float(raw[int(j)]) for j in permutation]
        fixture.append(row)
    return fixture


class Audit:
    def read_owner(self,path,cap,expect=None):
        assert path.stat().st_mode & 0o777 == 0o600
        raw = path.read_bytes()
        assert 0 < len(raw) <= cap
        m.require(expect is None or m.digest(raw)==expect,"fixture_exact_owner_seal_changed")
        return raw

    def read_doc(self,path,cap,expect=None):
        raw = self.read_owner(path,cap,expect)
        doc = json.loads(raw)
        assert ACTUAL.acquire.enc(doc) == raw
        return doc,m.digest(raw)

    def private_dir(self,path):
        assert path.stat().st_mode & 0o777 == 0o700


class Case:
    def __init__(self, path, *, tie_mismatch=False):
        self.audit, self.read_counts = Audit(), []
        self.home = path
        self.source = path/"source"
        self.source.mkdir(mode=0o700)
        raw,self.release,self.source_doc,self.groups,self.chars,self.source_pin = source_fixture(self.source,"generated")
        self.scores = [format_scores(i,ACTUAL.metrics,self.chars,tie_mismatch=tie_mismatch) for i in range(7)]
        self.toks = {mode:[[1]*3 for _ in DATA] for mode in ACTUAL.metrics.CONTINUATION}
        self.foundation = {
            "status":m.PARENT_SEALED, "native_rows":N, "fully_matched_readers":7, "validation_key_accessed":False,
            "reader_receipt_sha256":pin_name("reader"), "base_checkpoint_registry_sha256":pin_name("models"),
            "blind_wire_sha256":pin_name("wire"), "readers":[{
                "slot":i, "model_key":f"mock-{i}", "terminal_sha256":pin_name(f"term-{i}"),
                "admission_sha256":pin_name(f"admit-{i}"),"predictions_sha256":pin_name(f"scores-{i}")
            } for i in range(7)],
        }

        def qualify(_):
            return self.audit,self.scores,self.chars,self.toks,self.foundation

        def open_key(archive, commitment):
            assert archive == raw
            self.read_counts.append("key")
            return ACTUAL.score.open_key(archive,commitment,self.release)

        self.parent = SimpleNamespace(acquire=ACTUAL.acquire, common=SimpleNamespace(
            SOURCE=self.source_pin,STUDY=ACTUAL.common.STUDY,DESIGN=ACTUAL.common.DESIGN),
            seal=SimpleNamespace(qualify=qualify,STAT=ACTUAL.seal.STAT),
            metrics=ACTUAL.metrics, score=SimpleNamespace(open_key=open_key))
        self.q = path/"baseline-qualification.json"
        self.qpin = self.write(self.q,self.foundation)
        self.completed = {
            "status":m.PARENT_COMPLETE, "study":ACTUAL.common.STUDY,
            "protocol_sha256":ACTUAL.common.DESIGN, "grouped_statistics_clarification_sha256":ACTUAL.seal.STAT,
            "all_seven_reader_seals_sha256":self.qpin, "reader_receipts":self.foundation,
            "source":self.source_doc, "validation_keys_read_owner_only":N, "training_members_decompressed":0,
            "official_test_opened":False, "raw_rows_labels_or_logits_exported":False,
            "exact_author_key_content_sha256":m.digest("".join(f"{code+1}\n" for code in LABELS).encode()),
            "metrics":ACTUAL.metrics._aggregate(self.scores,LABELS,self.groups,self.chars,self.toks,n=N,draws=32),
        }

    @staticmethod
    def write(path, doc):
        return ACTUAL.acquire.seal(path, ACTUAL.acquire.enc(doc))

    def pred(self):
        path = self.home/"prediction-only.safe.json"
        args = SimpleNamespace(authorization=m.PREDICT_AUTH, qualification=self.q,
            qualification_sha256=self.qpin,source_safe=self.source/"source.safe.json",output=path)
        return path,m.predict(args,self.parent,n=N,group_count=G)

    def grade(self,prediction,predpin,completed=None):
        from source_boundary import sealed_reader_bundle
        doc=deepcopy(self.completed if completed is None else completed)
        complete_path=self.home/"completed-e350.safe.json"
        complete_pin=self.write(complete_path,doc)
        args = SimpleNamespace(authorization=m.GRADE_AUTH, qualification=self.q,
            qualification_sha256=self.qpin, source_safe=self.source/"source.safe.json", source=self.source,
            output=self.home/"comparison.safe.json",prediction=prediction,prediction_sha256=predpin,
            e350_completed=complete_path,e350_completed_sha256=complete_pin)
        def bounded(raw):
            return sealed_reader_bundle(raw,self.release)
        with patch("source_boundary.AUTHOR",self.release),              patch("source_boundary.sealed_reader_bundle",bounded),              patch.object(ACTUAL.acquire,"lock",return_value={"length":self.release.length}):
            pin=m.grade(args,self.parent,n=N,group_count=G,draws=128)
        return json.loads(args.output.read_bytes()),pin


class Check(TestCase):
    def scope(self):
        manager = TemporaryDirectory()
        self.addCleanup(manager.cleanup)
        root = Path(manager.name)
        root.chmod(0o700)
        return root

    def test_inherited_score_and_key_custody_replay_exact(self):
        setup=Case(self.scope())
        original_open=ZipFile.open
        members=[]
        def record(z, member, *args, **kwargs):
            members.append(member.filename)
            return original_open(z,member,*args,**kwargs)
        with patch.object(ZipFile,"open",record):
            pred,ppin=setup.pred()
            self.assertEqual(members,[])
            self.assertEqual(setup.read_counts,[])
            safe=json.loads(pred.read_bytes())
            self.assertTrue(safe["float64_and_exact_all_row_masks_match"])
            self.assertEqual(len(safe["model_views"]),7)
            self.assertEqual(sum(len(x["pool_masks"]) for x in safe["model_views"]),21)
            result,pin=setup.grade(pred,ppin)
        self.assertEqual(members,["socialiqa-train-dev/dev.jsonl","socialiqa-train-dev/dev-labels.lst"])
        self.assertEqual(setup.read_counts,["key"])
        self.assertEqual(result["validation_keys_read_owner_only"],N)
        self.assertTrue(result["statistics"]["registered_joint_quality_gate_passes"])
        self.assertEqual(result["statistics"]["passed_checkpoint_parity_cells"],14)
        self.assertEqual(result["E350_inherited_six_view_letter_and_per_order_report_exact_slots"],7)
        self.assertEqual(result["E354_prediction_only_receipt_sha256"],ppin)
        self.assertEqual(m.digest((setup.home/"comparison.safe.json").read_bytes()),pin)
        self.assertNotIn("mock context",ACTUAL.acquire.enc(result).decode())

    def test_tampered_prediction_content_stops_before_author_key(self):
        setup=Case(self.scope())
        pred,_=setup.pred()
        doc=json.loads(pred.read_bytes())
        doc["model_views"][0]["pool_masks"]["odd"]["exact_tie_sets_bits_1_2_4_sha256"]=pin_name("forged")
        fake=setup.home/"new-but-invalid.safe.json"
        pin=setup.write(fake,doc)
        with self.assertRaisesRegex(ValueError,"durable_prediction_only_receipt_must_replay_exactly"):
            setup.grade(fake,pin)
        self.assertEqual(setup.read_counts,[])
        self.assertFalse((setup.home/"comparison.safe.json").exists())

    def test_invalid_parent_completion_stops_before_author_key(self):
        setup=Case(self.scope())
        pred,ppin=setup.pred()
        doc=deepcopy(setup.completed)
        doc["all_seven_reader_seals_sha256"]=pin_name("another run")
        with self.assertRaisesRegex(ValueError,"authenticated_completed_author_aggregate_required"):
            setup.grade(pred,ppin,doc)
        self.assertEqual(setup.read_counts,[])

    def test_original_alphabetic_rounding_must_replay_exactly(self):
        setup=Case(self.scope())
        pred,ppin=setup.pred()
        doc=deepcopy(setup.completed)
        doc["metrics"]["per_reader_in_slot_order"][3]["alphabetic"]["pooled"]["conditional_nll"]+=1e-12
        with self.assertRaisesRegex(ValueError,"prior_complete_alphabetic_metrics_changed"):
            setup.grade(pred,ppin,doc)
        self.assertEqual(setup.read_counts,["key"])
        self.assertFalse((setup.home/"comparison.safe.json").exists())

    def test_artificial_float_tie_keeps_numeric_diagnostic_only(self):
        setup=Case(self.scope(),tie_mismatch=True)
        pred,ppin=setup.pred()
        safe=json.loads(pred.read_bytes())
        self.assertFalse(safe["float64_and_exact_all_row_masks_match"])
        self.assertGreater(safe["model_views"][6]["pool_masks"]["even"]["full_tie_set_mismatches"],0)
        result,_=setup.grade(pred,ppin)
        self.assertEqual(result["statistics"]["decision"],"numerical_diagnostic_only")
        self.assertFalse(result["statistics"]["registered_joint_quality_gate_passes"])

    def test_mutated_BF16_wire_qualifier_stops_without_key(self):
        setup=Case(self.scope())
        pred,ppin=setup.pred()
        setup.foundation["readers"][1]["terminal_sha256"]=pin_name("replacement")
        with self.assertRaisesRegex(ValueError,"blind_seven_reader_qualification_changed"):
            setup.grade(pred,ppin)
        self.assertEqual(setup.read_counts,[])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--e350-root",type=Path,default=ROOT.parent/"social_iqa_followup_source")
    args=p.parse_args()
    ACTUAL=m.import_parent(args.e350_root)
    main(verbosity=2,argv=[__file__])
