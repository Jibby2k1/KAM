"""Public generated end-to-end TimeDial E402 fixture, with no owner assets."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import common_e402 as c
import grade_e402 as g
import metrics_e402 as m
import project_e402 as p


class ToyTokenizer:
    def encode(self, sentence, *, add_special_tokens=False):
        assert not add_special_tokens
        if sentence.endswith(tuple(" " + ch for ch in "ABCD")):
            base = [ord(ch) for ch in sentence[:-2]]
            base.append(c.ANSWER_IDS["ABCD".index(sentence[-1])])
        else:
            base = [ord(ch) for ch in sentence]
        return Namespace(ids=base)

    def decode(self, token_ids, *, skip_special_tokens=False):
        assert not skip_special_tokens
        return "".join(chr(i) for i in token_ids)


def generated_sources(parent):
    templates = [
        ("May called <MASK>.", "then", "after work", "tomorrow", "yesterday"),
        ("May called <MASK>.", "then", "this morning", "tonight", "no earlier"),
        ("When was the <MASK> home?", "noon", "after lunch", "night", "dawn"),
        ("Moved here <MASK>.", "yesterday", "years later", "soon", "before"),
        ("We rehearsed <MASK>.", "earlier", "late\u2028evening", "later", "for a day"),
        ("The clock rang <MASK>.", "every day", "often", "rarely", "for a year"),
    ]
    entries = [
         {"id": i, "conversation":[item[0], "", "There was a question."], "correct1":item[1],
          "correct2":item[2], "incorrect1":item[3], "incorrect1_rule":"Rule 1",
          "incorrect2":item[4], "incorrect2_rule":"Rule 2"}
         for i,item in enumerate(templates)
    ]
    extra = deepcopy(entries[0])
    extra.update(id=31, correct2="none")
    raw = c.encode([*entries,extra])
    rows,form = parent.parse(raw,len(entries),1)
    return raw,rows,form


def fixture_projection(parent):
    raw, rows, form = generated_sources(parent)
    n = len(rows)
    nonce = bytes(range(32))
    tokenizer = ToyTokenizer()
    old_wire, old_key = parent.build(rows,nonce,tokenizer)
    original = parent.artifact_bundle(c.digest(raw),form,old_wire,old_key,nonce,c.TOKENIZER_FILES,questions=n)
    pins = dict(zip(("source","wire","reader","key","custody"),map(c.digest,original),strict=True))
    wire,receipt,owner = p.projection_artifacts(parent,raw,rows,form,nonce,tokenizer,c.TOKENIZER_FILES,pins,n=n)
    vectors = c.load(wire)
    current = c.validate_reader(c.load(receipt), n)
    assert "nonce" not in receipt.decode() and "grade_key" not in receipt.decode() and "rows" in receipt.decode()
    assert all(set(row)=={"ordinal","mode","tokens"} for row in vectors)
    assert current["parent_full_02_token_rows_equal"]==2*n
    assert current["parent_full_02_geometry_exact"] is True
    for ordinal,row,choices,_key in parent.layouts(rows,nonce):
        for r in range(4):
            full, opts = (vectors[ordinal*8+x]["tokens"][1:] for x in (r,4+r))
            full, opts = (tokenizer.decode(x) for x in (full,opts))
            assert full.split("\n")[0]==opts.split("\n")[0] and opts.split("\n")[1]=="Options:"
            assert [opts.split("\n")[2+j] for j in range(4)] == [
                f"{letter}. "+json.dumps(choices[(j+r)%4],ensure_ascii=False) for j,letter in enumerate("ABCD")]
            assert full.split("\n")[-6:]==opts.split("\n")[-6:]
            assert all(turn not in opts for turn in row.turns if turn)
    for key_pin in ("wire","key","custody"):
        corrupted = pins | {key_pin:"a"*64}
        try:
            p.projection_artifacts(parent,raw,rows,form,nonce,tokenizer,c.TOKENIZER_FILES,corrupted,n=n)
        except ValueError as exc:
            assert str(exc)=="E389_source_wire_or_key_exact_replay_failed"
        else:
            raise AssertionError("projection admitted corrupt original ancestry")
    return vectors,current,owner,original,old_key


def synth_scores(wire,key,slot):
    predictions = []
    for row in wire:
        i, mode = row["ordinal"],row["mode"]
        visibility,r = mode.split("-")
        r = int(r)
        gold = key[i]["gold"]
        bad = [x for x in range(4) if x not in gold]
        chosen = [9.,5.,-1.,-3.]
        canonical = dict(zip([*gold,*bad],chosen,strict=True))
        if (visibility=="options" and (r+i+slot)%3 != 0) or (slot in (2,4,6) and (i+r)%3==0):
            canonical[gold[1]],canonical[bad[0]] = canonical[bad[0]],canonical[gold[1]]
        if (i+r+slot)%7==0:
            canonical[gold[1]] = canonical[bad[0]] = 0.
        predictions.append({"ordinal":i,"mode":mode,"bucket":c.bucket(row["tokens"]),
                            "logits":[canonical[(j+r)%4] + (r-2)*3 for j in range(4)]})
    return predictions


def make_grader_inputs(dst, source):
    wire, receipt, owner, original, gold = source
    n = len(gold)
    receipt_path, seal_path, custody_path = (dst/name for name in ("reader-receipt.json","qual.safe.json","custody.private.json"))
    results, parent = dst/"results", dst/"original-owner"
    results.mkdir()
    parent.mkdir()
    (parent/"owner-private").mkdir()
    c.write(parent/"owner-private"/"custody.private.json",original[4])
    c.write(parent/"owner-private"/"grade-key.private.json",original[3])
    receipt_pin, owner_pin = c.write(receipt_path,c.encode(receipt)),c.write(custody_path,owner)
    stage_pin = c.digest(b"generated E402 stage")
    profiles = []
    all_preds=[]
    for slot,name in enumerate(c.SLOTS):
        folder=results/f"run-{slot:02d}"
        folder.mkdir()
        bind=g.binding(receipt,receipt_pin,stage_pin,slot)
        memory={"peak_allocated_bytes":12,"peak_reserved_bytes":14}
        scopes=[r|{"checks":dict.fromkeys(sorted(g.CHECKS),True),"reference_max_abs_error":.02,
                  "timed_seconds":[.1,.2]} for r in receipt["geometry"]]
        projection=1.+1.30*sum((r["batches"]+1)*max(r["timed_seconds"]) for r in scopes)+60
        admission=bind|{"native_wire_opened_before_admission":False,"memory":memory,
                        "setup_s":1.,"projected_s":projection,"qualification":scopes}
        admit_pin=c.write(folder/"admission.json",c.encode(admission))
        timing=[{k:r[k] for k in ("mode","width","batches")}|{"summed_seconds":.5,"first_batch_exact":True}
                for r in scopes]
        clock=dict.fromkeys(c.MODES,0.)
        for row in timing:
            clock[row["mode"]]+=.5
        private_scores=synth_scores(wire,gold,slot)
        all_preds.append(private_scores)
        compare={"admission_sha256":admit_pin,"application_s":84.,"memory":memory,
                 "adapter_sha256":c.digest(str(slot).encode()) if slot else None,
                 "frozen_model_sha256":c.digest(b"generated common model")}
        data=bind|compare|{"registry_sha256":c.REGISTRY,"timing":timing,"logits":private_scores}
        pred_pin=c.write(folder/"predictions.json",c.encode(data))
        terminal=bind|{"native_key_accessed":False,"status":"complete","rows":n*len(c.MODES),
                       "admission_sha256":admit_pin,"predictions_sha256":pred_pin}
        term_pin=c.write(folder/"terminal.json",c.encode(terminal))
        profiles.append({"slot":slot,"model_key":name,"terminal_sha256":term_pin,"predictions_sha256":pred_pin,
                         "maximum_generated_reference_difference":.02,"generated_budget_s":projection,
                         "scoring_s_per_mode":clock,**compare})
    seal={"study":c.STUDY,"protocol_sha256":c.PROTOCOL,"stage_sha256":stage_pin,
          "reader_receipt_sha256":receipt_pin,"registry_sha256":c.REGISTRY,"wire_sha256":receipt["wire_sha256"],
          "questions":n,"seven_frozen_readers_complete":True,"all_terminals_admitted_before_numeric_results":True,
          "author_labels_accessed_or_exported":False,"per_item_results_exported":False,
          "parent_reader_receipt_sha256":receipt["parent_reader_receipt_sha256"],
          "parent_prediction_seal_sha256":g.PARENT_QUALIFICATION,"original_full_02_rows_per_model":2*n,
          "original_full_02_logits_bitwise_all_models":True,"readers":profiles}
    seal_pin=c.write(seal_path,c.encode(seal))
    args = Namespace(stage_sha256=stage_pin,receipt_sha256=receipt_pin,seal_sha256=seal_pin,
                     custody_sha256=owner_pin,results=results,reader_receipt=receipt_path,seal=seal_path,
                     custody=custody_path,e389_projection=parent)
    return args,all_preds,seal


def independent_oracle(private_scores, key):
    def top(values, gold):
        top_two = set(sorted(range(4),key=lambda i:(-values[i],i))[:2])
        return int(top_two==set(gold))
    out=Counter()
    for ordinal in range(len(key)):
        god = key[ordinal]["gold"]
        for condition in ("full","options"):
            align=[]
            for r in range(4):
                record=next(row for row in private_scores if row["ordinal"]==ordinal and row["mode"]==f"{condition}-{r}")
                coords=[None]*4
                for i, logit in enumerate(record["logits"]):
                    coords[(r+i)%4]=Fraction(logit)
                align.append(coords)
            primary=[]
            for r,coords in enumerate(align):
                test=top(coords,god)
                out[f"{condition}-{r}"]+=test
                primary.append(test)
            out[f"{condition}-all-four"]+=all(primary)
            for indices,label in (((0,2),"02-pooled"),((1,3),"13-pooled"),(tuple(range(4)),"four-pooled")):
                values=[sum(align[q][i] for q in indices)/len(indices) for i in range(4)]
                out[f"{condition}-{label}"]+=top(values,god)
    return out


def grade_fixture(root, source):
    args,data,seal=make_grader_inputs(root,source)
    key=source[-1]
    n=len(key)
    report=g.owner_grade(args,n=n,draws=1024)
    result=report["metric_results"]
    observed = [independent_oracle(rows,key) for rows in data]
    for j,model in enumerate(c.SLOTS):
        assert {mode:item["correct"] for mode,item in result["by_reader"][model].items()} == {
            mode:observed[j][mode] for mode in m.VIEWS}
    assert any(result["by_reader"][model]["full-all-four"]["boundary_ties"]>0 for model in c.SLOTS)
    for suffix in m.SPECIAL:
        expected = sum((observed[k][f"full-{suffix}"]-observed[k][f"options-{suffix}"] -
                        observed[d][f"full-{suffix}"]+observed[d][f"options-{suffix}"])
                       for k,d in m.PAIRS)/(n*len(m.PAIRS))
        assert result["paired_KAM_minus_dot"][f"visibility-interaction-{suffix}"]["paired_accuracy_difference"]==expected
    assert all(row["component"] not in c.encode(report).decode() for row in key)

    opened = []
    unpatched=g.read_json
    def spy(path,*a,**kw):
        opened.append(path.name)
        return unpatched(path,*a,**kw)
    bad_seal=seal|{"original_full_02_logits_bitwise_all_models":False}
    bad_path=root/"bridge-stop.safe.json"
    local=Namespace(**vars(args))
    local.seal=bad_path
    local.seal_sha256=c.write(bad_path,c.encode(bad_seal))
    with patch.object(g,"read_json",side_effect=spy):
        try:
            g.owner_grade(local,n=n,draws=1024)
        except ValueError as exc:
            assert str(exc)=="prediction_only_seal_scope_changed"
        else:
            raise AssertionError("failed historical bridge admitted")
    assert opened==["reader-receipt.json","bridge-stop.safe.json"]

    opened.clear()
    with patch.object(g,"read_json",side_effect=spy):
        assert g.owner_grade(args,n=n,draws=1024)==report
    assert opened[:9]==["reader-receipt.json","qual.safe.json",*["terminal.json"]*7]
    assert opened[-3:]==["custody.private.json","custody.private.json","grade-key.private.json"]


def bootstrap_fixture():
    groups = ["a","a","a","b"]
    matrix = np.array([[1,0],[1,0],[1,1],[0,1]])
    actual,sizes=m.bootstrap(matrix,groups,1024)
    assert sizes.tolist()==[3,1]
    assert set(map(tuple,actual))=={(1.,1/3),(.75,.5),(0.,1.)}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--parent-source-stage",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    parent=c.parent_projector(args.parent_source_stage)
    c.verify_protocol()
    source=fixture_projection(parent)
    with TemporaryDirectory() as trial:
        grade_fixture(Path(trial),source)
    bootstrap_fixture()
    receipt={"study":c.STUDY,"generated_only":True,"fixture_questions":len(source[-1]),
             "readers":len(c.SLOTS),"rotations":len(c.MODES),"original_owner_artifact_hashes_verified":5,
             "independent_exact_rational_rotation_ranking_and_interaction_oracle":True,
             "variable_component_bootstrap_verified":True,"pre_key_historical_bridge_stop_verified":True,
             "every_bridge_token_row_exact":True,"unicode_option_line_separator_preserved":True}
    if args.output:
        c.write(args.output,c.encode(receipt))
    print(c.encode(receipt).decode("ascii"),end="")


if __name__=="__main__":
    main()
