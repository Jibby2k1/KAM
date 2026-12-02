"""Exact arithmetic, no-peek stopping, and complete generated role custody."""
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import policy_e371 as p
import run_e371 as job


def vec(xs):
    return tuple(map(F,xs))


def result(fn,arg):
    touched=[]
    def getter(slot):
        touched.append(slot)
        return vec(fn[slot])
    return p.act(getter,F(1),arg),touched


def fixture_exact():
    even=vec((4,2,0))
    reflected=vec((8,4,0))
    assert p.fit_slope([(even,even,even,reflected,reflected,reflected)])==2
    assert p.fit_slope([(even,even,even,*([-2*x for x in even],)*3)])==F(1,4)
    assert p.conformal(list(map(F,range(1,385))))==(382,F(382))
    assert p.conformal([F(0)])==(2,None)
    assert p.safe_winner(vec((1,2,0)),F(1)) is None
    assert p.safe_winner(vec((2,1,0)),F(1))==0
    planned=[(5,0,0)]*3+[(0,0,50)]*3
    assert result(planned,F(1,100))==((0,3),[0,1,2])
    assert result(planned,None)==((2,6),list(range(6)))
    actual=tuple(map(vec,[(4,0,0)]*3+[(0,0,4)]*3))
    assert p.normalized_remaining_errors(actual,F(1))==(F(3,2),F(1),F(1,2))
    assert .004<p.upper_exact(0,701)<.005
    assert p.upper_exact(1,701)<.01<p.upper_exact(3,701)
    assert p.upper_exact(701,701)==1


def generated_references(root):
    common={"E359_final_protocol_sha256":job.FINAL,"letters_qualification_sha256":"1"*64,
            "gold_accessed":False,"layout_order":list(job.OWNER_LAYOUTS)}
    stamps={}
    begin=0
    fake=[0.5,1.,0.]
    for role,count in job.OLD_ROLE_COUNTS.items():
        extra=2040-begin-count if role=="assessment" else 0
        groups=[[i] for i in range(begin,begin+count)]
        for offset,i in enumerate(range(begin+count,begin+count+extra)):
            groups[offset%count].append(i)
        rows=[{"ordinal":i,"models":[{"model_key":model,"aligned_by_layout":[fake]*6,
               "exact_six_score_average":fake,"exact_six_winner":1} for model in job.MODELS]}
              for i in range(begin,begin+count+extra)]
        (root/role).mkdir(mode=0o700)
        pin=job.put(root/role/"complete-six-view.owner.json",
                    {**common,"role":role,"component_ordinals":groups,"rows":rows})
        stamps[role]={"private_reference_sha256":pin,"components":count,"questions":len(rows)}
        begin+=len(rows)
    assert begin==2040
    return job.put(root/"roles.safe.json",{**common,"status":"separate-owner-role-references-sealed-no-policy-assessment",
        "source_receipt_sha256":job.SOURCE,"native_questions":2040,"reader_count":7,
        "no_author_key_access":True,"assessment_actions_yet_evaluated":False,"reference_roles":stamps})


def custody():
    with TemporaryDirectory(prefix="e371-generated-") as scratch:
        root=Path(scratch)
        pin=generated_references(root)
        conf=SimpleNamespace(source_roles=root,source_roles_sha256=pin,fit=root/"fit.json",cal=root/"cal.json",
                             actions=root/"actions.json")
        source=job.source_receipt(conf)
        conf.fit_sha256=job.put(conf.fit,job.fit(conf,source))
        conf.cal_sha256=job.put(conf.cal,job.calibrate(conf,source))
        conf.actions_sha256=job.put(conf.actions,job.actions(conf,source))
        grade=job.grade(conf,source)
        assert grade["early_fraction"]==1 and grade["mean_layouts_read"]==3 and grade["group_any_mismatches"]==0
        assert grade["assessment_groups"]==701
        assert grade["question_reader_pairs"]==(2040-192-384)*7 and grade["passes_empirical_group_assessment"] is True
        conf.actions_sha256="0"*64
        try:
            job.grade(conf,source)
        except ValueError as error:
            assert str(error)=="owner_input_commitment_mismatch"
        else:
            raise AssertionError("accepted unsealed actions")


if __name__=="__main__":
    fixture_exact()
    custody()
    print("Exact stopping, margin budgets, no extra view requests and complete generated custody passed.")
