"""Independent known-answer fixtures for the author role and interval gate."""
import csv
from hashlib import sha256
from io import StringIO
import json

from census_e605 import accepted_flag, interval_disjoint, parse_role, qualify


def table(header, rows):
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def check_failure(action, expected):
    try:
        action()
    except ValueError as error:
        assert str(error) == expected, str(error)
    else:
        raise AssertionError(expected)


def main():
    for condition in ("True", "TRUE", "  true ", "1", "1.0"):
        assert accepted_flag(condition)
    for condition in ("False", "false", "0", "yes", "2", ""):
        assert not accepted_flag(condition)
    roles = {
        "train": parse_role(b"201\r\n202\r\n"),
        "validation": parse_role(b"PMC101\n102.0\n103\n104\n105\n106\n107\n"),
        "test": parse_role(b"301\n"),
    }
    prompt_header = ["PMCID","PromptID","Intervention","Comparator","Outcome"]
    row_header = ["PMCID","PromptID","UserID","Valid Label","Valid Reasoning","Label",
                  "Label Code","Annotations","Evidence Start","Evidence End"]
    prompts = []

    def article(pmc,left,right):
        prompts.extend(((pmc,pmc*10,left,"control","end point"), (pmc,pmc*10+1,right,"control","end point")))

    article(101,"axis a","axis b")
    article(102,"branch a","branch b")
    article(103,"active","control")
    prompts[-1] = (103,1031,"control","ACTIVE", "end\u00a0point")
    article(104,"curve a","curve b")
    article(105,"flow a","flow b")
    article(106,"edge a","edge b")
    article(107,"drift a","drift b")
    prompts += [(106,1061,"duplicated","control","endpoint"), (301,"offrole-no-pid"), (201,"offrole-no-pid")]
    rows = []

    def add(pmc,which,person,lo,hi,flag=1,code=0,label="no significant difference",quote="fixture"):
        rows.append((pmc,pmc*10+which,person,flag,1,label,code,quote,lo,hi))

    for pmc in (101,102,103,104):
        for branch,positions in ((0,[(10,15),(20,25)]),(1,[(40,45),(50,55)])):
            for j,(lo,hi) in enumerate(positions):
                add(pmc,branch,"reviewer"+str(j if pmc==102 else 0),lo,hi,flag="True" if j else 1)
    add(101,0,"reviewer0",10,15)
    add(104,0,"alternative",60,65,code=1,label="significantly increased")
    add(105,0,"reviewer",10,15)
    add(105,1,"reviewer",40,45,flag=0)
    add(105,1,"reviewer",-1,12)
    add(105,1,"reviewer",50,60,code=-1,label="significantly increased")
    add(105,1,"reviewer",70,80,quote=" ")
    add(106,0,"reviewer",10,15)
    add(106,1,"reviewer",40,45)
    add(107,0,"reviewer",10,20)
    add(107,1,"reviewer",20,30)
    rows += [(301,"never-decode-these-columns"),(202,"never-decode-these-columns")]
    raw_p = table(prompt_header, prompts)
    raw_a = table(row_header, rows)
    observed = qualify(roles,raw_p,raw_a)
    assert observed["optimistic_strict_upper"] == 3
    assert observed["optimistic_disjoint_coordinate_strict"] == 2
    assert observed["optimistic_disjoint_coordinate_strong"] == 1
    assert observed["optimistic_strong_upper"] == 1
    assert observed["articles_with_any_potential_prompt"] == 7
    assert observed["validation_verified_flag_group_counts"] == {
        "potential_prompt_groups":11,"has_multisland_co_citation":5,"accepted_outcome_conflict":1,
    }, observed["validation_verified_flag_group_counts"]
    assert observed["validation_prompt_dispositions"]["duplicate_validation_prompt_ids"] == 1
    assert observed["validation_annotation_dispositions"]["duplicate_interval_in_same_co_citation_group"] == 1
    assert observed["validation_annotation_dispositions"]["invalid_or_conflicting_declared_outcome"] == 1
    assert observed["validation_annotation_dispositions"]["empty_bad_or_sentinel_inclusive_interval"] == 2
    for name in ("validation_prompt_dispositions","validation_annotation_dispositions"):
        disposition = observed[name]
        assert disposition["filtered_before_nonrole_field_access"] == 2
        assert "malformed_validation_row_width" not in disposition
    blockers = [
        (lambda:parse_role(b"1\nPMC1\n"),"e605-valid-role-members-before-any-annotations"),
        (lambda:qualify({**roles,"train":{101}},b"",b""),"e605-literal_author_article_roles_disjoint"),
        (lambda:qualify(roles,b"PMCID,PromptID\n",raw_a),"e605-pinned-required-author-columns"),
    ]
    for action,reason in blockers:
        check_failure(action,reason)
    canonical = [(a,b) for a in range(7) for b in range(a,9)]
    count = 0
    for x in canonical:
        for y in canonical:
            brute = len(set(range(x[0],x[1]+1)) & set(range(y[0],y[1]+1))) == 0
            assert interval_disjoint(x,y) == brute
            count += 1
    print(json.dumps({"study":"kam-e605-generated-census-tests-v2","known_fixture":observed,
          "refusal_cases":len(blockers),"inclusive_interval_checks":count,
          "input_commitment":sha256(raw_p+b"\x00"+raw_a).hexdigest(),
          "native_source_opened":False},sort_keys=True,separators=(",",":")))


if __name__ == "__main__":
    main()
