"""Check count-only alias joins, cross-split grouping, ambiguity and source pin negatives."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import archive_overlap as audit


def run():
    good=lambda t:audit.title_hash(audit.fold(t))
    old={"train":{good("Case Root"),good("Separate Family")},
         "validation":{good("Name_Changed"),good("Ordinary")},
         "test":{good("case  root")}}
    contents={q:[] for q in audit.QUARTERS}
    contents["Q1"]=[sorted([good("never externally present"),good("name changed")]),
                    [good("A fresh external item")]]
    contents["Q2"]=[[good("Case Root")]]
    final={"study":"kam-mature-wikipedia-exact-history-census-v1",
           "title_hash_domain":audit.DOMAIN,"quarters":contents}
    got=audit.count_overlap(audit.validate_candidates(final),old)
    assert got["Q1"]["matching_candidate_groups"]=={"validation":1,"any_original_archive_split":1}
    assert got["Q2"]["matching_candidate_groups"]=={"train":1,"test":1,"any_original_archive_split":1}
    assert got["Q1"]["candidate_groups_not_matching_a_scanned_title"]==1
    final["quarters"]["Q3"]=[[good("case root")]]
    try:
        audit.validate_candidates(final)
    except ValueError:
        pass
    else:
        raise AssertionError("Cross-quarter title reuse was accepted")
    with TemporaryDirectory() as s:
        file=Path(s)/"token-manifest.json"
        file.write_text(json.dumps({}))
        try:
            audit.anchor_archive_title_hashes(Path(s))
        except ValueError:
            pass
        else:
            raise AssertionError("Wrong anchor manifest accepted")
    print("Count-only original title projection positive and negative generated fixtures passed")


if __name__=="__main__":
    run()
