"""Check fixed source strata with manufactured FEVEROUS-shaped validations."""
import json

from census_e622 import decode_element, qualify


def claim(i,text,sets,label="SUPPORTS"):
    return {"id":i,"label":label,"claim":text,
            "evidence":[{"content":items,"context":{"fake":"ignored"}} for items in sets]}


def wire(rows):
    return ("\n".join(json.dumps(row,ensure_ascii=False) for row in rows)+"\n").encode("utf-8")


def main():
    rows=[{"id":"","label":"","claim":"","evidence":[]},
          claim(1,"Alpha fact a",[["Alpha_sentence_0","Alpha_header_cell_0_1_2"]]),
          claim(2,"Alpha fact b",[["Alpha_sentence_1","Alpha_cell_0_2_2"]],"REFUTES"),
          claim(3,"Beta a",[["Beta_sentence_0"]]),
          claim(4,"Beta b",[["Beta_item_3_2"]]),
          claim(5,"Gamma a",[["Gamma_sentence_2","Gamma_sentence_3"],["Gamma_sentence_0"]]),
          claim(6,"Gamma b",[["Gamma_sentence_0","Gamma_sentence_1"],["Gamma_sentence_2"]]),
          claim(7,"Duplicate identity",[["Delta_sentence_2","Delta_sentence_3"]]),
          claim(8,"DUPLICATE\u00a0identity",[["Delta_sentence_4","Delta_sentence_5"]]),
          claim(9,"Delta other",[["Delta_sentence_6","Delta_sentence_7"]]),
          claim(10,"Multi page",[["Alpha_sentence_4","Beta_sentence_4"]]),
          claim(11,"Missing authority",[["Doc_undocumented_4"]]),
          claim(12,"No verified label",[["Delta_sentence_8"]],"NOT ENOUGH INFO")]
    observed=qualify(wire(rows))
    assert observed["original_validation_records"] == 12
    assert observed["excluded_duplicate_claim_identities"] == 1
    assert observed["page_component_upper"] == {"selected_alternative_strict":3,"selected_alternative_strong":2,
            "all_known_alternatives_strict":3,"all_known_alternatives_strong":1}
    assert observed["strong_subclasses_upper"] == {"selected_alternative_strong_no_known_singleton":1,
            "selected_alternative_strong_text_only":1,"all_known_alternatives_strong_no_known_singleton":1,
            "all_known_alternatives_strong_text_only":0}
    for value,result in (("New_York_header_cell_1_2_3",("New_York",("header_cell",(1,2,3)))),
                         ("A_sentence_2_item_3",("A_sentence_2",("item",(3,)))),
                         ("A_table_caption_4",("A",("table_caption",(4,)))),
                         ("A_sentence_x",None),("A_other_1",None)):
        assert decode_element(value) == result
    try:
        qualify(wire(rows+[rows[1]]))
    except ValueError as e:
        assert str(e)=="e622-unique-development-ids"
    else: raise AssertionError("duplicate received as separate claims")
    print(json.dumps({"generated_only":True,"validation_shape_fixture":observed,"ordinal_guards":5,
                      "duplicate_id_refused":True},sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
