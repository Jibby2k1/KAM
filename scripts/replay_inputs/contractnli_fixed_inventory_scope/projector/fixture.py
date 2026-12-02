"""Generated-only ContractNLI carrier, unchanged ABI, and BM25 replay."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import lexical_e430 as lex
import owner_train_e430 as train
import project_tokens_e430 as prep

HERE=Path(__file__).resolve().parent


class ToyTokenizer:
    """A generated tokenizer with only the pinned structural E419 ID shape."""
    def encode(self,text,add_special_tokens=True):
        mode, payload=text.split(": ",1) if ": " in text else (text,"")
        prefix=(801,802) if mode=="query" else (803,802)
        core=tuple(1000+int.from_bytes(sha256(w.encode()).digest()[:2],"little")%28000
                   for w in re.findall(r"[\w]+",payload.casefold()))
        ids=(*prefix,*core)
        return SimpleNamespace(ids=list((101,*ids,102) if add_special_tokens else ids))


def exec_exact_encoder_reader(assets):
    path=HERE/"e419"/"embed_finqa_e5.py"
    expect="3d93016444e279aeb4e2a6f7d347abf4f7c2606c83a6b131292b51561a70fa3e"
    source=prep.read(path,20000,expect).decode()
    names={"require","digest","chunks_for","read_sequences","read_role"}
    definitions=[x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name in names]
    assert {x.name for x in definitions}==names
    env={"np":np,"LOCK":assets,"LONG_POLICY":prep.POLICY,"json":json}
    exec(compile(ast.Module(definitions,[]),str(path),"exec"),env)
    return env


def document(handle, literals, queries):
    text=" | ".join(literals); intervals=[]; j=0
    for item in literals:
        intervals.append([j,j+len(item)])
        j+=len(item)+3
    return {"row":handle*64,"text":text,"spans":intervals,"hypotheses":queries}


def check_token_and_lexical():
    tok=ToyTokenizer()
    assets=prep.provenance()
    reader=exec_exact_encoder_reader(assets)
    raw=["Café alpha", " \t\u00a0", "repeat", "repeat", " ".join(["long"]*700)]
    rows=[document("a",raw,["alpha","repeat"]),document("b",raw,["alpha","other"])]
    arrays, note, coordinates=prep.project(rows,tok,4,20)
    assert list(arrays["candidate_indptr"])==[0,5,10,15,20]
    for ref in range(4):
        assert np.array_equal(arrays["candidate_reference"][:5],
                              arrays["candidate_reference"][5*ref:5*(ref+1)])
    assert len(set(map(int,arrays["query_reference"])))==3 and note["long_passage_sequences"]>=2
    assert note["whitespace_only_span_occurrences_retained"]==4
    assert not arrays["candidate_kind"].any()
    rendered, position=prep.render_candidate(rows[0]["text"],rows[0]["spans"],1)
    assert position[1]["ordinal"]==1 and rendered[slice(*position[1]["rendered"])]==raw[1]
    assert "Previous span:\nCafé alpha\nTarget span:\n \t\u00a0\nNext span:\nrepeat\n" == rendered
    assert coordinates[0]["spans"][0][0] is None and coordinates[0]["spans"][-1][-1] is None
    bm, idx, blanks=lex.project_lexical(rows,4,20)
    assert np.array_equal(idx,arrays["candidate_indptr"]) and blanks==4
    assert bm[0]>0 and bm[1]==0 and bm[3]==0 and bm[6]==0 and bm[7]>0 and bm[8]==bm[7]
    with TemporaryDirectory() as tmp:
        out=Path(tmp)/"generated"
        receipt=prep.emit(out,"official-test",tok,assets,(rows,4,20,"a"*64,"b"*64,"c"*64))
        q, p, r=reader["read_role"](out/"token-receipt.safe.json",prep.digest(prep.json_bytes(receipt)),
                                   out/"tokens.private.npz",{"query":(801,802),"passage":(803,802)})
        assert len(q)==3 and len(p)==5 and r["candidate_instances"]==20
        over=max(p,key=len)
        assert len(over)>512
        body=np.concatenate([x[3:-1] for x,w in reader["chunks_for"](over)])
        assert np.array_equal(body,over[3:-1])
    return {"unchanged_e419_full_numeric_reader_passed":True,"candidate_occurrences":20,
            "distinct_passage_sequences":len(p),"whitespace_occurrences_kept_and_bm25_zero":blanks,
            "unicode_and_missing_neighbors_roundtrip":True,"long_e419_input_retained":True}


def alpha(i):
    return "".join(chr(97+i//26**p%26) for p in range(5))


def make_generated_training():
    from projector import EXPECTED
    from scope import FORMATS,HYPOTHESES
    objects=[]
    for form,count in zip(FORMATS,EXPECTED["train"],strict=True):
        for _ in range(count):
            idx=len(objects)
            key=alpha(idx)
            d=document("a",[" ".join(prefix+key+alpha(j) for j in range(8))
                           for prefix in ("one","two","three","four","five","six","seven","eight")],["e","f"])
            anno={h:{"choice":"NotMentioned","spans":[]} for h in HYPOTHESES}
            anno[HYPOTHESES[0]]={"choice":"Entailment","spans":[0,5]}
            anno[HYPOTHESES[1]]={"choice":"Entailment","spans":[1,7]}
            objects.append({"id":idx,"file_name":"generated","document_type":form,
                            "url":f"https://synthetic.example/{key}","text":d["text"],"spans":d["spans"],
                            "annotation_sets":[{"annotations":anno}]})
    objects[1]["url"]=objects[0]["url"] # one independent nontrivial component
    labels={k:{"hypothesis":f"Generated query {t}."} for t,k in enumerate(HYPOTHESES)}
    return prep.json_bytes({"documents":objects,"labels":labels})


def check_training():
    generated=make_generated_training()
    nonce=bytes(range(32))
    roles, safe=train.prepare(generated,nonce,expected_queries=846)
    assert (roles,safe)==train.prepare(generated,nonce,expected_queries=846,independent_first=True)
    assert safe["fit"]["components"]==337 and safe["tuning"]["components"]==85
    assert safe["cross_role_document_edges"]==0 and safe["total_native_entailment_queries"]==846
    for role,seq in roles.items():
        summary, blind,key=seq
        source=json.loads(blind)
        owner=list(train.decode_lines(key))
        assert all(set(row)=={"ordinal","component","support_ordinals"} and row["ordinal"]==i
                   for i,row in enumerate(owner))
        assert all(set(d)=={"row","text","spans","hypotheses"} for d in source["rows"])
        assert sum(summary["position_bin_positive_occurrences"])==2*len(owner)
        assert len(summary["position_bin_positive_occurrences"])==5
        assert summary["query_rows_with_at_least_one_distinct_null_assignment"]>0
    assert train.ordinal_stats(5,[0,1,2,3,4])[2]==0
    assert train.ordinal_stats(10,[0,4,9])[2]==3
    return {"synthetic_fit_components":337,"synthetic_tune_components":85,"synthetic_train_queries":846,
            "five_bin_null_counts_and_saturation":True,"all_generated_train_supports_private":True,
            "independent_owner_training_projection_replay":True}


def main():
    for role in prep.EVAL:
        name=prep.EVAL[role]["role"]
        prep.verify_eval_receipts(role,HERE/"source_safe"/f"{name}-aggregate.safe.json",
                                 HERE/"source_safe"/f"{name}-verifier.safe.json")
    print(prep.json_bytes({"native_carriers_or_keys_opened":0,"encoder_forward_calls":0,"network_calls":0,
                          "exact_real_safe_source_role_envelopes_verified":2,
                          **check_token_and_lexical(),**check_training()}).decode(),end="")


if __name__=="__main__":
    main()
