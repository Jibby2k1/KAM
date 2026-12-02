"""Generated archive-free boundary, parser, transport and upper capacity tests."""
from copy import deepcopy
from dataclasses import replace
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import fetch_e458
import qualify_e458 as q


def fail(operation,reason):
    try:
        operation()
    except q.Stop as error:
        assert str(error)==reason,(str(error),reason)
    else:
        raise AssertionError("invalid generated case admitted")


def label(p,n,size=(500,400)):
    return {"page":p,"page_size":list(size),"bbox":[10*n+1,10*n+2,10*n+4,10*n+6]}


def question(name,side,many,mode="Text"):
    n=2*side+1
    return {"Q":name,"A":"A synthetic answer shall never escape","type":mode,"page_id":[side],
            "layout_mapping":[label(side,n),label(side,n+1)] if many else [label(side,n)]}


def roster(n,strong):
    result=[]
    for i in range(n):
        name=f"Generated Document {i} ✓"
        questions=[question(f"Endpoint {a} with emoji 🌲",a,i<strong) for a in range(2)]
        result.append({"doc_name":name,"domain":"Synthetic Domain","page_indices":[2*i,2*i+1],
                       "layout_indices":[4*i,4*i+3],"questions":questions})
    return result,q.Profile(n,n*2,n*2,n*4,200,60)


def raw(rows):
    return b"".join(q.encode(d) for d in rows)


def report(rows,profile):
    return q.census(raw(rows),profile)


def check_gates():
    records,profile=roster(200,60)
    decision=report(records,profile)
    gates=decision["gates"]
    assert gates["annotation_upper_bound_gate_met"] and not gates["final_eligible_components_verified"]
    assert decision["exclusive_pair_document_component_upper_by_track"]["layout"]==200
    assert decision["exclusive_pair_document_component_upper_by_track"]["strong_layout"]==60
    assert decision["exclusive_pair_document_component_upper_by_track"]["strong_page"]==0
    assert decision["aggregate_candidate_pair_arity_histogram_capped_at_3"]=={"1x1":140,"2x2":60}
    assert "Generated Document" not in q.encode(decision).decode()
    assert "synthetic answer" not in q.encode(decision).decode()
    records[-1]["doc_name"]=records[0]["doc_name"].upper()
    alias=report(records,profile)
    assert alias["exclusive_pair_document_row_upper_by_track"]["layout"]==200
    assert alias["exclusive_pair_document_component_upper_by_track"]["layout"]==199
    assert not alias["gates"]["annotation_upper_bound_gate_met"] and alias["gates"]["optimistic_strong_floor_met"]
    records,profile=roster(200,59)
    assert not report(records,profile)["gates"]["annotation_upper_bound_gate_met"]


def check_schema():
    records,profile=roster(3,1)
    docs=deepcopy(records)
    docs[0]["questions"][0]["layout_mapping"].extend([label(0,1),label(0,3,(5,4))])
    docs[0]["questions"][1]["layout_mapping"].append(label(0,2))
    warnings=report(docs,profile)
    location=warnings["location_schema"]
    assert location["exact_duplicate_layout_labels"]==1 and location["questions_with_coordinate_warnings"]==2
    assert location["questions_with_page_layout_label_disagreement"]==1
    opt=warnings["exclusive_pair_document_component_upper_by_track"]
    assert opt["layout"]==3 and opt["layout_without_conflicting_question_variants_or_coordinate_warnings"]==2
    docs=deepcopy(records)
    docs[0]["questions"][0]["layout_mapping"][0]["bbox"]=[3,3,3,4]
    geometry=report(docs,profile)["exclusive_pair_document_component_upper_by_track"]
    assert geometry["layout"]==3
    assert geometry["layout_without_conflicting_question_variants_or_coordinate_warnings"]==2
    docs=deepcopy(records)
    docs[0]["questions"][1]["Q"]=" Ｅｎｄｐｏｉｎｔ　０ with emoji 🌲 "
    audit=report(docs,profile)
    assert audit["location_schema"]["documents_with_conflicting_normalized_question_variants"]==1
    assert audit["exclusive_pair_document_component_upper_by_track"]["layout"]==2
    docs=deepcopy(records)
    for d in docs:
        d["layout_indinces"]=d.pop("layout_indices")
        d["questions"][1]["type"]="Made-up hybrid"
    assert report(docs,profile)["location_schema"]["layout_range_spelling"]=="data_card"
    assert report(docs,profile)["location_schema"]["question_counts_by_modality_hint"]["unknown"]==3
    assert report(docs,profile)["exclusive_pair_document_component_upper_by_track"]["text_possible_layout"]==3
    docs[0]["layout_indices"]=docs[0].pop("layout_indinces")
    fail(lambda:report(docs,profile),"mixed-layout-offset-key-spelling")
    docs=deepcopy(records)
    q0=docs[0]["questions"][0]
    q0.update(evidence="Synthetic provenance is never evidence in this output",layoutindex=[0,1])
    assert report(docs,profile)==report(records,profile)
    q0["layoutindex"]=[0,4]
    fail(lambda:report(docs,profile),"optional-layout-provenance-shape")
    tests=(
        (lambda d:d[0]["questions"][0].update(unexpected="x"),"author-question-schema"),
        (lambda d:d[0]["questions"][0].update(page_id=[True]),"author-page-id-shape"),
        (lambda d:d[0]["questions"][0].update(layout_mapping=None),"author-label-collection-schema"),
        (lambda d:d[0]["questions"][0]["layout_mapping"][0].update(bbox=[5,5,3,6]),"layout-ordered-extent"),
        (lambda d:d[0]["questions"][0]["layout_mapping"][0].update(page_size=[0,0]),"layout-ordered-extent"),
        (lambda d:d[1].update(page_indices=[1,3]),"overlap-or-gap-in-original-carrier-range-partition"),
        (lambda d:d[1].update(doc_name=d[0]["doc_name"]),"duplicate-author-document-identity"),
        (lambda d:d[0].update(questions=[]),"author-document-question-roster"),
    )
    for mutation,reason in tests:
        docs=deepcopy(records)
        mutation(docs)
        fail(lambda:report(docs,profile),reason)
    fail(lambda:q.parse_both(b'{"a":0,"a":1}'),"json-duplicate-field")
    fail(lambda:q.parse_both(b'{"a":NaN}'),"nonfinite-json")
    fail(lambda:q.parse_both(br'{"a":"\ud800"}'),"json-grammar-or-utf8")
    assert q.parse_both(br'{"a":"\ud83c\udf32","b":2.00}')=={"a":"🌲","b":q.Decimal("2.00")}


def check_brute():
    universe=[label(0,j) for j in range(4)]
    supports=[tuple(j for j in range(4) if mask&(1<<j)) for mask in range(16)]
    rows,profile=roster(1,0)
    first,second=rows[0]["questions"]
    n=0
    for a in supports:
        for b in supports:
            first["layout_mapping"]=[universe[j] for j in a]
            second["layout_mapping"]=[universe[j] for j in b]
            independently_left=sum(i not in b for i in a)
            independently_right=sum(i not in a for i in b)
            result=report(rows,profile)["exclusive_pair_document_component_upper_by_track"]
            assert result["layout"]==(min(independently_left,independently_right)>0)
            assert result["strong_layout"]==(min(independently_left,independently_right)>1)
            n+=1
    return n


def check_transport(path):
    annotation=b"known generated bytes\n"
    size,etag=len(annotation),q.git_blob(annotation)
    headers=[("Content-Length",str(size)),("ETag",f'"{etag}"'),
             ("X-Repo-Commit",q.REVISION),("Content-Type","text/plain; charset=utf-8")]
    called=[]
    class Response:
        status=200
        def __init__(self,extra=(),raw=annotation):
            self.extra=extra
            self.raw=raw
        def getheaders(self):
            return headers+list(self.extra)
        def read(self,n):
            assert n==size+1
            called.append("read")
            return self.raw[:n]
    class Conn:
        def __init__(self,response):
            self.response=response
        def request(self,method,path,headers):
            assert method=="GET" and path.endswith(f"/raw/{q.REVISION}/{q.ITEM}")
            assert headers=={"Accept-Encoding":"identity","Accept":"text/plain","Connection":"close"}
            called.append("one_get")
        def getresponse(self):
            return self.response
        def close(self):
            pass
    def make(response):
        def build(host):
            assert host=="huggingface.co"
            return Conn(response)
        return build
    safe,body=fetch_e458.take(make(Response()),size,etag)
    assert called==["one_get","read"] and body==annotation
    for status,extra,reason in [(307,[],"exactly-one-200-publisher-response"),
                                (200,[("Content-Encoding","gzip")],"pinned-publisher-content-headers"),
                                (200,[("ETAG",'"wrong"')],"duplicate-binding-publisher-header")]:
        called.clear()
        response=Response(extra)
        response.status=status
        fail(lambda:fetch_e458.take(make(response),size,etag),reason)
        assert called==["one_get"]
    fail(lambda:fetch_e458.take(make(Response(raw=annotation+b"!")),size,etag),
         "verified-single-object-length-and-git-blob")
    f=path/"generated.private.jsonl"
    f.write_bytes(annotation)
    os.chmod(f,0o600)
    assert q.read_body(f,safe,size,etag)==annotation
    f.write_bytes(b"x"+annotation[1:])
    fail(lambda:q.read_body(f,safe,size,etag),"exact-git-blob-and-length")


if __name__=="__main__":
    check_gates()
    check_schema()
    cases=check_brute()
    with TemporaryDirectory() as scratch:
        check_transport(Path(scratch).resolve())
    print(q.encode({"generated_only":True,"exact_200_and_60_gate_boundaries":True,
                    "independent_json_and_set_vs_bit_capacity":True,"exhaustive_small_support_pairs":cases,
                    "publisher_geometry_and_unknown_warnings_preserved":True,"one_capped_get_simulated":True,
                    "duplicates_redirects_bad_headers_and_blob_mismatch_rejected":True,
                    "no_native_inputs_or_network":True,"passed":True}).decode(),end="")
