"""Independent generated Cargo metadata, temporal query and custody fixtures."""
from copy import deepcopy
from hashlib import sha256
import json

from oracle_e250 import (LOCK, Stop, audit_windows, capture_agree, components, history_urls, identity_queue, join, owner_tokens,
                         panel_verdict, panels, reach, stamp)
from replay_e250 import all_bridge_affected, freeze_roster, nominated_census


def encode(v):
    return json.dumps(v,sort_keys=True,separators=(",",":")).encode()


def ndjson(rows):
    return b"".join(encode(row)+b"\n" for row in rows)


def error(f, expected):
    try:
        f()
    except Stop as e:
        assert str(e)==expected, (str(e),expected)
    else:
        raise AssertionError(expected)


def generated(name, records):
    api=[]
    sparse=[]
    for ordinal,(num, clock, index) in enumerate(records):
        checksum=sha256((name+num).encode()).hexdigest()
        api.append({"id":ordinal+1,"num":num,"crate":name,"checksum":checksum,"created_at":clock,
                    "published_by":{"id":254,"login":"masked-publisher"},"yanked":False})
        s={"name":name,"vers":num,"cksum":checksum,"yanked":False,"v":2}
        if index is not None:
            s["pubtime"]=index
        sparse.append(s)
    view={"crate":{"name":name,"id":name,"repository":"https://github.com/example/example-a",
                   "num_versions":len(api),"versions":list(range(1,len(api)+1)),
                   "created_at":"2019-01-01T12:00:00Z"},"versions":api}
    return view,sparse


def run():
    name="fixture-only"
    raw=[("0.1.0","2019-01-01T12:00:00Z",None),
         ("1.0.0","2026-03-20T00:00:00.765432Z","2026-03-20T00:00:00Z"),
         ("1.2.0","2026-06-01T00:00:00.000000001Z","2026-06-01T00:00:00Z"),
         ("1.2.1-rc.1","2026-07-01T00:00:00Z","2026-07-01T00:00:00Z"),
         ("1.3.0","2026-11-01T00:00:00Z","2026-11-01T00:00:00Z")]
    a,b=generated(name,raw)
    view=join(name,encode(a),ndjson(b))
    got=audit_windows(view)
    assert [x["kind"] for x in got["windows"]]==["stable","stable","changed"]
    assert [x["nonplain_noise"] for x in got["windows"]]==[0,1,0]
    assert [x["bounded_stable_absent"] for x in got["windows"]]==[True,True,False]
    assert got["missing_old_clock_rows"]==1 and not got["earliest_retained_dual_clock"]
    assert reach(view[2],stamp("2019-01-02T00:00:00Z"))[0]=="left-or-right-winning-anchor-missing-second-clock"
    assert reach(view[2],stamp("2017-01-02T00:00:00Z"))==( "no-retained-stable-row",None)
    a2,b2=deepcopy(a),deepcopy(b)
    a2["crate"]["default_version"]="untrusted"
    a2["versions"][1]["yanked"]=True
    b2[1]["yanked"]=True
    assert capture_agree(name,(encode(a),ndjson(b)),(encode(a2),ndjson(b2)))==view
    fault=deepcopy(b)
    fault[1]["pubtime"]="2026-03-20T00:00:01Z"
    error(lambda:join(name,encode(a),ndjson(fault)),"api-sparse-publication-second-disagreement")
    fault[1].pop("pubtime")
    error(lambda:join(name,encode(a),ndjson(fault)),"in-window-dual-clock-missing")
    error(lambda:join(name,encode(a),ndjson(b[:-1])),"api-sparse-version-set-disagreement")
    error(lambda:join(name,encode(a),ndjson(b+b[-1:])),"sparse-identity-schema-or-checksum")
    error(lambda:join(name,encode(a),ndjson(b).rstrip(b"\n")),"sparse-incomplete-ndjson-framing")
    a2["crate"]["versions"][0]=999
    error(lambda:join(name,encode(a2),ndjson(b)),"api-advertised-version-ids-differ")
    a2,b2=deepcopy(a),deepcopy(b)
    b2[-1]["cksum"]="f"*64
    error(lambda:join(name,encode(a2),ndjson(b2)),"api-sparse-checksum-disagreement")
    b2[-1]["cksum"]=a2["versions"][-1]["checksum"]="f"*64
    error(lambda:capture_agree(name,(encode(a),ndjson(b)),(encode(a2),ndjson(b2))),
          "two-pass-retained-history-disagreement")
    tied_a,tied_b=generated(name,raw+[("1.4.0","2026-11-01T00:00:00.000000001Z","2026-11-01T00:00:00Z")])
    tied=join(name,encode(tied_a),ndjson(tied_b))
    assert reach(tied[2],stamp("2026-11-02T00:00:00Z"))==( "ambiguous-winning-publication-second",None)
    assert history_urls("Foo_Bar")[1]=="https://index.crates.io/fo/o_/foo_bar"
    assert history_urls("foo")[1]=="https://index.crates.io/3/f/foo"
    assert history_urls("fo")[1]=="https://index.crates.io/2/fo"
    assert history_urls("f")[1]=="https://index.crates.io/1/f"
    owners=owner_tokens(encode({"users":[{"id":1,"login":"github:org:team","kind":"team"},
                                               {"id":5,"login":"RegistryAlias","kind":"user","url":"https://github.com/Owner"}]}))
    assert {"github-org:org","github-org:owner","registry-user:5","registry-team:1"}<=owners
    slate=[{"name":"test-a"+str(i),"repository":"https://github.com/gr"+str(i)+"/repo",
            "owners":frozenset({"registry-user:"+str(i)})} for i in range(36)]
    slate[0]["owners"] |= {"registry-user:1"}
    slate[1]["owners"] |= {"registry-user:2"}
    groups=components(slate)
    assert len(groups)==34 and len(next(g for g in groups if "test-a0" in g["members"])["members"])==3
    split=panels(groups)
    assert len(split["calibration"])==len(split["held"])==17
    assert set().union(*(set(z["tokens"]) for z in split["calibration"])).isdisjoint(
           set().union(*(set(z["tokens"]) for z in split["held"])))
    assert all_bridge_affected({"x","z","y"},{"x":{"a"},"y":{"a","b"},"z":{"b"}},
                                    {"x":"calibration","z":"held"},set())=={"x","z"}
    category_names={k:[f"fixture-cat{j}-{i}" for i in range(8)] for j,(_,k,_) in enumerate(identity_queue())}
    listing_mock={c:encode({"crates":[{"name":n,"repository":"https://github.com/"+n+"/repo",
                     "updated_at":"must not influence identity"} for n in ns]}) for c,ns in category_names.items()}
    owner_mock={n:encode({"users":[{"id":i+1,"login":n,"kind":"user"}]})
                for i,n in enumerate(n for ns in category_names.values() for n in ns)}
    roster=freeze_roster(listing_mock,owner_mock)
    assert roster["status"]=="sealed-identity-plan" and roster["identity_components"]==128 and all(
        len(g)==18 for g in roster["panels"].values())
    assert all(g["api_url"].endswith("?include=versions") and g["index_url"].startswith("https://index.crates.io/")
               for panel in roster["panels"].values() for g in panel)
    pages=identity_queue()
    assert len(pages)==16 and all(url.endswith(("page=2","page=3")) for _,_,url in pages)
    wrong=dict(listing_mock)
    del wrong[pages[0][1]]
    error(lambda:nominated_census(wrong),"incomplete-category-page-capture")
    duplicate=dict(listing_mock)
    duplicate[pages[0][1]]=duplicate[pages[1][1]]
    error(lambda:nominated_census(duplicate),"overlapping-category-page-ranks")
    good=[{"windows":[{"time_bin":i%2,"kind":"changed"},{"time_bin":i%2+1,"kind":"stable"}]}
          for i in range(8)]
    assert panel_verdict(good)["passed"] and not panel_verdict(good[:5])["passed"]
    return {"generated_only":True,"typed_clock_and_checksum_fixtures":10,"scope_and_closed_utc_fixture":True,
            "package_identity_and_publisher_bridge":True,"separate_class_and_time_bin_floors":True,
            "synthetic_full_census_history_plan":True,"network_calls":0,"artifact_bodies":0,"source_bodies":0}


if __name__=="__main__":
    print(encode(run()).decode())
