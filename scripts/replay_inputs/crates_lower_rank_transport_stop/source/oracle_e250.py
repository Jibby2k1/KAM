"""Closed finite Cargo registry publication metadata oracle. This module performs no network I/O."""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import re
from urllib.parse import urlencode, urlsplit

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE/"SOURCE_LOCK_E250.json").read_bytes())
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
GITHUB = re.compile(r"[A-Za-z0-9_.-]{1,100}\Z")
TIME = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})(?:\.([0-9]{1,9}))?Z\Z")
HASH = re.compile(r"[a-f0-9]{64}\Z")
INT = r"(?:0|[1-9][0-9]*)"
CORE = rf"{INT}\.{INT}\.{INT}"
TOKEN = r"[0-9A-Za-z-]+"
SEMVER = re.compile(rf"({CORE})(?:-({TOKEN}(?:\.{TOKEN})*))?(?:\+({TOKEN}(?:\.{TOKEN})*))?\Z")
NS = 10**9


class Stop(ValueError):
    """A typed source gate failure whose text contains no native row data."""


def need(test, tag):
    if not test:
        raise Stop(tag)


def jd(data):
    def make(rows):
        obj = {}
        for k,v in rows:
            need(k not in obj, "duplicate-json-key")
            obj[k] = v
        return obj
    try:
        return json.loads(data.decode("utf-8", errors="strict"), object_pairs_hook=make,
                          parse_constant=lambda _: (_ for _ in ()).throw(Stop("nonfinite-json-number")))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise Stop("invalid-json") from error


def alias(name):
    need(isinstance(name,str) and NAME.fullmatch(name), "invalid-crate-name")
    return name.lower().replace("_","-")


def stamp(value, integer_seconds=False):
    m = TIME.fullmatch(value) if isinstance(value,str) else None
    need(m is not None and (not integer_seconds or m[2] is None), "noncanonical-utc")
    try:
        dt = datetime.strptime(m[1],"%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError as error:
        raise Stop("invalid-utc") from error
    delta = dt - datetime(1970,1,1,tzinfo=timezone.utc)
    return (delta.days*86400 + delta.seconds) * NS + int((m[2] or "").ljust(9,"0"))


def positive(x):
    return type(x) is int and x > 0


def hash_order(seed, items):
    return sha256((seed+"\n"+"\n".join(items)).encode()).hexdigest()


def repo_key(url):
    need(isinstance(url,str), "repository-unknown")
    try:
        p = urlsplit(url)
        components = p.path.strip("/").split("/")
        need(p.scheme == "https" and p.netloc.lower() == "github.com" and not (p.query or p.fragment)
             and len(components) == 2 and all(GITHUB.fullmatch(x) and x not in (".","..") for x in components),
             "noncanonical-repository-root")
    except ValueError as error:
        raise Stop("noncanonical-repository-root") from error
    owner, project = (x.lower() for x in components)
    project = project.removesuffix(".git")
    need(project and project not in (".",".."), "invalid-repository-project")
    return owner,project


def identity_queue():
    return [("census", f"{c}:page-{page}", "https://crates.io/api/v1/crates?"+urlencode(
                (("category",c),("sort",LOCK["identity_sort"]),("per_page",LOCK["identity_page_size"]),("page",page))))
            for c in LOCK["category_slugs"] for page in LOCK["identity_pages"]]


def owner_url(name):
    alias(name)
    return "https://crates.io/api/v1/crates/"+name+"/owners"


def history_urls(name):
    alias(name)
    n = name.lower()
    if len(n)<3:
        shard = str(len(n))
    elif len(n)==3:
        shard = "3/"+n[0]
    else:
        shard = n[:2]+"/"+n[2:4]
    return ("https://crates.io/api/v1/crates/"+name+"?include=versions",
            "https://index.crates.io/"+shard+"/"+n)


def listing(body):
    z=jd(body)
    need(isinstance(z,dict) and isinstance(z.get("crates"),list) and
         len(z["crates"]) == LOCK["identity_page_size"] and "versions" not in z, "invalid-identity-census")
    return [(x["name"], x.get("repository")) for x in z["crates"]]


def github_profile_token(record):
    url=record.get("url")
    if not isinstance(url,str):
        return None
    try:
        p=urlsplit(url)
    except ValueError:
        return None
    name=p.path.strip("/")
    if p.scheme=="https" and p.netloc.lower()=="github.com" and not (p.query or p.fragment) and GITHUB.fullmatch(name):
        return "github-org:"+name.lower()
    return None


def owner_tokens(body):
    value=jd(body)
    need(isinstance(value,dict) and set(value)=={"users"} and isinstance(value["users"],list) and
         0<len(value["users"])<=64,"invalid-owner-set")
    seen = set()
    tokens = set()
    for r in value["users"]:
        kind = r.get("kind")
        login = r.get("login")
        need(kind in ("user","team") and positive(r.get("id")) and isinstance(login,str),
             "invalid-owner-identity")
        login=login.lower()
        need((kind,r["id"]) not in seen,"duplicate-owner")
        seen.add((kind,r["id"]))
        tokens.add("registry-"+kind+":"+str(r["id"]))
        if kind=="user":
            need(GITHUB.fullmatch(login),"noncanonical-user-login")
            tokens.add("registry-login:"+login)
            gh = github_profile_token(r)
            if gh is not None:
                tokens.add(gh)
            elif r.get("github_username_matches") is True:
                tokens.add("github-org:"+login)
        else:
            parts=login.split(":")
            need(len(parts)==3 and parts[0]=="github" and all(GITHUB.fullmatch(x) for x in parts[1:]),
                 "noncanonical-team-login")
            tokens.update(("registry-login:"+login, "github-org:"+parts[1]))
    return frozenset(tokens)


def components(rows):
    """Rows contain only the sealed current metadata identity fields."""
    todo = {alias(r["name"]):r for r in rows}
    need(len(todo)==len(rows),"duplicate-cargo-alias")
    expanded={}
    for k,r in todo.items():
        owner,project=repo_key(r["repository"])
        need(isinstance(r["owners"],frozenset) and r["owners"],"missing-owner-tokens")
        expanded[k]=set(r["owners"])|{"project:"+owner+"/"+project,"github-org:"+owner}
    groups=[]
    while todo:
        key=min(todo)
        members={key}
        linked=set(expanded[key])
        while True:
            new={k for k in todo if expanded[k]&linked}-members
            if not new:
                break
            members.update(new)
            linked.update(*(expanded[k] for k in new))
        names=sorted(members)
        representatives=sorted(names,key=lambda n:hash_order(LOCK["identifier_seed"]+"-representative",[n]))
        reserve={x.rsplit(":",1)[-1].replace("_","-") for x in linked if x.startswith("github-org:")}
        reserve.update(v.split("/",1)[-1].replace("_","-") for v in linked if v.startswith("project:"))
        groups.append({"members":names,"tokens":sorted(linked),"representative":todo[representatives[0]]["name"],
                       "reserved":bool((set(names)|reserve)&set(LOCK["reserved_prior_family_keys"]))})
        for n in names:
            del todo[n]
    groups.sort(key=lambda r:hash_order(LOCK["identifier_seed"],r["members"]))
    return groups


def panels(groups):
    ordering=[g for g in groups if not g["reserved"]]
    out=dict(zip(("calibration","held"),(ordering[i::2][:LOCK["max_components_per_panel"]] for i in range(2))))
    need(all(len(v)>=LOCK["min_components_per_panel_before_histories"] for v in out.values()),
         "insufficient-identity-components")
    return out


@dataclass(frozen=True)
class Event:
    version: str
    key: int
    checksum: str
    api_ns: int
    index_ns: int|None
    plain: bool
    publisher: tuple|None


def version_form(text):
    m=SEMVER.fullmatch(text) if isinstance(text,str) else None
    need(m is not None,"noncanonical-semver")
    if m[2] is not None:
        need(all(not x.isdigit() or x=="0" or not x.startswith("0") for x in m[2].split(".")),
             "noncanonical-semver-prerelease")
    return m[2] is None and m[3] is None


def row_digest(checksum):
    return isinstance(checksum,str) and HASH.fullmatch(checksum)


def parse_api(body, name):
    z=jd(body)
    need(isinstance(z,dict) and isinstance(z.get("crate"),dict) and isinstance(z.get("versions"),list),
         "unrecognized-api-full-history")
    crate, data=z["crate"],z["versions"]
    need(alias(crate["name"])==alias(crate["id"])==alias(name),"api-project-identity-changed")
    expected=crate.get("num_versions")
    need(positive(expected) and expected==len(data)<=LOCK["max_rows_per_history"] and
         isinstance(crate.get("versions"),list) and len(crate["versions"])==len(data) and
         all(positive(v) for v in crate["versions"]),"api-incomplete-version-enumeration")
    born=stamp(crate["created_at"])
    need(born>=stamp(LOCK["earliest_admitted_registry_timestamp"]),"crate-date-outside-archive")
    repo=repo_key(crate.get("repository"))
    rows={}
    ids=set()
    for r in data:
        v,key,h=r["num"],r["id"],r["checksum"]
        plain=version_form(v)
        t=stamp(r["created_at"])
        need(alias(r["crate"])==alias(name) and positive(key) and key not in ids and v not in rows and row_digest(h),
             "api-version-identity-duplicate-or-checksum")
        need(t>=born,"version-earlier-than-crate")
        identity=r.get("published_by")
        if identity is not None:
            need(isinstance(identity,dict) and positive(identity.get("id")) and
                 isinstance(identity.get("login"),str) and GITHUB.fullmatch(identity["login"]),
                 "malformed-version-publisher")
            identity=(identity["id"],identity["login"].lower(),github_profile_token(identity))
        rows[v]=(key,h,t,plain,identity)
        ids.add(key)
    need(len(set(crate["versions"]))==len(crate["versions"]) and ids==set(crate["versions"]),
         "api-advertised-version-ids-differ")
    return born, repo, rows


def parse_index(body,name):
    need(body.endswith(b"\n") and b"\r" not in body,"sparse-incomplete-ndjson-framing")
    lines=body.splitlines()
    need(0<len(lines)<=LOCK["max_rows_per_history"],"sparse-version-count-out-of-scope")
    rows={}
    for line in lines:
        item=jd(line)
        need(isinstance(item,dict),"nonobject-sparse-version")
        v,h=item["vers"],item["cksum"]
        version_form(v)
        schema=item.get("v",1)
        need(alias(item["name"])==alias(name) and row_digest(h) and v not in rows and
             type(schema) is int and schema in (1,2,3) and type(item.get("yanked")) is bool,
             "sparse-identity-schema-or-checksum")
        t=item.get("pubtime")
        rows[v]=(h,stamp(t,integer_seconds=True) if t is not None else None)
    return rows


def join(name,api,index):
    born,repo,a=parse_api(api,name)
    b=parse_index(index,name)
    need(set(a)==set(b),"api-sparse-version-set-disagreement")
    events=[]
    lo, hi = (stamp(LOCK[k]) for k in ("history_start","history_end"))
    for version,(key,h,when,plain,publisher) in a.items():
        checksum,t=b[version]
        need(h==checksum,"api-sparse-checksum-disagreement")
        need(t is None or when//NS==t//NS,"api-sparse-publication-second-disagreement")
        if lo<=when<=hi:
            need(t is not None,"in-window-dual-clock-missing")
            need(publisher is not None,"in-window-publisher-unresolved")
        events.append(Event(version,key,h,when,t,plain,publisher))
    events.sort(key=lambda x:(x.api_ns,x.version))
    return born, repo, tuple(events)


def capture_agree(name, one, two):
    a,b=(join(name,*z) for z in (one,two))
    need(a==b,"two-pass-retained-history-disagreement")
    return a


def reach(events, date):
    rows=[x for x in events if x.api_ns<=date and x.plain]
    if not rows:
        return "no-retained-stable-row",None
    winner=rows[-1]
    if winner.index_ns is None:
        return "left-or-right-winning-anchor-missing-second-clock",None
    if len(rows)>1 and rows[-2].api_ns//NS==winner.api_ns//NS:
        return "ambiguous-winning-publication-second",None
    return "known",winner


def audit_windows(history):
    born,_,events=history
    result=[]
    for w,(t0,t1) in enumerate(LOCK["windows"]):
        left,right=stamp(t0),stamp(t1)
        interval=[r for r in events if left<r.api_ns<=right]
        stable_n=sum(r.plain for r in interval)
        noise=len(interval)-stable_n
        a,first=reach(events,left)
        b,last=reach(events,right)
        if a!="known" or b!="known":
            kind="unavailable-cutoff"
        elif stable_n>LOCK["max_stable_changes_per_window"] or noise>LOCK["max_prerelease_or_build_noise_per_window"]:
            kind="noise-floor-miss"
        else:
            kind="changed" if first.version!=last.version else "stable"
            need((kind=="stable" and stable_n==0) or (kind=="changed" and stable_n>0 and
                  left<last.api_ns<=right),"window-witness-inconsistent")
        result.append({"time_bin":w,"kind":kind,"left_typed_status":a,"right_typed_status":b,
                       "stable_intervening":stable_n,"nonplain_noise":noise,
                       "bounded_stable_absent":stable_n==0,
                       "crate_already_born_by_left_cutoff":born<=left})
    return {"earliest_retained_dual_clock":events[0].index_ns is not None,
            "missing_old_clock_rows":sum(e.index_ns is None for e in events),"retained_rows":len(events),
            "windows":result}


def panel_verdict(set_of_cases):
    tally={}
    for label in ("stable","changed"):
        by_bin=Counter()
        group_count=0
        for case in set_of_cases:
            wins=[w["time_bin"] for w in case["windows"] if w["kind"]==label]
            group_count+=bool(wins)
            by_bin.update(wins)
        total=sum(by_bin.values())
        top=max(by_bin.values(),default=0)
        numerator,denominator=LOCK["max_time_bin_share"]
        passed=(group_count>=LOCK["min_independent_components_per_class_per_panel"] and
                len(by_bin)>=LOCK["min_time_bins_per_class_within_panel"] and total>0 and
                top*denominator<=total*numerator)
        tally[label]={"components":group_count,"pairs_by_bin":dict(sorted(by_bin.items())),"pairs":total,"passed":passed}
    return {"classes":tally,"passed":all(x["passed"] for x in tally.values())}
