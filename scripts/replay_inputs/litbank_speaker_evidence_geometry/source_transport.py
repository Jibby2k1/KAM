"""Lock and fetch only development artifact triples from the pinned LitBank source."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha1
import json
from pathlib import Path, PurePosixPath
import re
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from freeze_roster import COMMIT, PROTOCOL, digest, exact, write


ROSTER="c74c0f31e0f2520a256ee849197b6e4ba1f881007873393e06a8eb5610458262"
FIRST_LOCK="bd53c9e96e39502b69ebc9248c0fb64fbd7c98ac1559f7a3ae27b1ef0d756743"
LIMIT=12_000_000
METADATA_CAP=300_000
API="https://api.github.com/repos/dbamman/litbank/git/trees/"
RAW=f"https://raw.githubusercontent.com/dbamman/litbank/{COMMIT}/"
AGENT="KAMSourceAuditBot/2.0 (https://github.com/Jibby2k1/KAM/issues)"
HEX=re.compile(r"[0-9a-f]{40}\Z")
ID=re.compile(r"^([1-9][0-9]*)(?:_|\.|$)")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


class Transport:
    def __init__(self, used=0):
        self.client=build_opener(NoRedirect())
        self.used=used
        self.requests=0

    def get(self,url,maximum):
        cap=min(maximum,LIMIT-self.used)
        require(cap>0,"Frozen source byte cap reached")
        with self.client.open(Request(url,headers={"User-Agent":AGENT,"Accept-Encoding":"identity"}),timeout=18) as r:
            size=r.headers.get("Content-Length")
            require(r.status==200 and r.geturl()==url and (size is None or 0<int(size)<=cap),"Unexpected official transport sizing or redirect")
            result=r.read(cap)
        self.used+=len(result)
        self.requests+=1
        require(bool(result) and (len(result)<cap if size is None else len(result)==int(size)),"Capped or incomplete original source")
        return result

    def tree(self,pin):
        require(bool(HEX.fullmatch(pin)) and self.requests<8,"Invalid or excessive tree queries")
        raw=self.get(API+pin,METADATA_CAP)
        value=json.loads(raw)
        require(value["sha"]==pin and value["truncated"] is False,"Pinned direct tree incomplete")
        for item in value["tree"]:
            name=item["path"]
            require("/" not in name and name not in ("..",".") and bool(HEX.fullmatch(item["sha"])),"Non-direct Git tree entry")
        return value["tree"],digest(raw)


def roster(at):
    info=json.loads(exact(at/"roster-receipt.json",ROSTER))
    raw=json.loads(exact(at/"development-roster-private.json",info["nonce_salted_private_roster_sha256"]["development"]))
    require(raw["role"]=="development" and len(raw["families"])==12,"Freeze contained wrong development phase")
    return info,[x["selected_ebook_id"] for x in raw["families"]]


def lock_files(args):
    info,dev=roster(args.roster)
    t=Transport()
    visited={}

    def tree(prefix,pin):
        rows,proof=t.tree(pin)
        visited[prefix]={"git_tree_sha1":pin,"tree_body_sha256":proof,"entries":len(rows),
                         "suffix_counts":dict(Counter(PurePosixPath(r["path"]).suffix or "no-suffix" for r in rows if r["type"]=="blob")),
                         "child_tree_count":sum(r["type"]=="tree" for r in rows)}
        return rows

    top=tree("root",info["source_publisher_root_tree_sha1"])
    allowed_subtrees={"quotations":{"tsv","txt","text","tokenized"},"coref":{"tsv"}}
    inventory={}
    for name,subs in allowed_subtrees.items():
        child=[r for r in top if r["path"]==name and r["type"]=="tree"]
        require(len(child)==1,"Official quotation/coreference subtree absent")
        view=tree(name,child[0]["sha"])
        locations=[(name,view)]
        for r in view:
            if r["type"]=="tree" and r["path"] in subs:
                d=f"{name}/{r['path']}"
                locations.append((d,tree(d,r["sha"])))
        for d,view in locations:
            for r in view:
                if r["type"]=="blob":
                    item=ID.match(r["path"])
                    if item and item.group(1) in dev:
                        key=d+"/"+r["path"]
                        inventory[key]={"git_blob_sha1":r["sha"],"bytes":r["size"]}

    selected=[]
    misses=Counter()
    for book in dev:
        relevant=[p for p in inventory if ID.match(PurePosixPath(p).name).group(1)==book]
        q=[p for p in relevant if p.startswith("quotations/") and p.endswith(".tsv")]
        c=[p for p in relevant if p.startswith("coref/") and p.endswith(".tsv")]
        if len(q)!=1:
            misses["missing_or_ambiguous_quotation_tsv"]+=1
            continue
        if len(c)!=1:
            misses["missing_or_ambiguous_coreference_tsv"]+=1
            continue
        stem=PurePosixPath(q[0]).stem
        check_text=[p for p in relevant if p.startswith("quotations/") and PurePosixPath(p).name==stem+".txt"]
        if len(check_text)!=1:
            misses["missing_or_ambiguous_publisher_quotation_token_txt"]+=1
            continue
        chosen=dict(zip(("quotes","coreference","carrier"),(q[0],c[0],check_text[0]),strict=True))
        selected.append({"ebook_id":book,"artifacts":{k:{"path":p,**inventory[p]} for k,p in chosen.items()}})
    planned=sum(a["bytes"] for x in selected for a in x["artifacts"].values())
    require(t.used+planned<=LIMIT,"Pinned development set exceeds byte budget")
    args.output.mkdir(mode=0o700)
    pin=write(args.output/"development-files-private.json",{"selected":selected,"roster_sha256":ROSTER})
    out={"study":"kam-e223-source-triple-lock-v1","protocol_sha256":PROTOCOL,"roster_receipt_sha256":ROSTER,
         "publisher_commit_sha1":COMMIT,"licensed_source":"LitBank CC BY 4.0",
         "requested_direct_tree_metadata_only":t.requests,"tree_observations":visited,"direct_tree_metadata_bytes":t.used,
         "expected_chosen_development_works":len(dev),"exact_development_triples":len(selected),"geometry_floor":8,
         "prospective_exact_artifact_count":3*len(selected),"prospective_exact_source_body_bytes":planned,
         "strict_total_actual_read_cap_bytes":LIMIT,"triple_discovery_failures":dict(misses),
         "private_development_artifact_lock_sha256":pin,"source_annotations_opened":False,"held_author_roster_or_bodies_opened":False,
         "capable_of_geometry_floor":len(selected)>=8}
    print(write(args.output/"source-triple-lock.json",out))


def fetch(args):
    lock=json.loads(exact(args.files/"source-triple-lock.json",args.files_pin))
    require(lock["source_annotations_opened"] is False and lock["roster_receipt_sha256"]==ROSTER
            and lock["publisher_commit_sha1"]==COMMIT and lock["capable_of_geometry_floor"],"Source triple feasibility gate failed")
    frozen=json.loads(exact(args.files/"development-files-private.json",lock["private_development_artifact_lock_sha256"]))
    _,authorized=roster(args.roster)
    selected=frozen["selected"]
    require(frozen["roster_sha256"]==ROSTER and {w["ebook_id"] for w in selected}<=set(authorized)
            and len(selected)==lock["exact_development_triples"] and len(selected)>=8,"Triples outside exact development roster")
    t=Transport(lock["direct_tree_metadata_bytes"])
    args.output.mkdir(mode=0o700)
    captures=[]
    by_role=Counter()
    for i,work in enumerate(selected):
        require(set(work["artifacts"])=={"quotes","coreference","carrier"},"Wrong constrained triad")
        saved={}
        for kind,obj in work["artifacts"].items():
            from urllib.parse import quote
            path=obj["path"]
            prefix="coref/" if kind=="coreference" else "quotations/"
            suffix=".txt" if kind=="carrier" else lock.get("annotation_path_suffix",".tsv")
            require(path.startswith(prefix) and path.endswith(suffix) and len(set(PurePosixPath(path).parts)&{"..","."})==0
                    and ID.match(PurePosixPath(path).name).group(1)==work["ebook_id"] and 0<obj["bytes"]<=500_000,
                    "Invalid or out-of-scope exact source artifact")
            raw=t.get(RAW+quote(path,safe="/"),obj["bytes"]+1)
            require(len(raw)==obj["bytes"] and sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==obj["git_blob_sha1"],"Wrong immutable Git blob bytes")
            private_name=f"unit-{i:02d}-{kind}"
            with (args.output/private_name).open("xb") as f:
                f.write(raw)
            (args.output/private_name).chmod(0o600)
            saved[kind]={"private_filename":private_name,"body_sha256":digest(raw)}
            by_role[kind]+=len(raw)
        captures.append(saved)
    require(t.requests==lock["prospective_exact_artifact_count"] and sum(by_role.values())==lock["prospective_exact_source_body_bytes"],"Body count/size differs from lock")
    bodies=write(args.output/"development-body-index-private.json",{"bodies":captures})
    print(write(args.output/"capture-receipt.json",{"study":"kam-e223-first-author-phase-capture-v1",
          "triple_lock_sha256":args.files_pin,"roster_receipt_sha256":ROSTER,"publisher_commit_sha1":COMMIT,
          "work_triples":len(captures),"development_body_artifacts":t.requests,"development_annotation_and_token_stream_bytes":sum(by_role.values()),
          "actual_total_metadata_and_body_bytes":t.used,"artifact_bytes_by_role":dict(by_role),
          "development_body_index_private_sha256":bodies,"held_annotation_opened":False,
          "original_prose_or_whole_books_opened":False,"models_or_reader_scores_opened":False}))


def lock_ann(args):
    first=json.loads(exact(args.first_lock,FIRST_LOCK))
    require(first["source_annotations_opened"] is False and first["requested_direct_tree_metadata_only"]==5
            and first["triple_discovery_failures"]=={"missing_or_ambiguous_quotation_tsv":12},"Different extension disposition")
    _,dev=roster(args.roster)
    t=Transport(first["direct_tree_metadata_bytes"])
    inventories={}
    for path in ("quotations/tsv","coref/tsv"):
        ref=first["tree_observations"][path]
        rows,pin=t.tree(ref["git_tree_sha1"])
        require(pin==ref["tree_body_sha256"] and ref["suffix_counts"]=={".ann":100,".txt":100},"Pinned TSV directory interpretation changed")
        inventories[path]=rows
    selected=[]
    fails=Counter()
    for book in dev:
        found={}
        for role,path,suffix in (("quotes","quotations/tsv",".ann"),("carrier","quotations/tsv",".txt"),
                                 ("coreference","coref/tsv",".ann")):
            matches=[r for r in inventories[path] if r["type"]=="blob" and r["path"].endswith(suffix)
                     and (key:=ID.match(r["path"])) and key.group(1)==book]
            if len(matches)!=1:
                fails["missing_or_ambiguous_"+role]+=1
                break
            r=matches[0]
            if r["size"]==0:
                fails["empty_pinned_"+role]+=1
                break
            found[role]={"path":path+"/"+r["path"],"git_blob_sha1":r["sha"],"bytes":r["size"]}
        if len(found)!=3:
            continue
        if len({PurePosixPath(a["path"]).stem for a in found.values()})!=1:
            fails["discordant_publisher_file_stems"]+=1
            continue
        selected.append({"ebook_id":book,"artifacts":found})
    projected=sum(a["bytes"] for w in selected for a in w["artifacts"].values())
    require(t.requests==2 and t.used+projected<=LIMIT,"Metadata correction exceeded bounded main route")
    args.output.mkdir(mode=0o700)
    private=write(args.output/"development-files-private.json",{"selected":selected,"roster_sha256":ROSTER})
    print(write(args.output/"source-triple-lock.json",{"study":"kam-e223-locked-tabular-ann-triples-v1",
          "protocol_sha256":PROTOCOL,"publisher_commit_sha1":COMMIT,"roster_receipt_sha256":ROSTER,
          "original_filename_assumption_stop_sha256":FIRST_LOCK,"annotation_path_suffix":".ann",
          "publisher_tsv_format_reconfirmed_on_body_at_parse_time_required":True,
          "source_annotations_opened":False,"held_author_roster_or_bodies_opened":False,
          "expected_chosen_development_works":len(dev),"exact_development_triples":len(selected),
          "geometry_floor":8,"prospective_exact_artifact_count":3*len(selected),"prospective_exact_source_body_bytes":projected,
          "strict_total_actual_read_cap_bytes":LIMIT,"triple_discovery_failures":dict(fails),
          "requested_direct_tree_metadata_only":t.requests+first["requested_direct_tree_metadata_only"],
          "direct_tree_metadata_bytes":t.used,"capable_of_geometry_floor":len(selected)>=8,
          "private_development_artifact_lock_sha256":private}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="cmd",required=True)
    for name in ("lock","lock-ann","fetch"):
        part=subs.add_parser(name)
        part.add_argument("--roster",type=Path,required=True)
        part.add_argument("--output",type=Path,required=True)
        if name=="fetch":
            part.add_argument("--files",type=Path,required=True)
            part.add_argument("--files-pin",required=True)
        if name=="lock-ann":
            part.add_argument("--first-lock",type=Path,required=True)
    a=p.parse_args()
    try:
        {"lock":lock_files,"lock-ann":lock_ann,"fetch":fetch}[a.cmd](a)
    except HTTPError as e:
        raise SystemExit(f"Official source HTTP {e.code}") from None
    except (URLError,TimeoutError) as e:
        raise SystemExit(f"Official source transport problem: {type(getattr(e,'reason',e)).__name__}") from None
