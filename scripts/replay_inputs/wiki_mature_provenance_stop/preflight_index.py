"""Fetch only the fixed 2025 editorial promotion index's section/link metadata."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener
import json


BASE="https://en.wikipedia.org/w/api.php"
OLDID=1384307354
AGENT="KAMSourceAuditBot/2.0 (https://github.com/Jibby2k1/KAM/issues)"
MONTHS=("January","February","March","April","May","June","July","August","September","October","November","December")
COUNTS=(38,23,29,19,18,18,32,21,15,16,16,21)
CAP=250_000


class NoForward(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None


def sha(raw):
    return sha256(raw).hexdigest()


def save(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def require(ok,message):
    if not ok:
        raise ValueError(message)


def main(output):
    output.mkdir(mode=0o700)
    started=datetime.now(timezone.utc).isoformat()
    state=[]
    count=0
    attempt=0
    section_counts={}
    title_rows={}
    client=build_opener(NoForward())

    def request(label,**query):
        nonlocal count,attempt
        require(attempt<13 and count<CAP,"preflight request or response capacity exceeded")
        if attempt:
            sleep(1)
        url=BASE+"?"+urlencode(dict(action="parse",oldid=OLDID,maxlag=5,format="json",formatversion=2,**query))
        attempt+=1
        r=Request(url,headers={"User-Agent":AGENT,"Accept":"application/json","Accept-Encoding":"identity"})
        with client.open(r,timeout=18) as response:
            require(response.geturl()==url and response.headers.get_content_type()=="application/json",
                    "nonpublisher response while checking locked index")
            length=response.headers.get("Content-Length")
            remaining=CAP-count
            require(length is None or int(length)<=remaining,"publisher response declares excessive bytes")
            raw=response.read(remaining)
            count+=len(raw)
            require(raw and (len(raw)<remaining or (length is not None and int(length)==len(raw))),"publisher response cap")
        data=json.loads(raw)
        result=data.get("parse")
        require(isinstance(result,dict) and result.get("revid")==OLDID and
                 result.get("title")=="Wikipedia:Featured articles promoted in 2025",
                "publisher metadata did not attest the fixed source revision")
        require(set(result).isdisjoint({"wikitext","text","html","parsetree","headhtml"}),"article body found in metadata reply")
        state.append({"phase":label,"whole_response_sha256":sha(raw),"metadata_bytes":len(raw)})
        return result

    decision=None
    try:
        header=request("monthly-toc",prop="tocdata|revid")
        sections=header["tocdata"]["sections"]
        key_by_month={}
        for s in sections:
            label=s["line"]
            for m in MONTHS:
                if label==f"Promoted in {m} 2025":
                    require(m not in key_by_month and isinstance(s["index"],str),"duplicate promotion month")
                    key_by_month[m]=s["index"]
        require(set(key_by_month)==set(MONTHS),"incomplete publisher promotion section frame")
        for m,val in zip(MONTHS,COUNTS,strict=True):
            found=request("section-"+m,prop="links|revid",section=key_by_month[m])
            got=found["links"]
            titles=sorted({i["title"] for i in got if i["ns"]==0})
            section_counts[m]={"preflight_unique_main_namespace_seats":len(titles),"published_log_promotions":val}
            title_rows[m]=titles
        require(len(section_counts)==12 and all(v["preflight_unique_main_namespace_seats"]==v["published_log_promotions"]
                for v in section_counts.values()),"monthly promotion count discordance")
    except HTTPError as e:
        decision="official-HTTP-error-"+str(e.code)
    except URLError as e:
        decision="official-transport-"+type(e.reason).__name__
    except (ValueError, KeyError,TimeoutError) as e:
        decision=type(e).__name__ if isinstance(e,(KeyError,TimeoutError)) else str(e)
    private=save(title_rows)
    p=output/"private-main-title-metadata.json"
    with p.open("xb") as f:
        f.write(private)
    p.chmod(0o600)
    all_titles={t for rows in title_rows.values() for t in rows}
    q=[sum(len(title_rows.get(m,())) for m in MONTHS[i:i+3]) for i in range(0,12,3)]
    report={"study":"kam-mature-wikipedia-promotion-frame-v1","exact_source_revision":OLDID,
            "status":decision if decision else "promotion-metadata-frame-confirmed",
            "attempted_official_requests":attempt,"actual_metadata_bytes_read":count,"capture_started_utc":started,
            "section_counts":section_counts,"quarter_raw_seat_upper_bounds":q,"distinct_literal_title_count":len(all_titles),
            "all_source_identities_still_pending":True,"article_content_requests":0,"python_body_reads":0,"pg19_reads":0,"hpg_calls":0,
            "private_title_list_exported":False,"private_main_title_list_sha256":sha(private),
            "source_authority":"English Wikipedia editorial 2025 featured promotion register, fixed revision plus distinct monthly log counts",
            "article_registry_required_before_prescore":True,"metadata_receipts":state,
            "protocol_sha256":sha(Path(__file__).with_name("MATURE_WIKI_PROSPECTIVE.md").read_bytes())}
    with (output/"index-preflight.json").open("xb") as f:
        f.write(save(report))
    print(json.dumps({k:report[k] for k in ("status","attempted_official_requests","actual_metadata_bytes_read",
                     "quarter_raw_seat_upper_bounds","distinct_literal_title_count")},sort_keys=True))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    main(p.parse_args().output)
