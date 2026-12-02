"""Count PG-19 fixed publisher IDs against historical source registries without book texts."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import file_digest
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import re
from unicodedata import normalize
from urllib.parse import urlsplit

AUTHOR_RECEIPT="b7db6a44c2123c78235bac530787c1bbeacb8a2ae479e3169bc8ee4862816726"
E160_CODE="f63c5a98bdf63399a98eb47fba7d703e56d4e0b69315b55716881c1228c73f68"
E160_CATALOG="d0e03059356bd8351c9c75d5705b490ad342791995d4291b44296f07b7adab67"
E176_RECEIPT="30ead723261ecae5299ae77369cf831ffe59fe0a09e095c96c0a237b87a4e678"
E176_CATALOG="f2d3d85aad8a137eaeb62848a28d3a0b65632ce4c6ba8ddf208c530789eb0809"
BY=re.compile(r"\s+by\s+",re.I)
FICTION_HINT=re.compile(r"\b(?:a novel|a romance|fiction|short stories|fairy tales|tales)\b",re.I)


def need(value,message):
    if not value:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def verify(path,pin):
    need(digest(path)==pin,"Metadata body pin differs")
    return path


def check(path,pin):
    return json.loads(verify(path,pin).read_bytes())


def old_maps(args):
    base=args.e160
    path=verify(base/"source_catalog.py",E160_CODE)
    spec=spec_from_file_location("old_e160_source_registry",path)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    windows,pins,counts=module.reserve(args.archive)
    e160=check(base/"private-source-v1/cached-catalog.json",E160_CATALOG)
    need(e160["prior_span_manifest_sha256"]==pins,"Same six original source-only reservations did not reproduce")
    e160_ids={Path(obj["object_name"]).stem for seq in e160["catalog"].values() for obj in seq}
    size_check=check(args.e176/"metadata-v2/metadata-receipt.json",E176_RECEIPT)
    vintage=check(args.e176/"metadata-v2/pg19-candidates-private.json",E176_CATALOG)
    e176_ids={Path(item["name"]).stem for role in vintage.values() for rows in role.values() for item in rows}
    need(size_check["pg19"]["private_immutable_candidate_roster_sha256"]==E176_CATALOG and
         len(e176_ids)==304 and len(e160_ids)==246 and len(e160["catalog"]["held"])==100
         and {k:sum(len(v) for v in rows.values()) for k,rows in vintage.items()}=={
         "fit":144,"development":48,"held":112},"Prior acquired/reserve candidate denominator differs")
    extra=set()
    for path in module.CACHE_DIR:
        for f in (args.archive/path).glob("**/*.txt"):
            if f.stem.isdigit():
                extra.add(f.stem)
    base_ids=set(windows)|e160_ids|e176_ids
    return {"known":base_ids|extra,"registered_prior_span_ids":set(windows),"E160_complete_catalog":e160_ids,
            "E176_complete_candidate_roster":e176_ids,"additional_observed_prose_object_filenames_excluded":extra-base_ids,
            "six_pins":pins}


def folded(s):
    return " ".join(re.sub(r"[^\w\s]+"," ",normalize("NFKC",s).casefold()).split())


def labels(text):
    # A short publisher display string is not a bibliographic author/genre field.
    parts=BY.split(text)
    return folded(parts[0] if len(parts)==2 else text),folded(parts[-1]) if len(parts)==2 else ""


def run(args):
    envelope=check(args.publisher/"author-metadata-receipt.json",AUTHOR_RECEIPT)
    need(envelope["status"]=="complete" and not envelope["book_or_benchmark_archive_body_opened"],
         "Complete publisher object metadata census required")
    meta=envelope["publisher_receipts"]
    books={}
    mismatch=0
    with verify(args.publisher/"author-metadata-private.csv",meta["author_bibliographic_file"]["complete_metadata_csv_sha256"]).open() as f:
        for row in csv.reader(f):
            idx,display,year,url=row
            u=urlsplit(url)
            if not (u.scheme in ("http","https") and u.netloc in ("gutenberg.org","www.gutenberg.org")
                    and u.path.rstrip("/").rsplit("/",1)[-1]==idx and not u.query):
                mismatch+=1
            need(idx.isdigit() and idx not in books and year.isdigit(),"Missing or duplicate exact publisher book/edition identifier")
            books[idx]=(display,int(year),u.path)
    all_ids={}
    union=set()
    for phase,n in (("train",28602),("validation",50),("test",100)):
        obj=check(args.publisher/f"author-{phase}-objects-private.json",meta[phase]["metadata_sha256"])
        current={Path(item["name"]).stem:int(item["size"]) for item in obj}
        need(len(current)==len(obj)==n and not current.keys()&union,"Publisher split or source name overlap")
        all_ids[phase]=current
        union.update(current)
    need(union==books.keys() and not mismatch,"Exact author ID join or original catalog ID authority changed")
    prior=old_maps(args)
    known=prior["known"]
    reserved_titles=set()
    reserved_credit=set()
    for k in known&books.keys():
        title,credit=labels(books[k][0])
        reserved_titles.add(title)
        if credit:
            reserved_credit.add(credit)
    train=all_ids["train"]
    band={k for k,size in train.items() if 150000<=size<=300000}
    fresh_ids=band-known
    fresh_title={k for k in fresh_ids if labels(books[k][0])[0] not in reserved_titles}
    one_exact_credit=set()
    year_valid_count=0
    explicit_title_hints=0
    exact_folded_as_seen=set()
    for k in fresh_title:
        display,year,_=books[k]
        year_valid_count+=int(year<1919)
        exact_folded_as_seen.add(labels(display)[0])
        title,by=labels(display)
        if by and by not in reserved_credit:
            one_exact_credit.add(by)
        explicit_title_hints+=int(bool(FICTION_HINT.search(display)))
    return {"study":"e205-publisher-title-id-capacity-only-v1",
            "source_gate":"metadata-author-and-narrative-qualification-pending",
            "publisher_rows_joined_exact_object_id":len(union),
            "publisher_path_identity_mismatches":mismatch,
            "publisher_author_train_book_count":len(train),"fixed_150k_300k_author_train_band":len(band),
            "exact_size_band_old_id_exclusions":len(band&known),
            "exact_size_band_remaining_unreserved_ids":len(fresh_ids),
            "remaining_after_display_title_collision":len(fresh_title),
            "distinct_normalized_display_title_values_in_that_pool":len(exact_folded_as_seen),
            "metadata_publication_year_before_1919_in_that_pool":year_valid_count,
            "human_unverified_display_credit_strings_after_exact_prior_credit_string_exclusion":len(one_exact_credit),
            "optional_title_phrase_diagnostic_rows_not_a_genre_test":explicit_title_hints,
            "candidate_roster_required":304,"final_held_component_floor":192,
            "structural_upper_bound_above_gate":len(exact_folded_as_seen)>=304,
            "historical_source_id_counts":{k:len(v) for k,v in prior.items() if isinstance(v,set)},
            "historical_source_excluded_train_ids_available_in_release":len(known&train.keys()),
            "historic_authoritative_six_manifest_sha256":prior["six_pins"],
            "official_test_ids_already_in_E160_candidate_reserve":len(all_ids["test"].keys()&prior["E160_complete_catalog"]),
            "official_test_strict_novel_ids_after_registered_exclusions":len(all_ids["test"].keys()-known),
            "official_Gutenberg_catalog_header_status":503,
            "independent_genre_author_edition_alias_authority_verified":False,"LAMBADA_book_ids_available":False,
            "raw_titles_book_rows_or_held_memberships_written":False,"publisher_book_bodies_or_model_outcomes_opened":False,
            "metadata_receipt_sha256":AUTHOR_RECEIPT,"complete_E160_catalog_sha256":E160_CATALOG,"complete_E176_catalog_sha256":E176_CATALOG,
            "code_sha256":digest(Path(__file__))}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("publisher","e160","e176","archive","output"):
        p.add_argument("--"+name,required=True,type=Path)
    args=p.parse_args()
    data=run(args)
    with args.output.open("x") as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print({k:v for k,v in data.items() if k in ("exact_size_band_remaining_unreserved_ids","remaining_after_display_title_collision",
        "distinct_normalized_display_title_values_in_that_pool","official_test_strict_novel_ids_after_registered_exclusions")})
