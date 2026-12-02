"""Shared frozen custody and grammar for the annual CFR commissioning census."""
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import unicodedata


STUDY = "kam-e362-govinfo-annual-cfr-v1"
CENSUS = "kam-e370-four-annual-cfr-commissioning-census-v1"
PROTOCOL = "ce2802838d03d7b0c3c16b4f8460f94bfd567b440097dff026bbb254a6630958"
FRAME = "ec85be0ab3bc8191b031ed22d2398c7a5e1fb8afeb3ac7b0f17ddd9086d5f12d"
METADATA = "3ce1fb61e7c5e6bd3c372904089f2070cb832a44d9a070f084153d31bb31db55"
TRANSPORT = "d452fd4dd9557c126281cfd2d4ca47050a57ae425ba80c66a4a7e29ca47c2374"
XSD = "1f400461602beda201e902268cdab4df4d4c5af88f47bbb760f74a3415ac6ae2"
MAX_VOLUME = 8 << 20
COMMISSION_BUDGET = 19_286_004
ID_AUTH = "owner-local-E370-four-commissioning-identity-v2"
IDENTITY_V1 = "8dc96d6d16bea0c97d17d1fe2929450486aa990d71c0538084a31273f0047178"
CENSUS_AUTH = "owner-local-E370-four-commissioning-source-census"
HEX = re.compile(r"[a-f0-9]{64}\Z")
MONTHS = {name.casefold(): i for i, name in enumerate(
    ("January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"), 1)}


class Stop(ValueError):
    pass


def need(condition, code):
    if not condition:
        raise Stop(code)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(record):
    return (json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")


def unique(pairs):
    data = {}
    for key, value in pairs:
        need(key not in data, "duplicate-receipt-key")
        data[key] = value
    return data


def read_json(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique)


def private_read(path, cap, check=None, exact=None, permissions=True):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        need(stat.S_ISREG(info.st_mode) and (not permissions or
             (info.st_uid == os.getuid() and not info.st_mode & 0o077)) and 0 < info.st_size <= cap,
             "untrusted-owner-file")
        need(exact is None or info.st_size == exact, "frozen-object-length-mismatch")
        raw = handle.read(info.st_size + 1)
    need(len(raw) == info.st_size and (check is None or digest(raw) == check), "frozen-input-sha-or-length-mismatch")
    return raw


def seal(path, report):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        raw = encode(report)
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return digest(raw)


def fixed_roster(frame):
    targets = [(item["title"], item["volume"], item["native_hierarchy"], item["editions"])
               for item in frame["frames"] if item["role"] == "commissioning"]
    need([(title, volume, obj["id"], obj["kind"], obj["expected_agency_token"])
          for title, volume, obj, _ in targets] == [(13, 1, "I", "chapter", "Small Business Administration"),
                                                   (16, 1, "I", "chapter", "Federal Trade Commission")],
         "commissioning-frame-changed")
    return {row["package_id"]: {"edition_id": row["package_id"], "title": title, "volume": volume,
                               "chapter": info["id"], "agency": info["expected_agency_token"],
                               "revision": row["revision_as_of"]}
            for title, volume, info, editions in targets for row in editions}


def receipts(args):
    private_read(args.protocol, 64 << 10, PROTOCOL, permissions=False)
    frame = read_json(private_read(args.frame, 64 << 10, FRAME, permissions=False))
    roster = fixed_roster(frame)
    metadata = read_json(private_read(args.metadata, 1 << 20, METADATA, permissions=False))
    transport = read_json(private_read(args.transport, 1 << 20, TRANSPORT, permissions=False))
    xsd = private_read(args.xsd, 512 << 10, XSD, permissions=False)
    need(xsd.startswith(b'<?xml') and b'<xs:element name="CFRDOC">' in xsd, "official-XSD-root-schema-missing")
    need(metadata["status"] == "metadata-qualified" and metadata["commissioning_only"] is True and
         metadata["replication_requested"] is False and metadata["volume_application_bytes_opened"] == 0 and
         metadata["declared_total_xml_bytes"] == COMMISSION_BUDGET and metadata["volume_count"] == 4 and
         transport["status"] == "all_four_body_commitments_verified" and transport["metadata_sha256"] == METADATA and
         transport["content_released_or_parsed"] is False and transport["official_replication_requested"] is False and
         transport["requests_attempted"] == 4 and transport["redirects_followed"] == 0 and
         transport["verified_total_xml_bytes"] == COMMISSION_BUDGET, "commissioning-custody-receipt-not-qualified")
    meta, bodies = metadata["volume_metadata"], transport["verified_volumes"]
    need([r["edition_id"] for r in meta] == [r["edition_id"] for r in bodies] == list(roster) and
         sum(r["bytes"] for r in bodies) == COMMISSION_BUDGET, "exact-four-commissioning-objects-required")
    return [(roster[body["edition_id"]], body) for check, body in zip(meta, bodies, strict=True)
            if validate_metadata(check, body)]


def validate_metadata(check, body):
    need(type(body["bytes"]) is int and 0 < body["bytes"] <= MAX_VOLUME and
         body["bytes"] == check["length_bytes"] and body["modified_field"] == check["last_modified"] and
         HEX.fullmatch(body["sha256"]) is not None and str(body["capture_utc"]).endswith("+00:00"),
         "metadata-and-body-identity-mismatch")
    return True


def actual_volume(directory, spec, pin):
    return private_read(directory / (spec["edition_id"] + ".private.xml"), MAX_VOLUME,
                        pin["sha256"], exact=pin["bytes"])


def canonical(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


# An XML declaration is reserved grammar. The only admitted DTD syntax is one
# passive external CFRDOC identifier. Its identifier is never resolved or emitted.
PASSIVE = re.compile(rb"""<!DOCTYPE[ \t\r\n]+CFRDOC[ \t\r\n]+(?:
                        SYSTEM[ \t\r\n]+(?:"[^"\[\]<>&\x00]{1,256}"|'[^'\[\]<>&\x00]{1,256}')
                        |PUBLIC[ \t\r\n]+(?:"[^"\[\]<>&\x00]{1,256}"|'[^'\[\]<>&\x00]{1,256}')
                        [ \t\r\n]+(?:"[^"\[\]<>&\x00]{1,256}"|'[^'\[\]<>&\x00]{1,256}')
                        )[ \t\r\n]*>""", re.VERBOSE)


def lexical_security(raw):
    need(type(raw) is bytes and 0 < len(raw) <= MAX_VOLUME and b"\0" not in raw,
         "XML-size-or-encoding-outside-commissioning")
    need(b"<!ENTITY" not in raw, "XML-entity-declaration-forbidden")
    if b"<!DOCTYPE" not in raw:
        return False
    need(raw.count(b"<!DOCTYPE") == 1 and PASSIVE.search(raw) is not None, "XML-nonpassive-DTD-forbidden")
    return True


ROOT = ("CFRDOC",)
COVERS = {ROOT + ("FMTR", "TITLEPG"), ROOT + ("TITLEPG",)}
FRONT_AUX = {ROOT, ROOT + ("FMTR",), ROOT + ("FDSYS",)}
TITLE_PATHS = {ROOT + ("TITLE",), ROOT + ("REGTEXT", "TITLE")}
CHAPTER_PARENTS = ({ROOT, ROOT + ("REGTEXT",)} | TITLE_PATHS |
                   {p + ("SUBTITLE",) for p in TITLE_PATHS})
CHAPTER_PATHS = {p + ("CHAPTER",) for p in CHAPTER_PARENTS}
DATE_PATHS = {p + (tag,) for p in COVERS for tag in ("REVISED", "REV", "DATE")}
DATE_PATHS |= {p + (tag,) for p in (ROOT, ROOT + ("FMTR",)) for tag in ("REV", "REVISED")}
PROBE_DATES = DATE_PATHS | {p + ("DATE",) for p in FRONT_AUX}
TITLE_FIELDS = {p + ("TITLENUM",) for p in COVERS}
TITLE_FIELDS |= {p + ("CFRTITLE", "TITLEHD", "HD") for p in TITLE_PATHS}
TITLE_FIELDS |= {ROOT + ("FDSYS", "CFRTITLE"), ROOT + ("FDSYS", "CFRTITLETEXT")}
VOLUME_FIELDS = {p + ("VOL",) for p in COVERS | FRONT_AUX}
CHAP_FIELDS = {p + (tag,) for p in CHAPTER_PATHS for tag in ("HD", "AGENCY", "CHAPNO")}
CHAP_TOC_HD = {p + ("TOC", "TOCHD", "HD") for p in CHAPTER_PATHS}
CHAP_FIELDS |= CHAP_TOC_HD
DAY = re.compile(r"(?:(?P<iso>[0-9]{4}-[0-9]{2}-[0-9]{2})|(?P<month>[A-Za-z]+) "
                 r"(?P<day>[0-9]{1,2}),? (?P<year>[0-9]{4}))\.?\Z")
REV = re.compile(r"Revised as of\b\s*:?\s*(.*)\Z", re.I)
COVER_AS_OF = re.compile(r"As of\b\s*:?\s*(.+)\Z", re.I)
TITLE_ID = re.compile(r"(?:Title )?([0-9]{1,2})(?:\b(?:\s*[—–:-]\s*.*)?)\Z", re.I)
VOLUME_ID = re.compile(r"(?:Vol(?:ume)?\.? )?([0-9]{1,2})\Z", re.I)
CHAPTER_ID = re.compile(r"Chapter\s+([IVXLCDM]+)\b(?:\s*[—–:,-]\s*(.*))?\Z", re.I)
CHAPTER_BARE = re.compile(r"(?:Chapter\s+)?([IVXLCDM]+)\Z", re.I)
PART_ID = re.compile(r"Part\s+([0-9]+[A-Za-z]?)\b(?:\s*[—–:,-]\s*.*)?\Z", re.I)


def parse_date(text):
    m = DAY.fullmatch(text)
    if not m:
        return None
    try:
        if m["iso"]:
            return date.fromisoformat(m["iso"]).isoformat()
        return date(int(m["year"]), MONTHS[m["month"].casefold()], int(m["day"])).isoformat()
    except (KeyError, ValueError):
        return None


def edition_evidence(fields, expected):
    candidates = [r for r in fields if r[0] in DATE_PATHS]
    markers = sum(bool(REV.fullmatch(text)) for _, _, text in candidates)
    accepted = []
    unsupported = 0
    for path, _, text in candidates:
        rev = REV.fullmatch(text)
        if path[-1] in ("REV", "REVISED"):
            if rev and not rev[1]:
                continue
            code = parse_date(rev[1]) if rev else None
            if code is None:
                unsupported += 1
            else:
                accepted.append(code)
        else:
            cover_as_of = COVER_AS_OF.fullmatch(text) if path[:-1] in COVERS else None
            code = parse_date(rev[1] if rev else cover_as_of[1] if cover_as_of else text)
            if code is None:
                unsupported += 1
            else:
                accepted.append(code)
    return {
        "date_witnesses": len(accepted), "explicit_revised_as_of_markers": markers,
        "unparsed_designated_date_fields": unsupported, "mismatched_designated_date_fields":
            sum(observed != expected for observed in accepted),
        "revision_date_verified": bool(accepted) and not unsupported and set(accepted) == {expected},
    }


def title_volume_evidence(fields, spec):
    titles, volumes = [], []
    for path, _, text in fields:
        if path in TITLE_FIELDS:
            match = TITLE_ID.fullmatch(text)
            if match:
                titles.append(int(match[1]))
        if path in VOLUME_FIELDS:
            match = VOLUME_ID.fullmatch(text)
            if match:
                volumes.append(int(match[1]))
    return {
        "title_number_witnesses": len(titles), "mismatched_title_number_witnesses": sum(x != spec["title"] for x in titles),
        "explicit_volume_number_witnesses": len(volumes),
        "mismatched_volume_number_witnesses": sum(x != spec["volume"] for x in volumes),
        "title_verified": bool(titles) and set(titles) == {spec["title"]},
        "volume_reconciled": not volumes or set(volumes) == {spec["volume"]},
    }


def chapter_matches(fields, expected):
    chapters = {}
    for path, indexes, text in fields:
        if path in CHAPTER_PATHS:
            chapters.setdefault((path, indexes), [])
        elif path in CHAP_FIELDS:
            extent = 3 if path in CHAP_TOC_HD else 1
            kind = "LOCAL_TOC_HD" if extent == 3 else path[-1]
            chapters.setdefault((path[:-extent], indexes[:-extent]), []).append((kind, text))
    positive, mismatched, anchored_by_local_toc = set(), 0, 0
    agency = re.compile(r"(?<!\w)" + re.escape(expected["agency"]) + r"(?!\w)", re.I)
    for known, headers in chapters.items():
        direct_numbers = set()
        direct_agency = False
        toc_identified = []
        for tag, text in headers:
            if tag == "LOCAL_TOC_HD":
                label = CHAPTER_ID.fullmatch(text)
                if label:
                    toc_identified.append((label[1].upper(), bool(agency.search(text))))
                continue
            label = CHAPTER_BARE.fullmatch(text) if tag == "CHAPNO" else CHAPTER_ID.fullmatch(text) if tag == "HD" else None
            if label:
                direct_numbers.add(label[1].upper())
            direct_agency |= bool(agency.search(text)) and tag in ("AGENCY", "HD")
        wanted = expected["chapter"]
        direct = direct_numbers == {wanted} and direct_agency
        # Scope may be printed in this exact CHAPTER's own TOC/TOCHD/HD. It cannot
        # lend identity to a sibling body, and none of its sections enter the census.
        local_toc = (not direct_numbers or direct_numbers == {wanted}) and toc_identified == [(wanted, True)]
        if direct or local_toc:
            if direct and any(num != wanted or not declared for num, declared in toc_identified):
                mismatched += 1
                continue
            positive.add(known)
            anchored_by_local_toc += int(not direct)
        elif wanted in direct_numbers or any(num == wanted for num, _ in toc_identified):
            mismatched += 1
    return positive, {"body_chapter_candidates": len(chapters), "matching_scope_chapters": len(positive),
                      "matching_chapters_anchored_by_local_TOC_TOCHD_HD": anchored_by_local_toc,
                      "chapter_number_but_agency_or_conflict_failed": mismatched,
                      "declared_body_chapter_verified": len(positive) == 1 and not mismatched}
