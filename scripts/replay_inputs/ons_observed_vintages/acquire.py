#!/usr/bin/env python3
"""Acquire/check the closed source roster. Run metadata and native separately."""
import argparse
import calendar
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import build_opener, HTTPRedirectHandler, Request
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

BASE = "https://www.ons.gov.uk"
DATASET = "/economy/grossdomesticproductgdp/datasets/gdpmonthlyestimateuktimeseriesdataset"
BULLETIN = "/economy/grossdomesticproductgdp/bulletins/gdpmonthlyestimateuk/"
ROOT = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise ValueError("unlocked transport redirect")


class Download:
    def __init__(self, budget):
        self.budget = budget
        self.transferred = 0
        self.opener = build_opener(RejectRedirect())
        self.last_request = None

    def get(self, exact_url, path, per_object):
        if not exact_url.startswith(BASE + "/"):
            raise ValueError("URL outside official ONS")
        if path.exists():
            data = path.read_bytes()
            if not 0 < len(data) <= per_object:
                raise ValueError("unexpected cached file size")
            return data
        allowance = min(self.budget - self.transferred, per_object)
        if allowance <= 0:
            raise ValueError("acquisition budget exhausted")
        request = Request(exact_url, headers={"User-Agent": "KAM bounded ONS research replay"})
        if self.last_request is not None:
            time.sleep(max(3 - (time.monotonic() - self.last_request), 0))
        self.last_request = time.monotonic()
        try:
            response = self.opener.open(request, timeout=20)
        except HTTPError as exc:
            if exc.code == 429:
                raise RuntimeError(f"ONS throttled acquisition; Retry-After={exc.headers.get('Retry-After', 'unspecified')}") from None
            raise
        with response as handle:
            if handle.status != 200 or handle.geturl() != exact_url:
                raise ValueError("unexpected closed source response")
            announced = handle.headers.get("Content-Length")
            if announced is not None and not 0 < int(announced) <= allowance:
                raise ValueError("announced response exceeds budget")
            data = handle.read(allowance)
            self.transferred += len(data)
            if len(data) == allowance:
                raise ValueError("object reached hard budget cap")
            if not data or (announced is not None and int(announced) != len(data)):
                raise ValueError("empty or incomplete object")
        path.write_bytes(data)
        return data


def observed_archive(html):
    table_rows = {}
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.select("table"):
        headers = {" ".join(th.stripped_strings) for th in table.select("th")}
        if "Date superseded" not in headers:
            continue
        for tr in table.select("tr"):
            tds = [" ".join(td.stripped_strings) for td in tr.select("td")]
            if len(tds) != 3:
                continue
            date_cell = tds[2]
            if not re.fullmatch(r"[0-9]{1,2} [A-Za-z]+ [0-9]{4} [0-9]{2}:[0-9]{2}", date_cell):
                continue
            superseded = datetime.strptime(date_cell, "%d %B %Y %H:%M")
            links = {}
            for anchor in tr.select("a[href]"):
                href = anchor["href"]
                match = re.fullmatch(re.escape("/file?uri=" + DATASET) +
                                     r"/current/previous/v([0-9]+)/mgdp\.(csv|xlsx)", href)
                if match:
                    version, fmt = match.groups()
                    links[fmt] = (int(version), urljoin(BASE, href))
            table_rows.setdefault(superseded.date().isoformat(), []).append(
                (superseded.time().isoformat(timespec="minutes"), tds[1], links)
            )
    return table_rows


def dated_reference(month):
    year, num = month.split("-")
    return calendar.month_name[int(num)].lower() + year


def local_display(day):
    parsed = date.fromisoformat(day)
    return f"{parsed.day} {calendar.month_name[parsed.month]} {parsed.year}"


def metadata(design):
    bucket = ROOT / "metadata"
    bucket.mkdir(mode=0o700, exist_ok=True)
    budget = design["transfer_hard_cap_bytes"]
    download = Download(budget)
    per_object = design["metadata_per_object_hard_cap_bytes"]
    archive = download.get(design["archive"], bucket / "archive.html", per_object)
    archive_rows = observed_archive(archive)
    records = []
    for block in design["blocks"]:
        for birth, reference, superseded, version in block["editions"]:
            older, = archive_rows[birth]
            current, = archive_rows[superseded]
            local_time = design["release_local_time"]
            if older[:2] != (local_time, "Scheduled update/revision") or current[:2] != older[:2]:
                raise ValueError("unexpected legacy archive chronology")
            if {kind: number for kind, (number, _) in older[2].items()} != {"csv": version - 1, "xlsx": version - 1}:
                raise ValueError("edition did not follow preceding archive row")
            if {kind: number for kind, (number, _) in current[2].items()} != {"csv": version, "xlsx": version}:
                raise ValueError("closed edition does not match frozen design")
            end_slug = dated_reference(reference)
            release_url = BASE + "/releases/gdpmonthlyestimateuk" + end_slug + "timeseries"
            bulletin_url = BASE + BULLETIN + end_slug
            release = download.get(release_url, bucket / ("release-" + birth + ".html"), per_object)
            bulletin = download.get(bulletin_url, bucket / ("bulletin-" + birth + ".html"), per_object)
            release_soup = BeautifulSoup(release, "html.parser")
            bulletin_soup = BeautifulSoup(bulletin, "html.parser")
            release_tag = release_soup.select_one("[data-gtm-release-status]")
            date_ = local_display(birth)
            reference_year, reference_num = reference.split("-")
            title_end = calendar.month_name[int(reference_num)] + " " + reference_year
            release_head = " ".join(release_soup.select_one("h1").stripped_strings)
            bulletin_head = " ".join(bulletin_soup.select_one("h1").stripped_strings)
            if title_end + " time series" not in release_head or title_end not in bulletin_head:
                raise ValueError("dated publication title does not confirm reference month")
            release_markup_confirmed = (
                release_tag and release_tag.get("data-gtm-release-status") == "published"
                and release_tag.get("data-gtm-release-date") == birth.replace("-", "/")
                and release_tag.get("data-gtm-release-time") == local_time
            )
            readable = re.sub(r"\s+", " ", release_soup.get_text(" ", strip=True))
            if not re.search(re.escape("Released: " + date_) + r" 0?7:00\s*am\b", readable, re.I):
                raise ValueError("time-series release has unverified stated release date/time")
            if release_tag and not release_markup_confirmed:
                raise ValueError("visible and machine-readable release stamps disagree")
            bulletin_readable = re.sub(r"\s+", " ", bulletin_soup.get_text(" ", strip=True))
            if not re.search(re.escape("Release date: " + date_) + r"\b", bulletin_readable):
                raise ValueError("dated bulletin does not confirm release date")
            issued = datetime.fromisoformat(f"{birth}T{local_time}").replace(
                tzinfo=ZoneInfo(design["publisher_timezone"])
            )
            records.append({
                "block": block["name"],
                "reference_through": reference,
                "publisher_time": issued.isoformat(),
                "release_utc": issued.astimezone(timezone.utc).isoformat(),
                "superseded_publisher_date": superseded,
                "closed_version": version,
                "release_page": {
                    "url": release_url, "sha256": digest(release), "bytes": len(release),
                    "machine_readable_stamp_agrees": bool(release_markup_confirmed),
                },
                "bulletin_page": {"url": bulletin_url, "sha256": digest(bulletin), "bytes": len(bulletin)},
                "native_urls": {kind: url for kind, (_, url) in sorted(current[2].items())},
            })
    bytes_ = len(archive) + sum(r[k]["bytes"] for r in records for k in ("release_page", "bulletin_page"))
    write_json(ROOT / "metadata-receipt.json", {
        "protocol": design["protocol"], "acquisition_stage": "native unopened",
        "design_sha256": digest((ROOT / "design.json").read_bytes()),
        "prose_protocol_sha256": digest((ROOT / "PROTOCOL.md").read_bytes()),
        "acquisition_code_sha256": digest(Path(__file__).read_bytes()),
        "archive_page": {"url": design["archive"], "bytes": len(archive), "sha256": digest(archive)},
        "metadata_total_bytes": bytes_, "editions": records,
    })
    print(f"Confirmed {len(records)} dated ONS releases and {len(records)*2} closed links from {bytes_} metadata bytes.")


def native(design):
    pin = json.loads((ROOT / "pre-native-lock.json").read_bytes())
    state_path = ROOT / "metadata-receipt.json"
    if pin["inputs"]["metadata-receipt.json"] != digest(state_path.read_bytes()):
        raise ValueError("metadata bytes depart from locked design")
    for name, sha in pin["inputs"].items():
        if digest((ROOT / name).read_bytes()) != sha:
            raise ValueError("preregistration changed")
    state = json.loads(state_path.read_bytes())
    path = ROOT / "native-private"
    path.mkdir(mode=0o700, exist_ok=True)
    metadata_bytes = state["metadata_total_bytes"]
    budget = design["transfer_hard_cap_bytes"] - metadata_bytes
    download = Download(budget - sum(f.stat().st_size for f in path.iterdir() if f.is_file()))
    receipts = []
    for edition in state["editions"]:
        for kind, url in edition["native_urls"].items():
            version = edition["closed_version"]
            if url != BASE + "/file?uri=" + DATASET + f"/current/previous/v{version}/mgdp.{kind}":
                raise ValueError("unexpected closed source URL")
            name = f"v{version}.{kind}"
            data = download.get(url, path / name, design["native_per_object_hard_cap_bytes"])
            if (kind == "xlsx" and not data.startswith(b"PK\x03\x04")) or (
                kind == "csv" and not data.removeprefix(b"\xef\xbb\xbf").startswith(b'"Title"')
                and not data.startswith(b'Title,')
            ):
                raise ValueError("unexpected file signature")
            receipts.append({"name": name, "url": url, "bytes": len(data), "sha256": digest(data)})
    total = sum(o["bytes"] for o in receipts)
    if total + metadata_bytes > design["transfer_hard_cap_bytes"] or len(receipts) != 24:
        raise ValueError("acquisition volume violated")
    write_json(ROOT / "native-receipt.json", {
        "protocol": design["protocol"], "pre_native_lock_sha256": digest((ROOT / "pre-native-lock.json").read_bytes()),
        "metadata_bytes": metadata_bytes, "native_bytes": total,
        "total_bytes": total + metadata_bytes, "objects": receipts,
    })
    print(f"Acquired {len(receipts)} closed source objects, {total} native bytes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("metadata", "native"))
    args = parser.parse_args()
    plan = json.loads((ROOT / "design.json").read_text())
    (metadata if args.stage == "metadata" else native)(plan)
