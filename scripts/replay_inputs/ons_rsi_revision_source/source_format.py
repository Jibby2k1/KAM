#!/usr/bin/env python3
"""Independent RFC-4180 and direct Office XML readers for official ONS source."""
import calendar
import csv
from datetime import datetime
from decimal import Decimal
import posixpath
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def csv_tables(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield list(csv.reader(handle, strict=True))


def col_count(ref):
    letters = re.fullmatch(r"([A-Z]+)[1-9][0-9]*", ref).group(1)
    result = 0
    for letter in letters:
        result = result * 26 + ord(letter) - 64
    return result


def text_nodes(element):
    text_tag = f"{{{MAIN_NS}}}t"
    return "".join(part.text or "" for part in element.iter(text_tag))


def xlsx_tables(path):
    with ZipFile(path) as workbook:
        all_names = workbook.namelist()
        if len(all_names) != len(set(all_names)):
            raise ValueError("duplicate ZIP part name")
        if sum(info.file_size for info in workbook.infolist()) > 70_000_000:
            raise ValueError("expanded XLSX exceeds single-workbook scope")
        if "xl/sharedStrings.xml" in all_names:
            shared = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            shared_text = [text_nodes(node) for node in shared]
        else:
            shared_text = []
        book = ET.fromstring(workbook.read("xl/workbook.xml"))
        rel = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
        relationships = {
            node.attrib["Id"]: node.attrib["Target"]
            for node in rel.findall(f"{{{PKG_NS}}}Relationship")
        }
        for tab in book.findall(f".//{{{MAIN_NS}}}sheet"):
            target = relationships[tab.attrib[f"{{{REL_NS}}}id"]]
            resolved = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/" + target)
            xml = ET.fromstring(workbook.read(resolved))
            rows = []
            for sheet_row in xml.findall(f".//{{{MAIN_NS}}}row"):
                cells = []
                for cell in sheet_row:
                    if cell.tag != f"{{{MAIN_NS}}}c":
                        continue
                    column = col_count(cell.attrib["r"])
                    if column <= len(cells) or column > 8192:
                        raise ValueError("malformed workbook row positions")
                    cells.extend([""] * (column - len(cells) - 1))
                    value = cell.findtext(f"{{{MAIN_NS}}}v", "")
                    kind = cell.attrib.get("t", "n")
                    if kind == "s":
                        value = shared_text[int(value)]
                    if kind == "inlineStr":
                        value = text_nodes(cell)
                    if cell.find(f"{{{MAIN_NS}}}f") is not None:
                        raise ValueError("computed formula in publisher worksheet")
                    if kind not in {"s", "inlineStr", "str", "n", "d", "b", "e"}:
                        raise ValueError("unrecognized office table cell")
                    cells.append(value)
                rows.append(cells)
            yield rows


def canon(text):
    return " ".join(text.strip().split()).casefold()


def as_month(text):
    match = re.fullmatch(r"([1-2][0-9]{3})\s+([A-Za-z]{3,9})", text.strip())
    if match:
        year, month = match.groups()
        months = {
            name.casefold(): i for i, name in enumerate(calendar.month_abbr) if i
        } | {
            name.casefold(): i for i, name in enumerate(calendar.month_name) if i
        }
        if month.casefold() in months:
            return f"{year}-{months[month.casefold()]:02d}"
    match = re.fullmatch(r"([1-2][0-9]{3})-(0[1-9]|1[0-2])(?:-01(?:T00:00:00)?)?", text.strip())
    return "-".join(match.groups()) if match else None


def as_date(text):
    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%d-%b-%Y", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(text.strip(), fmt).date().isoformat()
        except ValueError:
            pass
    raise ValueError("unknown embedded release date syntax")


def as_exact(text):
    raw = text.strip()
    if raw == "":
        return None
    if re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", raw) is None:
        raise ValueError("malformed registered monthly value")
    value = Decimal(raw)
    if not value.is_finite():
        raise ValueError("non-finite registered monthly value")
    return value


def read_table(tables, series_ids, first_month=None):
    table = None
    for candidate in tables:
        for row in candidate:
            if series_ids <= set(row):
                if table is not None:
                    raise ValueError("multiple series-ID table declarations")
                table = candidate
    if table is None:
        raise ValueError("source format has no complete series-ID row")
    id_row, = [row for row in table if series_ids <= set(row)]
    cols = {code: id_row.index(code) for code in sorted(series_ids)}
    if any(id_row.count(code) != 1 for code in cols):
        raise ValueError("duplicated series IDs")
    declared = {}
    months = {}
    for row in table:
        if not row:
            continue
        label = canon(row[0])
        declared_month = as_month(row[0])
        if label in {"title", "source database id", "preunit", "unit", "release date", "next release", "base year", "index base"}:
            if label in declared:
                raise ValueError("duplicate registered header")
            declared[label] = {code: row[i].strip() if i < len(row) else "" for code, i in cols.items()}
        if declared_month is not None and (first_month is None or declared_month >= first_month):
            if declared_month in months:
                raise ValueError("duplicate monthly observation")
            months[declared_month] = {code: as_exact(row[i]) if i < len(row) else None for code, i in cols.items()}
    if not months:
        raise ValueError("no monthly row parsed")
    if "title" not in declared or any(not title for title in declared["title"].values()):
        raise ValueError("missing registered series title field")
    return declared, months
