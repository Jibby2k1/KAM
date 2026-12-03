"""Project exact prior document, inventory, and question identities from named local records."""

from collections import Counter, defaultdict
from csv import DictReader, reader
import gzip
from hashlib import sha256
import io
import json
import re
import unicodedata
from urllib.parse import parse_qs, unquote, urlsplit
from zipfile import ZipFile

from qualify_e641 import canonical, digest, text_key

WTQ = "ab192ea3849e1c3712f223b1f9db66ac81f7e1e512f5b40986a44a3e673af4e3"
TABVER = {
    "4bf3f14fb6580e48a20cac1c4779a42c113e1f1807edfc2d7cc61e795d1197bd",
    "182cc28a30bf041b3edb1132415ccfe3f9898ed82bbbfb8d5f600d414d9b8f9d",
}
TABFACT = "3a33bbc87b87939cbf6a86761a8920bdd55dc1ffa0a26b4dc6088c5542a47f41"
TWOWIKI_DEV = "408e2dbb28edc6c8b9ca3ba0c94d4fc7bf17ffb923766593a3a7f546ab4cba59"
TWOWIKI_TRAIN = "a0f464f1604edf40ad990b605c61c03d56911c106d09ad32becf6afcf3201d52"
ORACLE_PARENT = "7958b47467b0e386f2e2ea66fd215f9f06f37f25d2e77da6f2e4f29dff4c0aa1"
TWOWIKI_ID = re.compile(r"(?<![a-f0-9])[a-f0-9]{32}(?![a-f0-9])")
SHA = re.compile(r"[a-f0-9]{64}\Z")
ANCHOR = re.compile(r"_(?:table|cell|header_cell|sentence|list)_\d+(?=_|$)")
TITLE_FIELDS = {"title", "titles", "page_title", "article_title", "endpoint_title", "evidence_title", "supporting_titles"}
TITLE_HASHES = {"title_sha256", "premise_title_sha256", "foil_title_sha256", "support_title_sha256",
                "evidence_title_sha256", "title_hashes", "hotpot_title_hashes"}
QUESTION_HASHES = {"question_sha256", "question_fingerprint", "question_digest"}


def alnum_key(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text).split())


def alias_hashes(text):
    normalized = (text, alnum_key(text), " ".join(re.findall(r"\w+", text.casefold())))
    return {sha256(chunk.encode()).hexdigest() for chunk in normalized}


class Inventory:
    def __init__(self):
        self.keys = defaultdict(set)

    def add(self, label, value):
        if isinstance(value, (int, str)) and (key := (text_key(value) if isinstance(value, str) else str(value))):
            self.keys[label].add(key)

    def title(self, value):
        if isinstance(value, str) and value.strip():
            self.add("page-title", value.replace("_", " "))

    def bank(self, rows):
        if not isinstance(rows, list) or len(rows) < 2 or not all(isinstance(row, list) for row in rows):
            return
        width = len(rows[0])
        if width < 2 or any(len(row) != width for row in rows):
            return
        if not all(cell is None or type(cell) in (str, int, float) for row in rows for cell in row):
            return
        header, *body = [tuple(text_key(str(cell)) if cell is not None else None for cell in row) for row in rows]
        self.add("ordered-bank", digest((header, body)))
        self.add("row-permuted-bank", digest((header, sorted(body, key=canonical))))

    def overlap(self, aliases):
        matched = set()
        for label, value in aliases:
            value = text_key(value)
            if value in self.keys[label]:
                matched.add(label)
            hash_label = label + "-sha256"
            if label in {"question", "page-title"} and alias_hashes(value) & self.keys[hash_label]:
                matched.add(hash_label)
        return matched

    def url(self, value):
        if not isinstance(value, str) or not value:
            return
        parsed = urlsplit(value)
        if not parsed.hostname or not parsed.hostname.endswith("wikipedia.org"):
            return
        if parsed.path.startswith("/wiki/"):
            self.title(unquote(parsed.path.removeprefix("/wiki/")))
        query = parse_qs(parsed.query)
        for ident in query.get("curid", []):
            if ident.isdigit():
                self.add("page-id", ident)
        for title in query.get("title", []):
            self.title(title)

    def inspect(self, record):
        if isinstance(record, dict):
            for field, value in record.items():
                values = value if isinstance(value, list) else [value]
                for item in values:
                    if field in TITLE_FIELDS:
                        self.title(item)
                    elif field in TITLE_HASHES and isinstance(item, str) and SHA.fullmatch(item):
                        self.add("page-title-sha256", item)
                    elif field in QUESTION_HASHES and isinstance(item, str) and SHA.fullmatch(item):
                        self.add("question-sha256", item)
                    elif field in {"question", "claim", "utterance"}:
                        self.add("question", item)
                    elif field in {"id", "ids", "_id", "source_id", "source_ids", "table_id"}:
                        self.add("id", item)
                    elif field in {"page_id", "curid"}:
                        self.add("page-id", item)
                    elif field in {"url", "page_url"}:
                        self.url(item)
                if isinstance(value, (dict, list)):
                    self.inspect(value)
        elif isinstance(record, list):
            for item in record:
                self.inspect(item)


def wtq(path, inventory):
    with ZipFile(path) as archive:
        count = 0
        for name in archive.namelist():
            if re.search(r"/page/[0-9]+-page/[0-9]+\.json\Z", name):
                meta = json.loads(archive.read(name))
                inventory.title(meta["title"])
                inventory.url(meta["url"])
                # The WTQ metadata `id` denotes a table index within a source slice, not a Wikipedia page ID.
                count += 1
            elif re.search(r"/csv/[0-9]+-csv/[0-9]+\.csv\Z", name):
                with io.TextIOWrapper(archive.open(name), encoding="utf-8-sig", newline="") as stream:
                    inventory.bank(list(reader(stream)))
            elif re.search(r"/data/[^/]+\.tsv\Z", name):
                with io.TextIOWrapper(archive.open(name), encoding="utf-8-sig", newline="") as stream:
                    for row in DictReader(stream, delimiter="\t"):
                        inventory.add("question", row.get("utterance"))
        if count != 2108:
            raise ValueError("Unexpected WTQ page count")


def tabver(path, inventory):
    n = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            inventory.add("question", row["claim"])
            for entries in ("table_evidence", "sentence_evidence", "list_evidence"):
                for evidence in row.get(entries, []):
                    if not isinstance(evidence, dict):
                        continue
                    identifier = evidence.get("id", "")
                    if isinstance(identifier, str) and (parts := ANCHOR.split(identifier, maxsplit=1)) and len(parts) > 1:
                        inventory.title(parts[0])
                    if entries == "table_evidence":
                        inventory.bank(evidence.get("content"))
            n += 1
    if not n:
        raise ValueError("Empty TabVer archive")
    return n


def tabfact(path, inventory):
    article_map = json.loads(path.read_bytes())
    if len(article_map) != 15807:
        raise ValueError("Unexpected TabFact table catalog count")
    for name, pair in article_map.items():
        if len(pair) != 2:
            raise ValueError("Invalid TabFact page binding")
        inventory.add("id", name)
        inventory.url(pair[1])


def earlier_twowiki(path, inventory, earlier_ids, *, all_rows=False):
    import pyarrow.parquet as pq

    archive = pq.ParquetFile(path)
    legacy = "_id" in archive.schema_arrow.names
    identifier = "_id" if legacy else "id"
    matching = set()
    for batch in archive.iter_batches(batch_size=1024, columns=[identifier, "question", "context"]):
        for row in batch.to_pylist():
            identity = row[identifier]
            if not all_rows and identity not in earlier_ids:
                continue
            matching.add(identity)
            inventory.add("id", identity)
            inventory.add("question", row["question"])
            if legacy:
                titles = [title for title, _ in json.loads(row["context"])]
            else:
                titles = row["context"]["title"]
            for title in titles:
                inventory.title(title)
    return matching


def load_prior(args, file_sha):
    inventory = Inventory()
    sources = defaultdict(list)
    if file_sha(args.reserve_wtq) != WTQ or file_sha(args.reserve_tabfact) != TABFACT:
        raise ValueError("Pinned WTQ or TabFact source reservation mismatch")
    wtq(args.reserve_wtq, inventory)
    tabfact(args.reserve_tabfact, inventory)
    sources["WTQ/SQUALL complete source archive"].append(WTQ)
    sources["TabFact complete table-to-page catalog"].append(TABFACT)
    if {file_sha(path) for path in args.reserve_tabver} != TABVER or len(args.reserve_tabver) != 2:
        raise ValueError("Both pinned FEVEROUS/TabVer reservations are required")
    tabver_rows = 0
    for path in args.reserve_tabver:
        tabver_rows += tabver(path, inventory)
        sources["FEVEROUS/TabVer full table and claim carriers"].append(file_sha(path))
    pins = set()
    for path in args.reserve:
        pin = file_sha(path)
        if pin in pins:
            continue
        pins.add(pin)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as source:
            contents = source.read()
            for identifier in TWOWIKI_ID.findall(contents):
                inventory.add("id", identifier)
            if path.suffix == ".txt":
                for item in contents.splitlines():
                    inventory.add("id", item.strip())
            else:
                inventory.inspect(json.loads(contents))
    sources["named earlier question/document reservation artifacts"] = sorted(pins)
    for path, expected in ((args.reserve_oracle_parent, ORACLE_PARENT), (args.reserve_twowiki_dev, TWOWIKI_DEV),
                           (args.reserve_twowiki_train, TWOWIKI_TRAIN)):
        if file_sha(path) != expected:
            raise ValueError("Pinned archived 2Wiki reservation mismatch")
    oracle_parent = json.loads(args.reserve_oracle_parent.read_bytes())
    oracle_ids = {case["id"] for case in oracle_parent["fixture"]["8192"]["questions"]}
    if len(oracle_ids) != 128 or oracle_parent["source_sha256"] != TWOWIKI_DEV:
        raise ValueError("Archived 8K oracle panel does not bind to the pinned publisher data")
    ids = inventory.keys["id"].copy()
    dev = earlier_twowiki(args.reserve_twowiki_dev, inventory, ids, all_rows=True)
    previous_train = earlier_twowiki(args.reserve_twowiki_train, inventory, ids)
    if len(dev) != 12576 or not oracle_ids <= dev or not previous_train:
        raise ValueError("Incomplete archived source reconstruction "
                         f"(dev={len(dev)}, oracle={len(oracle_ids & dev)}, prior train={len(previous_train)})")
    sources["2Wiki official development, all archived oracle IDs, and previously used training IDs"].extend(
        (ORACLE_PARENT, TWOWIKI_DEV, TWOWIKI_TRAIN))
    return inventory, {"source_sha256": {key: sorted(items) for key, items in sources.items()},
                       "projected_keys": dict(Counter({label: len(values) for label, values in inventory.keys.items()})),
                       "tabver_claim_rows": tabver_rows, "archived_oracle_cases_resolved": len(oracle_ids),
                       "twowiki_dev_cases_reserved": len(dev), "known_twowiki_train_cases_reserved": len(previous_train)}
