"""Project available KAM source footprints into a private MAVEN reservation bank."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import unicodedata

import census_maven as maven


STUDY = "kam-maven-arg-history-projection-v1"
BASE_RECEIPT = "2e993055ece9cac121b44fb9ab174e0bb2e1723054b793b67054063c5df3ed88"
OLD_MANIFEST = "dddac15352a2af9ae9945ea727eaea71a2ae1b71670954eabe6e32efdee7a517"
NEW_MANIFEST = "7bd2b974717b2e4a1d9b0370b562de0c2f750d43ebd0874f5e3e0ef43eaba86d"
TWOWIKI_HELPER = "c06f3d0a499b96faf55b0caa5e943d7b26d089253afcb4f4a0601aa79e640778"
TWOWIKI = {
    "train": "a0f464f1604edf40ad990b605c61c03d56911c106d09ad32becf6afcf3201d52",
    "dev": "408e2dbb28edc6c8b9ca3ba0c94d4fc7bf17ffb923766593a3a7f546ab4cba59",
}
HOTPOT = (
    "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
    "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f",
)
HOTPOT_BASE = "0377e94074584241ac824b926fee62c4a707e85cde894666914e268760f8a8be"
HOTPOT_ADDITIONS = "178e56bc65d4e2841f09e4df40f06cf9288dc1e3d1fa43584ca7e54387d1aa32"
HOTPOT_ID_DOMAIN = b"kam-hotpot-hpg-metadata-id-v1\0"
HOTPOT_TITLE_DOMAIN = b"kam-hotpot-hpg-metadata-title-v1\0"
OPTIONAL = ("docred", "wikisql", "ropes")
CAP = 2_200_000
MAX_CONTEXTS = 700_000
PASSAGE_WIDTH, PASSAGE_STRIDE = 24, 12
DATASETS = ("hotpotqa", "twowiki", *OPTIONAL)
TWOWIKI_ARGS = ("twowiki_helper", "twowiki_repo", "twowiki_train", "twowiki_dev", "twowiki_receipt",
               "twowiki_old", "twowiki_supplement")
HOTPOT_ARGS = ("hotpot_base", "hotpot_additions", "hotpot_0", "hotpot_1")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bytes_at(path, pin, *, cap=256 * 2**20):
    with maven.regular(path, max_bytes=cap) as handle:
        content = handle.read()
    require(maven.digest(content) == pin, "source bytes differ from a frozen commitment")
    return content


def check_file(path, pin):
    with maven.regular(path, max_bytes=768 * 2**20) as handle:
        require(maven.file_sha(handle) == pin, "source file differs from a frozen commitment")


def raw_json(path, pin):
    return json.loads(bytes_at(path, pin))


def hash_title(title):
    name = " ".join(unicodedata.normalize("NFKC", title).casefold().replace("_", " ").split())
    return sha256(HOTPOT_TITLE_DOMAIN + sha256(name.encode()).digest()).hexdigest()


def hash_id(identity):
    return sha256(HOTPOT_ID_DOMAIN + identity.encode()).hexdigest()


def archived_title_keys(base, additions):
    require(base["study"] == "kam-hotpot-hpg-title-reservations-v1"
            and base["id_domain"] == HOTPOT_ID_DOMAIN[:-1].decode()
            and base["title_domain"] == HOTPOT_TITLE_DOMAIN[:-1].decode()
            and additions["study"] == "kam-hotpot-title-known-reservations-additions-v2"
            and additions["base_portable_sha256"] == HOTPOT_BASE, "Hotpot portable authority changed")
    result = []
    for field, extra, total in (("id_hashes", 484, 26_230), ("title_hashes", 32_530, 34_774)):
        x, y = base[field], additions[field]
        require(all(type(keys) is list and keys == sorted(set(keys)) and
                    all(maven.HASH.fullmatch(value) for value in keys) for keys in (x, y))
                and len(y) == extra and len(set(x).union(y)) == total and not set(x).intersection(y),
                "Hotpot membership sheet dimensions changed")
        result.append(set(x).union(y))
    return tuple(result)


@dataclass
class Footprints:
    banks: dict = field(default_factory=lambda: {key: set() for key in maven.HISTORY_KINDS})
    projected_documents: int = 0
    seen_pairs: set = field(default_factory=set)

    def create(self, kind, words):
        if words:
            self.banks[kind].add(maven.text_digest(" ".join(words)))

    def add(self, title, body=None):
        require(type(title) is str and (body is None or type(body) is str), "invalid archive document projection")
        title_words = maven.words(title)
        self.create("title", title_words)
        if body is None:
            return
        tokens = maven.words(body)
        if not tokens:
            return
        pair = (maven.text_digest(" ".join(title_words)), maven.text_digest(" ".join(tokens)))
        self.projected_documents += 1
        require(self.projected_documents <= MAX_CONTEXTS, "historical document projection exceeded its input budget")
        if pair in self.seen_pairs:
            return
        self.seen_pairs.add(pair)
        self.banks["body"].add(pair[1])
        self.banks["passage"].update(maven.text_digest(text) for text in maven.normalized_passages(body))
        last = len(tokens) - PASSAGE_WIDTH
        if last >= 0:
            starts = set(range(0, last + 1, PASSAGE_STRIDE)) | {last}
            for start in starts:
                self.create("passage", tokens[start:start + PASSAGE_WIDTH])
        require(sum(map(len, self.banks.values())) <= CAP, "historical fingerprint projection exceeded its output budget")

    def summary(self):
        return {"unique_fingerprints": {kind: len(data) for kind, data in self.banks.items()},
                "document_occurrences_with_body": self.projected_documents,
                "unique_title_body_pairs": len(self.seen_pairs)}


def context_documents(context, paired_field):
    for title, sentences in paired_field(context, ("title", "sentences")):
        require(type(title) is str and type(sentences) is list and all(type(text) is str for text in sentences),
                "unexpected publisher context title or sentence shape")
        yield title, " ".join(sentences)


def load_2wiki(args):
    helper_bytes = bytes_at(args.twowiki_helper, TWOWIKI_HELPER)
    spec = importlib.util.spec_from_file_location("_kam_maven_2wiki_authority", args.twowiki_helper)
    helper = importlib.util.module_from_spec(spec)
    sys.modules[helper.__name__] = helper
    exec(compile(helper_bytes, str(args.twowiki_helper), "exec"), helper.__dict__)
    scripts = args.twowiki_repo / "scripts/replay_inputs/llama_score_geometry_commission"
    for name in ("qualify_cross_source_fit", "qualify_cached_musique", "qualify_musique"):
        pin = helper.SOURCE_PINS[f"scripts/replay_inputs/llama_score_geometry_commission/{name}.py"]
        check_file(scripts / (name + ".py"), pin)
    sys.path.insert(0, str(scripts))
    old = importlib.import_module("qualify_cross_source_fit")
    for name in ("qualify_cross_source_fit", "qualify_cached_musique", "qualify_musique"):
        require(Path(sys.modules[name].__file__).resolve() == (scripts / (name + ".py")).resolve(),
                "a 2Wiki compatibility helper resolved outside the pinned source directory")
    original = helper.pinned_json(args.twowiki_receipt, BASE_RECEIPT)
    require(original["qualified"] is True and original["fit_qualified"] == 64
            and original["train_sha256"] == old.TRAIN_PIN == TWOWIKI["train"]
            and original["dev_sha256"] == old.DEV_PIN == TWOWIKI["dev"]
            and original["publisher_revision"] == old.REVISION, "frozen 2Wiki replay authority changed")
    prior = helper.ledger(args.twowiki_old, OLD_MANIFEST, helper.OLD_STUDY,
                          {"archive", "prior_ids", "retained_held", "retained_development"})
    supplement = helper.ledger(args.twowiki_supplement, NEW_MANIFEST, helper.SUPPLEMENT_STUDY,
                               {"archive", "identities", "prior_fit", "shifted_oracle_parent"})
    old_ids, archives, retained_held, retained_development = helper.prior_entries(prior, original)
    fit = helper.singleton(supplement, "prior_fit", original["fit_private_sha256"])
    helper.singleton(supplement, "shifted_oracle_parent", helper.ORACLE_PIN)
    require(len(archives) == 115 and len(supplement) == 19 and
            any(item.sha256 == helper.LIVE_RETRIEVAL_PIN for item in supplement), "archive roster changed")
    for item in (*prior, *supplement):
        check_file(item.path, item.sha256)
    return helper, old, original, old_ids, archives, retained_held, retained_development, fit, supplement


def publisher_2wiki(path, exposure, old, helper, bank, *, legacy):
    ids, questions = frozenset(exposure.ids), frozenset(exposure.questions)
    seen, matched, compositional = set(), set(), 0
    for row in old.publisher_rows(path):
        identity = row["id"]
        require(type(identity) is str and identity and identity not in seen, "duplicate or invalid publisher ID")
        seen.add(identity)
        keys = {old.content_id(row["question"])} if legacy else helper.question_keys(row["question"], old)
        if identity in ids or keys & questions:
            matched.add(identity)
            exposure.register(old.whole_row(row))
            for title, body in context_documents(row["context"], old.paired_field):
                bank.add(title, body)
        elif row["type"] == "compositional":
            compositional += 1
    return matched, compositional, len(seen)


def paragraph_rows(item, n):
    value = raw_json(item.path, item.sha256)
    require(set(value) == {"rows"} and len(value["rows"]) == n
            and len({row["id"] for row in value["rows"]}) == n, "an old paragraph roster changed")
    return value["rows"]


def exact_live_documents(item, bank, expected):
    rows = raw_json(item.path, item.sha256)
    require(type(rows) is list and len(rows) == expected and len({row["id"] for row in rows}) == expected,
            "archived Hotpot live cohort changed")
    for row in rows:
        titles, passages = row["titles"], row["passages"]
        require(type(titles) is list and type(passages) is list and len(titles) == len(passages) == 3,
                "archived Hotpot display lost a fixed document role")
        for title, passage in zip(titles, passages, strict=True):
            require(type(title) is str and type(passage) is str and passage.startswith(title + ". "),
                    "Hotpot live body does not decode with the pinned renderer prefix")
            bank.add(title, passage[len(title) + 2:])
    return 3 * expected


def project_old_role_bodies(item, bank):
    import gzip

    raw = bytes_at(item.path, item.sha256)
    data = json.loads(gzip.decompress(raw) if item.path.suffix == ".gz" else raw)
    cases, fillers = data["cases"], data["filler_bank"]
    require(type(cases) is list and cases and type(fillers) is list, "archived cases or fillers are missing")
    for case in cases:
        for role in ("earlier", "gold", "foil"):
            bank.add(case[role]["title"], case[role]["body"])
    for filler in fillers:
        bank.add(filler["title"], filler["body"])
    return 3 * len(cases), len(fillers)


def project_2wiki_and_archives(args, twowiki, hotpot, other, authority):
    helper, old, receipt, prior_ids, archives, retained_held, retained_dev, fit, supplement = authority
    exposure = old.Exposure()
    for item in (prior_ids, *sorted(archives, key=lambda row: row.sha256)):
        helper.old_receipt(item.path, item.sha256, old, exposure)
    require(len(exposure.ids) >= 10_000, "legacy expanded identifier scope was not recovered")
    dev, _, dev_size = publisher_2wiki(args.twowiki_dev, exposure, old, helper, twowiki, legacy=True)
    require(len(dev) == dev_size == receipt["prior_exposed_dev_rows"], "older 2Wiki dev exposure did not replay")
    retained = ((retained_held, "held"), (retained_dev, "development"))
    for item, role in retained:
        n = receipt["retained_roles"][role]["n"]
        helper.register_fit(item, old, exposure, n)
        for row in paragraph_rows(item, n):
            for doc in row["paragraphs"]:
                other.add(doc["title"], doc["paragraph_text"])
    train, compositional, train_size = publisher_2wiki(args.twowiki_train, exposure, old, helper, twowiki, legacy=True)
    expected = receipt["counts"]["fit"]
    require(len(train) == expected["previous_exposed_train_rows"]
            and compositional == expected["unexposed_compositional_train_rows"], "older 2Wiki train exposure did not replay")

    counts = Counter()
    for item in supplement:
        if item is fit:
            helper.register_fit(fit, old, exposure, receipt["fit_qualified"])
            for record in paragraph_rows(item, receipt["fit_qualified"]):
                for paragraph in record["paragraphs"]:
                    twowiki.add(paragraph["title"], paragraph["paragraph_text"])
            continue
        if item.role == "identities":
            helper.add_typed(item, exposure)
            continue
        helper.old_receipt(item.path, item.sha256, old, exposure)
        # The historical exposure matcher requires original hash schemes.
        helper.add_known_displayed_bodies(item, old, exposure)
        if item.sha256 == helper.LIVE_RETRIEVAL_PIN:
            counts["hotpot_live_display_occurrences"] += exact_live_documents(item, hotpot, 192)
        if item.sha256 == helper.LONG_HOTPOT_RAW_PIN:
            displayed, filler = project_old_role_bodies(item, hotpot)
            counts.update({"hotpot_long_display_occurrences": displayed, "hotpot_long_filler_occurrences": filler})
        if item.path.name in {"twowiki-raw.json", "twowiki-raw.json.gz"}:
            displayed, filler = project_old_role_bodies(item, twowiki)
            counts.update({"twowiki_direct_display_occurrences": displayed, "twowiki_direct_filler_occurrences": filler})
    later, _, after_size = publisher_2wiki(args.twowiki_train, exposure, old, helper, twowiki, legacy=False)
    require(train_size == after_size and train <= later and counts["hotpot_live_display_occurrences"] == 576,
            "supplement did not retain the earlier source scope and exact Hotpot display")
    return {"legacy_archives_authenticated": len(archives), "supplement_authorities_authenticated": len(supplement),
            "twowiki_dev_historical_id_or_question_matches": len(dev),
            "twowiki_train_historical_id_or_question_matches": len(train),
            "twowiki_train_after_supplement_id_or_question_matches": len(later),
            **dict(counts)}


def project_hotpot_member(path, reserved_ids, reserved_titles, bank):
    import pyarrow as pa
    import pyarrow.parquet as pq

    matched_ids, matched_titles, source_ids = set(), set(), set()
    table = pq.ParquetFile(path, pre_buffer=False)
    for batch in table.iter_batches(columns=["id", "context.title"], batch_size=512):
        for row in batch.to_pylist():
            require(set(row) == {"id", "context"} and set(row["context"]) == {"title"}
                    and type(row["id"]) is str and row["id"] not in source_ids,
                    "Hotpot metadata source row schema or identity changed")
            identity = row["id"]
            source_ids.add(identity)
            if hash_id(identity) in reserved_ids:
                matched_ids.add(identity)
            for title in row["context"]["title"]:
                key = hash_title(title)
                if key in reserved_titles:
                    bank.add(title)
                    matched_titles.add(key)
    require(len(source_ids) == table.metadata.num_rows, "Hotpot membership title pass missed rows")
    recovered = set()
    for batch in table.iter_batches(columns=["id", "context"], batch_size=512):
        identities = batch.column(batch.schema.get_field_index("id")).to_pylist()
        selected = [i for i, identity in enumerate(identities) if identity in matched_ids]
        if not selected:
            continue
        for row in batch.take(pa.array(selected, type=pa.int32())).to_pylist():
            recovered.add(row["id"])
            context = row["context"]
            require(set(context) == {"title", "sentences"}, "Hotpot body columns differ from publisher shape")
            for title, body in context_documents(context, lambda obj, keys: zip(*(obj[key] for key in keys), strict=True)):
                bank.add(title, body)
    require(recovered == matched_ids, "Hotpot body pass did not cover exactly the joined archive IDs")
    return {hash_id(identity) for identity in matched_ids}, matched_titles


def optional_fingerprints(specifications):
    banks, notes = {}, {}
    for dataset, path, stamp in specifications:
        require(dataset in OPTIONAL and dataset not in banks, "unexpected or repeated historical projection role")
        value = maven.pinned_json(Path(path), stamp, owner_only=True)
        require(set(value) == {"study", "dataset", "authorities_sha256", "fingerprints"} and
                value["study"] == STUDY and value["dataset"] == dataset and
                type(value["authorities_sha256"]) is list and value["authorities_sha256"] and
                len(set(value["authorities_sha256"])) == len(value["authorities_sha256"]) and
                all(type(key) is str and maven.HASH.fullmatch(key) for key in value["authorities_sha256"]),
                "optional history has no declared pinned authorities")
        fields = value["fingerprints"]
        require(type(fields) is dict and set(fields) == set(maven.HISTORY_KINDS) and
                all(type(items) is list and len(set(items)) == len(items)
                    and all(type(key) is str and maven.HASH.fullmatch(key) for key in items)
                    for items in fields.values()), "unexpected typed history fingerprint structure")
        require(sum(map(len, fields.values())) > 0, "empty optional history must instead be marked unavailable")
        banks[dataset] = {key: set(items) for key, items in fields.items()}
        notes[dataset] = {"coverage": "partial", "input_sha256": stamp, "authority_count": len(value["authorities_sha256"]),
                          "fields": {key: len(items) for key, items in fields.items()}}
    return banks, notes


def history_output(banks, optional):
    coverage = dict.fromkeys(DATASETS, "unavailable")
    coverage.update({"hotpotqa": "partial", "twowiki": "partial"})
    coverage.update(dict.fromkeys(optional, "partial"))
    merged = {key: sorted(set().union(*(bank[key] for bank in banks.values()))) for key in maven.HISTORY_KINDS}
    require(sum(map(len, merged.values())) <= CAP, "combined historical scope exceeds footprint budget")
    value = {"study": maven.STUDY, "fingerprints": merged, "coverage": coverage}
    maven.checked_history(value)
    return value


def dump_once(path, value):
    directory = path.parent.lstat()
    require(stat.S_ISDIR(directory.st_mode) and directory.st_uid == os.getuid() and
            stat.S_IMODE(directory.st_mode) == 0o700, "output directory must be owner-only")
    encoded = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode()
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(encoded)
    return maven.digest(encoded)


def check_members(required):
    require(len({path.resolve() for path, _ in required}) == len(required), "each source member needs a distinct path")
    for path, pin in required:
        check_file(path, pin)


def run_twowiki(args):
    required = ((args.twowiki_train, TWOWIKI["train"]), (args.twowiki_dev, TWOWIKI["dev"]))
    check_members(required)
    authority = load_2wiki(args)
    twowiki, hotpot, other = Footprints(), Footprints(), Footprints()
    replay = project_2wiki_and_archives(args, twowiki, hotpot, other, authority)
    check_members(required)
    return {"study": STUDY, "phase": "twowiki", "publisher_member_sha256": TWOWIKI,
            "membership_pins": {"twowiki_receipt": BASE_RECEIPT, "twowiki_older": OLD_MANIFEST,
                                "twowiki_supplement": NEW_MANIFEST},
            "banks": {name: {kind: sorted(values) for kind, values in footprint.banks.items()}
                      for name, footprint in (("twowiki", twowiki), ("hotpot_archives", hotpot), ("retained_other", other))},
            "replay_counts": replay,
            "projection_counts": {"twowiki": twowiki.summary(), "hotpot_archives": hotpot.summary(),
                                  "retained_roles_other": other.summary()}}


def run_hotpot(args):
    required = ((args.hotpot_0, HOTPOT[0]), (args.hotpot_1, HOTPOT[1]))
    check_members(required)
    hotpot_ids, hotpot_titles = archived_title_keys(raw_json(args.hotpot_base, HOTPOT_BASE),
                                                       raw_json(args.hotpot_additions, HOTPOT_ADDITIONS))
    hotpot = Footprints()
    found_ids, found_titles = set(), set()
    for path in (args.hotpot_0, args.hotpot_1):
        new_ids, new_titles = project_hotpot_member(path, hotpot_ids, hotpot_titles, hotpot)
        require(not found_ids.intersection(new_ids), "publisher shards overlap in a reserved ID")
        found_ids.update(new_ids)
        found_titles.update(new_titles)
    check_members(required)
    return {
        "study": STUDY, "phase": "hotpot", "publisher_member_sha256": list(HOTPOT),
        "membership_pins": {"hotpot_older": HOTPOT_BASE, "hotpot_additions": HOTPOT_ADDITIONS},
        "banks": {"hotpot_publisher": {kind: sorted(values) for kind, values in hotpot.banks.items()}},
        "replay_counts": {
            "reserved_ids": len(hotpot_ids), "ids_resolved": len(found_ids), "ids_unresolved": len(hotpot_ids - found_ids),
            "reserved_titles": len(hotpot_titles), "titles_resolved": len(found_titles),
            "titles_unresolved": len(hotpot_titles - found_titles), "title_only_matches_did_not_admit_bodies": True,
        },
        "projection_counts": {"hotpot_publisher": hotpot.summary()},
    }


def part(path, pin, phase, names):
    value = maven.pinned_json(path, pin, owner_only=True)
    require(set(value) == {"study", "phase", "publisher_member_sha256", "membership_pins", "banks", "replay_counts",
                           "projection_counts"} and value["study"] == STUDY and value["phase"] == phase
            and set(value["banks"]) == set(names), "the owner footprint part changed its phase or typed roles")
    if phase == "twowiki":
        require(value["publisher_member_sha256"] == TWOWIKI
                and value["membership_pins"] == {"twowiki_receipt": BASE_RECEIPT, "twowiki_older": OLD_MANIFEST,
                                                 "twowiki_supplement": NEW_MANIFEST}, "2Wiki part lost its ancestry")
        required = {"legacy_archives_authenticated", "supplement_authorities_authenticated",
                    "twowiki_dev_historical_id_or_question_matches", "twowiki_train_historical_id_or_question_matches",
                    "twowiki_train_after_supplement_id_or_question_matches", "hotpot_live_display_occurrences"}
        optional = {"hotpot_long_display_occurrences", "hotpot_long_filler_occurrences",
                    "twowiki_direct_display_occurrences", "twowiki_direct_filler_occurrences"}
        projection_names = {"twowiki", "hotpot_archives", "retained_roles_other"}
        metrics = value["replay_counts"]
        require(required <= set(metrics) <= required | optional, "unexpected 2Wiki replay summary fields")
    else:
        require(value["publisher_member_sha256"] == list(HOTPOT)
                and value["membership_pins"] == {"hotpot_older": HOTPOT_BASE, "hotpot_additions": HOTPOT_ADDITIONS},
                "Hotpot part lost its ancestry")
        replay = value["replay_counts"]
        expected = {"reserved_ids", "ids_resolved", "ids_unresolved", "reserved_titles", "titles_resolved",
                    "titles_unresolved", "title_only_matches_did_not_admit_bodies"}
        require(set(replay) == expected and replay["title_only_matches_did_not_admit_bodies"] is True,
                "unexpected Hotpot replay summary fields")
        metrics = {key: count for key, count in replay.items() if key != "title_only_matches_did_not_admit_bodies"}
        projection_names = {"hotpot_publisher"}
    require(all(type(count) is int and count >= 0 for count in metrics.values()), "nonnumeric replay summary field")
    require(set(value["projection_counts"]) == projection_names, "unknown safe footprint summary role")
    for summary in value["projection_counts"].values():
        require(set(summary) == {"unique_fingerprints", "document_occurrences_with_body", "unique_title_body_pairs"}
                and set(summary["unique_fingerprints"]) == set(maven.HISTORY_KINDS)
                and all(type(n) is int and n >= 0 for n in
                        (*summary["unique_fingerprints"].values(), summary["document_occurrences_with_body"],
                         summary["unique_title_body_pairs"])), "unsafe footprint summary")
    for fields in value["banks"].values():
        require(set(fields) == set(maven.HISTORY_KINDS) and
                all(type(keys) is list and all(type(k) is str and maven.HASH.fullmatch(k) for k in keys)
                    and keys == sorted(set(keys)) for keys in fields.values()), "typed footprint part malformed")
    return value


def combine(args):
    two = part(args.twowiki_part, args.twowiki_part_sha256, "twowiki", ("twowiki", "hotpot_archives", "retained_other"))
    hot = part(args.hotpot_part, args.hotpot_part_sha256, "hotpot", ("hotpot_publisher",))
    optional, optional_notes = optional_fingerprints(args.optional)
    history = history_output(two["banks"] | hot["banks"] | optional, optional)
    notes = {
        "study": STUDY, "scope": "bounded development preflight with exact recovered roles and partial history",
        "membership_pins": two["membership_pins"] | hot["membership_pins"],
        "publisher_member_sha256": {"twowiki": TWOWIKI, "hotpot_train": list(HOTPOT)},
        "owner_projection_part_sha256": {"twowiki": args.twowiki_part_sha256, "hotpot": args.hotpot_part_sha256},
        "known_2wiki_replay_counts": two["replay_counts"],
        "known_hotpot_train_portable_join": hot["replay_counts"],
        "coverage": history["coverage"], "typed_optional_inputs": optional_notes,
        "projection_counts": two["projection_counts"] | hot["projection_counts"],
        "union_fingerprints": {key: len(items) for key, items in history["fingerprints"].items()},
        "source_rows_exported": False, "fingerprints_exported_in_safe_receipt": False,
        "held_maven_opened": False, "model_run": False,
    }
    return history, notes


def main():
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="phase", required=True)
    for phase, flags in (("twowiki", TWOWIKI_ARGS), ("hotpot", HOTPOT_ARGS)):
        stage = stages.add_parser(phase)
        for flag in flags:
            stage.add_argument("--" + flag.replace("_", "-"), required=True, type=Path)
        stage.add_argument("--part-out", required=True, type=Path)
    merge = stages.add_parser("combine")
    for phase in ("hotpot", "twowiki"):
        merge.add_argument(f"--{phase}-part", required=True, type=Path)
        merge.add_argument(f"--{phase}-part-sha256", required=True)
    merge.add_argument("--optional", nargs=3, action="append", default=[], metavar=("DATASET", "PRIVATE_JSON", "SHA256"))
    merge.add_argument("--history-out", type=Path, required=True)
    merge.add_argument("--safe-out", type=Path, required=True)
    args = parser.parse_args()
    if args.phase in ("twowiki", "hotpot"):
        require(args.part_out.name.endswith(".private.json") and not args.part_out.exists(), "use a fresh private part")
        read = {"twowiki": run_twowiki, "hotpot": run_hotpot}[args.phase]
        print(dump_once(args.part_out, read(args)))
        return
    require(args.history_out.name.endswith(".private.json") and args.safe_out.name.endswith(".safe.json")
            and not args.history_out.exists() and not args.safe_out.exists(), "use fresh separate owner and safe paths")
    history, notes = combine(args)
    notes["owner_history_sha256"] = dump_once(args.history_out, history)
    notes["projection_code_sha256"] = maven.digest(Path(__file__).read_bytes())
    print(dump_once(args.safe_out, notes))


if __name__ == "__main__":
    main()
