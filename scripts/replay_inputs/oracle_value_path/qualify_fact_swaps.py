"""Qualify source-derived 2Wiki fact swaps without scoring a model."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

# Use the same source commitments and overlap interpretation as the preceding study.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llama_score_geometry_commission"))
from qualify_cross_source_fit import (  # noqa: E402
    DEV_PIN, PRIOR_IDS_PIN, Exposure, TOKENIZER_PIN, TRAIN_PIN, checked, normalized_documents, paired_field, receipt,
)
from qualify_musique import content_id, pin  # noqa: E402


STUDY = "kam-2wiki-bridge-fact-swap-v1"
ROLES = ("train", "development", "held")
ORACLE_MANIFEST_PIN = "15e22f477e2fac807aa65dabf3f7dfae7dc6323e6da02d5a68a82e3263812c08"
RETAINED_ROLE_PINS = {
    "077f6857e38d83afb4d0fa0aa218a5519e277bfc7d7d3e8a66113fdbeb6733e4",
    "d85251c22aaffcaeb325bc7c3ac4d3d49f0667df244175df3cfb9f8b9275521c",
    "afbd738625925964b4995c8359ea73e942c6347b5d9b52a243cc8a254ec1a75e",
}
FIRST = {
    "director": r"\bdirected by\s*$",
    "producer": r"\bproduced by\s*$",
    "screenwriter": r"\b(?:screenplay by|written by)\s*$",
    "author": r"\bwritten by\s*$",
    "composer": r"\b(?:composed by|music by)\s*$",
}
SECOND = {
    "place of birth": r"\bborn\b[^;:.!?]{0,100}\b(?:in|at)\s*$",
    "date of birth": r"\bborn\s*(?:on\s+)?$",
    "place of death": r"\bdied\b[^;:.!?]{0,100}\b(?:in|at)\s*$",
    "date of death": r"\bdied\s*(?:on\s+)?$",
}
QUESTION_TERMINAL = {
    "place of birth": r"\b(?:birthplace|place of birth)\b|\bwhere\b.*\bborn\b",
    "date of birth": r"\b(?:birth date|date of birth)\b|\bwhen\b.*\bborn\b",
    "place of death": r"\b(?:place of death|death place)\b|\bwhere\b.*\b(?:die|died)\b",
    "date of death": r"\b(?:date of death|death date)\b|\bwhen\b.*\b(?:die|died)\b",
}
PAIR_WINDOW = 128
PIECE_LIMIT = 256


def normal(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def occurrences(text, value):
    return list(re.finditer(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text, re.IGNORECASE))


def aliases(title):
    return {normal(title), normal(re.sub(r"\s*\([^()]+\)\s*$", "", title))} - {""}


def has(text, phrase):
    return bool(phrase) and (" " + phrase + " ") in (" " + normal(text) + " ")


def rank(purpose, value):
    return sha256(f"{STUDY}:{purpose}:{value}".encode()).hexdigest()


@dataclass(frozen=True)
class Chain:
    identifier: str
    family: str
    question: str
    subject: str
    bridge: str
    answer: str
    earlier_title: str
    earlier: str
    endpoint_title: str
    endpoint: str
    bridge_span: tuple
    chosen_documents: tuple
    inventory: tuple
    background: tuple


def candidate(row):
    """Project only chains whose two annotation links have local literal witnesses."""
    if row.get("type") != "compositional":
        return None
    evidences = row["evidences"]
    if isinstance(evidences, str):
        evidences = json.loads(evidences)
    if len(evidences) != 2 or any(len(item) != 3 for item in evidences):
        return None
    (subject, first, bridge), (middle, second, answer) = (
        tuple(item.strip() for item in fact) for fact in evidences
    )
    first, second = normal(first), normal(second)
    if (first not in FIRST or second not in SECOND or not all((subject, bridge, answer))
            or normal(bridge) != normal(middle) or normal(row["answer"]) != normal(answer)
            or len(normal(bridge).split()) < 2 or len(normal(answer)) < 2
            or normal(subject) == normal(bridge)):
        return None
    question = row["question"]
    named_subject = occurrences(question, subject)
    if (len(named_subject) != 1 or not has(question, first)
            or not re.search(QUESTION_TERMINAL[second], normal(question))
            or any(has(question, normal(term)) for term in (bridge, answer))):
        return None
    begin, end = named_subject[0].span()
    skeleton = normal(question[:begin] + " SUBJECT " + question[end:])
    family = f"{first}|{second}|{skeleton}"
    documents = paired_field(row["context"], ("title", "sentences"))
    annotated = paired_field(row["supporting_facts"], ("title", "sent_id"))
    by_title = dict(documents)
    if len(by_title) != len(documents) or len({title for title, _ in annotated}) != 2:
        return None
    wanted = []
    for name in (subject, bridge):
        matches = {title for title, _ in annotated if normal(name) in aliases(title)}
        if len(matches) != 1:
            return None
        wanted.append(matches.pop())
    early_title, end_title = wanted
    if early_title == end_title:
        return None
    support_sentences = {}
    for title, index in annotated:
        if title not in by_title or type(index) is not int or not 0 <= index < len(by_title[title]):
            return None
        support_sentences.setdefault(title, set()).add(index)

    def witnesses(title, target, pattern):
        for index in sorted(support_sentences[title]):
            sentence = by_title[title][index].strip()
            found = occurrences(sentence, target)
            if len(found) == 1 and re.search(pattern, sentence[:found[0].start()], re.IGNORECASE):
                yield sentence, found[0].span()

    early = [(sentence, span) for sentence, span in witnesses(early_title, bridge, FIRST[first])
             if has(sentence, normal(subject)) and not has(sentence, normal(answer))]
    late = [sentence for sentence, _ in witnesses(end_title, answer, SECOND[second])
            if has(sentence, normal(bridge))]
    if len(early) != 1 or len(late) != 1 or any(has(early_title, normal(x)) for x in (bridge, answer)):
        return None
    inventory = tuple({"title": title, "paragraph_text": " ".join(parts), "is_supporting": title in wanted}
                      for title, parts in documents)
    chosen_documents = tuple(index for index, (title, _) in enumerate(documents) if title in wanted)
    background = tuple((index, sentence.strip()) for index, (title, sentences) in enumerate(documents)
                       if title not in wanted for sentence in sentences if sentence.strip().endswith("."))
    return Chain(row["id"], family, question, subject, bridge, answer, early_title, early[0][0],
                 end_title, late[0], early[0][1], chosen_documents, inventory, background)


def changed_interval(before, after):
    if not before or len(before) != len(after) or before == after:
        return None
    differences = [i for i, (x, y) in enumerate(zip(before, after, strict=True)) if x != y]
    return differences[0], differences[-1] + 1


def paired(a, b, encode, background_allowed=lambda _index: True):
    """Build one genuine fact edit and a distinct same-answer punctuation sham."""
    if a.identifier == b.identifier or a.family != b.family:
        return None
    if (normal(a.bridge) == normal(b.bridge) or normal(a.answer) == normal(b.answer)
            or any(has(a.question + " " + a.earlier_title, normal(term))
                   for term in (a.answer, b.answer, b.bridge))):
        return None
    # Shared endpoint evidence remains fixed, and neither body leaks its rival's witness.
    a_end = a.endpoint_title + ". " + a.endpoint
    b_end = b.endpoint_title + ". " + b.endpoint
    if any(has(text, normal(term)) for text, rival in ((a_end, b), (b_end, a))
           for term in (rival.bridge, rival.answer)):
        return None
    start, stop = a.bridge_span
    alternate = a.earlier[:start] + b.bridge + a.earlier[stop:]
    if (has(alternate, normal(a.bridge))
            or len(occurrences(alternate, b.bridge)) != 1
            or any(has(alternate, normal(term)) or has(a.earlier, normal(term))
                   for term in (a.answer, b.answer))):
        return None

    header = "Earlier passage: " + a.earlier_title + ". "
    bridges = [encode(header + sentence) for sentence in (a.earlier, alternate)]
    bridge_edit = changed_interval(*bridges)
    if bridge_edit is None or bridge_edit[1] - bridge_edit[0] > 12:
        return None
    endpoint = [encode("Passage: " + value) for value in (a_end, b_end)]
    question = encode("Question: " + a.question)
    if any(not 0 < len(ids) <= PIECE_LIMIT for ids in [question, *endpoint, *bridges]):
        return None
    excluded = (a.subject, b.subject, a.bridge, b.bridge, a.answer, b.answer)
    for index, sentence in a.background:
        if not background_allowed(index) or any(has(sentence, normal(term)) for term in excluded):
            continue
        neutral = [encode("Passage: " + text) for text in (sentence, sentence[:-1] + "!")]
        neutral_edit = changed_interval(*neutral)
        if neutral_edit is None or len(neutral[0]) > PIECE_LIMIT or len(neutral[0]) < 4:
            continue
        identity = rank("pair", a.identifier + "|" + b.identifier)
        swap_endpoints = int(identity[0], 16) % 2
        supports = endpoint[::-1] if swap_endpoints else endpoint
        worlds = [(bridges[0], neutral[0], "factual", swap_endpoints),
                  (bridges[1], neutral[0], "changed", 1 - swap_endpoints),
                  (bridges[0], neutral[1], "sham", swap_endpoints)]
        worlds.sort(key=lambda world: rank("world", identity + world[2]))
        wire = {"id": identity, "question": question, "endpoints": supports,
                "worlds": [{"bridge": bridge, "background": background} for bridge, background, _, _ in worlds],
                "bridge_edit": list(bridge_edit), "sham_edit": list(neutral_edit)}
        key = {"id": identity, "source_ids": [a.identifier, b.identifier], "family": rank("family", a.family),
               "worlds": [{"role": role, "endpoint": label} for _, _, role, label in worlds]}
        return wire, key, index
    return None


def source_rows(source):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(source)
    id_field = "_id" if "_id" in parquet.schema_arrow.names else "id"
    columns = (id_field, "type", "question", "context", "supporting_facts", "evidences", "answer")
    for batch in parquet.iter_batches(batch_size=1024, columns=columns):
        for row in batch.to_pylist():
            yield {**row, "id": row[id_field]}


def oracle_reservations(directory, parent, publisher, exposure):
    manifest_path = directory / "manifest.json"
    checked(manifest_path, ORACLE_MANIFEST_PIN)
    manifest = json.loads(manifest_path.read_bytes())
    parent_pin = checked(parent, manifest["source_sha256"])
    parent_data = json.loads(parent.read_bytes())
    checked(publisher, DEV_PIN)
    if parent_data["source_sha256"] != DEV_PIN or manifest["protocol"] != "kam-direct-route-position-v1":
        raise ValueError("oracle fixture does not bind to the registered publisher development source")
    fixture = manifest["fixture"]["8192"]
    shifted_pin = checked(directory / "position-8192.json", fixture["sha256"])
    ids = [row["id"] for row in fixture["questions"]]
    parents = [row["id"] for row in parent_data["fixture"]["8192"]["questions"]]
    if len(ids) != 128 or len(set(ids)) != 128 or ids != parents:
        raise ValueError("oracle source ID order did not replay")
    missing = set(ids)
    family_reservations = set()
    for row in source_rows(publisher):
        if row["id"] not in missing:
            continue
        missing.remove(row["id"])
        support = {name for name, _ in paired_field(row["supporting_facts"], ("title", "sent_id"))}
        documents = tuple({"title": title, "paragraph_text": " ".join(sentences), "is_supporting": title in support}
                          for title, sentences in paired_field(row["context"], ("title", "sentences")))
        if len(support) != 2 or sum(doc["is_supporting"] for doc in documents) != 2:
            raise ValueError("oracle support documents did not replay from their publisher rows")
        exposure.register({"id": row["id"], "question": row["question"], "paragraphs": documents})
        chain = candidate(row)
        if chain is not None:
            family_reservations.add(chain.family)
    if missing:
        raise ValueError("one or more oracle publisher questions were absent")
    return family_reservations, {"groups": len(ids), "matched_literal_families": len(family_reservations),
                                 "oracle_manifest_sha256": ORACLE_MANIFEST_PIN,
                                 "shifted_wire_sha256": shifted_pin, "parent_manifest_sha256": parent_pin,
                                 "publisher_development_sha256": DEV_PIN}


def row_identity(chain, used_background=None):
    paragraphs = chain.inventory
    if used_background is not None:
        paragraphs = tuple({**doc, "is_supporting": True} if index == used_background else doc
                           for index, doc in enumerate(paragraphs))
    return {"id": chain.identifier, "question": chain.question, "paragraphs": paragraphs}


def support_pins(chain):
    keys = set()
    for i in chain.chosen_documents:
        keys.update(normalized_documents(chain.inventory[i]))
    return keys


def role_of(family):
    bucket = int(rank("role", family)[:8], 16) % 100
    return ROLES[0 if bucket < 50 else 1 if bucket < 70 else 2]


def qualify(rows, encode, exposure, wanted, min_families, blocked_families=frozenset()):
    pools, counts = defaultdict(list), Counter()
    for row in rows:
        counts["publisher_rows"] += 1
        if row["id"] in exposure.ids or content_id(row["question"]) in exposure.questions:
            counts["prior_question"] += 1
            # Expand known IDs to their source documents before selecting any new pair.
            paragraphs = tuple({"title": title, "paragraph_text": " ".join(sentences), "is_supporting": True}
                               for title, sentences in paired_field(row["context"], ("title", "sentences")))
            exposure.register({"id": row["id"], "question": row["question"], "paragraphs": paragraphs})
            continue
        chain = candidate(row)
        if chain is not None:
            if chain.family in blocked_families:
                counts["reserved_template_family"] += 1
                continue
            pools[chain.family].append(chain)
            counts["literal_chain_candidates"] += 1

    results = {role: [] for role in ROLES}
    families = {role: set() for role in ROLES}
    # Round robin enables diverse roles before any one family exhausts a fixed budget.
    queues = {family: sorted(pool, key=lambda c: rank("candidate", c.identifier))
              for family, pool in sorted(pools.items(), key=lambda pair: rank("family-order", pair[0]))
              if len(pool) >= 2}
    while queues:
        for family, pool in tuple(queues.items()):
            role = role_of(family)
            if len(results[role]) >= wanted[role]:
                del queues[family]
                continue
            found = False
            while len(pool) >= 2:
                left = pool.pop(0)
                left_row = row_identity(left)
                if exposure.rejection(left_row):
                    counts["prior_document"] += 1
                    continue
                left_supports = support_pins(left)
                for right in pool[:PAIR_WINDOW]:
                    right_row = row_identity(right)
                    right_supports = support_pins(right)
                    if exposure.rejection(right_row) or not left_supports.isdisjoint(right_supports):
                        continue
                    if (any(left_supports & normalized_documents(doc) for doc in right.inventory)
                            or any(right_supports & normalized_documents(doc) for doc in left.inventory)):
                        continue
                    right_all = set().union(*map(normalized_documents, right.inventory))
                    left_gold = support_pins(left)
                    def background_allowed(index):
                        pins = normalized_documents(left.inventory[index])
                        return pins.isdisjoint(exposure.any_documents | exposure.support_documents | right_all | left_gold)

                    got = paired(left, right, encode, background_allowed)
                    if got is None:
                        counts["rejected_pair_literal_or_width_or_sham"] += 1
                        continue
                    wire, key, background = got
                    exposure.register(row_identity(left, background))
                    exposure.register(right_row)
                    results[role].append((wire, key))
                    families[role].add(family)
                    found = True
                    break
                if found:
                    break
            if not found:
                del queues[family]
    summary = {"study": STUDY, "literal_first_relations": sorted(FIRST), "literal_second_relations": sorted(SECOND),
               "candidate_template_families": len(pools), "deterministic_pair_search_window": PAIR_WINDOW,
               "counts": dict(counts), "requested": wanted, "minimum_families_per_role": min_families,
               "eligible": {role: len(results[role]) for role in ROLES},
               "selected_template_families": {role: len(families[role]) for role in ROLES}}
    summary["qualified"] = all(len(results[r]) == wanted[r] and len(families[r]) >= min_families for r in ROLES)
    return results, summary


def write_json(path, payload):
    with path.open("x") as handle:
        json.dump(payload, handle, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return pin(path)


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("source", "tokenizer", "out", "oracle-dir", "oracle-parent", "oracle-publisher"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--reserve", type=Path, required=True, action="append", help="Prior manifests or ID rosters.")
    cli.add_argument("--reserve-role", type=Path, required=True, action="append",
                     help="Committed owner-private rows with id, question and paragraphs.")
    cli.add_argument("--counts", type=int, nargs=3, default=(32, 12, 48), metavar=ROLES)
    cli.add_argument("--min-families", type=int, default=2)
    args = cli.parse_args()
    os.umask(0o077)
    info = args.out.stat()
    if not args.out.is_dir() or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("an owner-only output directory is required")
    if min(args.counts) < args.min_families or args.min_families < 1:
        raise ValueError("role counts must accommodate the positive family floor")
    source_pin = checked(args.source, TRAIN_PIN)
    tokenizer_pin = checked(args.tokenizer, TOKENIZER_PIN)

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    exposure = Exposure()
    inputs = {}
    for path in args.reserve:
        inputs[pin(path)] = "known prior manifest"
        receipt(path, exposure)
    role_pins = {pin(path): path for path in args.reserve_role}
    if not RETAINED_ROLE_PINS <= role_pins.keys() or PRIOR_IDS_PIN not in inputs:
        raise ValueError("missing one or more registered prior fit/development/held reservations")
    for digest, path in role_pins.items():
        inputs[digest] = "retained private role"
        for row in json.loads(path.read_bytes())["rows"]:
            exposure.register(row)
    if not exposure.ids or not exposure.questions or not exposure.support_documents:
        raise ValueError("prior qualification must include question and document commitments")
    blocked, oracle = oracle_reservations(args.oracle_dir, args.oracle_parent, args.oracle_publisher, exposure)
    cohorts, safe = qualify(source_rows(args.source), encode, exposure,
                            dict(zip(ROLES, args.counts, strict=True)), args.min_families, blocked)
    safe.update({"publisher_split": "train", "source_sha256": source_pin, "tokenizer_sha256": tokenizer_pin,
                 "reservations": inputs, "oracle_reservation": oracle, "factual_source": "original annotated earlier support sentence",
                 "alternate_scope": "one bridge entity changed to a second independently witnessed endpoint",
                 "sham_scope": "same-answer punctuation edit in unused native background",
                 "freshness_scope": "exact retained exposures and new family/document/query partitions"})
    if safe["qualified"]:
        safe["private_commitments"] = {}
        for role, cohort in cohorts.items():
            wire, keys = zip(*cohort, strict=True)
            safe["private_commitments"][role] = {
                "wire_sha256": write_json(args.out / f"{role}.wire.private.json", {"study": STUDY, "rows": wire}),
                "key_sha256": write_json(args.out / f"{role}.key.private.json", {"study": STUDY, "rows": keys}),
            }
    write_json(args.out / "qualification.safe.json", safe)
    return 0 if safe["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
