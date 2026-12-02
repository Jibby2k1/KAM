"""Frozen local-only ContractNLI evidence-twin source qualification."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit
import hmac
import re

from verify_dev_parent import authenticate_bridge

from scope import (EXPANDED_LIMIT, FORMATS,
                   HYPOTHESES, PARENT_PROTOCOL, PARENT_STUDY, PROTOCOL, STUDY,
                   DEV_ANOMALY_CENSUS_PIN, TRAIN_CATALOG_PIN, TRAIN_PIN, V2_BRIDGE_PIN, bounded_read,
                   digest, documented, exclusive_write, is_pin, json_bytes,
                   parse_json, reject_unless)

EXPECTED = {"train": (83, 79, 261), "dev": (12, 11, 38), "test": (24, 23, 76)}
QUOTAS = {"dev": 24, "test": 64}
MINIMUM_TEMPLATE_PAIRS = {"dev": 0, "test": 8}
LABELS = {"Entailment", "Contradiction", "NotMentioned"}
PREVIOUS = [f"LD09-E{i:03}" for i in range(5, 11)]
SALT = "kam-contractnli-source-qualification-20261202-v1"
ACCESSION = re.compile(r"(?<![0-9])[0-9]{10}(?:[0-9]{8}|-[0-9]{2}-[0-9]{6})(?![0-9])")


@dataclass(frozen=True)
class Doc:
    role: str
    native_id: int
    source_format: str
    url: str
    text: str
    spans: tuple
    gold: dict
    has_blank_gold: bool = False


def read_role(data, role, counts=EXPECTED):
    obj = parse_json(data)
    reject_unless(isinstance(obj, dict) and {"documents", "labels"} <= set(obj), "author_root")
    labels = obj["labels"]
    reject_unless(isinstance(labels, dict) and set(labels) == set(HYPOTHESES), "author_hypothesis_ids")
    wording = {}
    for hid in HYPOTHESES:
        item = labels[hid]
        reject_unless(isinstance(item, dict) and isinstance(item.get("hypothesis"), str)
                      and bool(item["hypothesis"].strip()), "author_hypothesis_text")
        wording[hid] = item["hypothesis"]
    reject_unless(len(set(wording.values())) == len(HYPOTHESES), "duplicate_hypothesis_text")
    rows = obj["documents"]
    reject_unless(isinstance(rows, list) and len(rows) == sum(counts[role]), "author_role_count")
    out = []
    seen = set()
    for row in rows:
        needed = {"id", "url", "file_name", "text", "document_type", "spans", "annotation_sets"}
        reject_unless(isinstance(row, dict) and needed <= set(row), "author_document_schema")
        idx, typ, url, text, spans, anns = (row[k] for k in
            ("id", "document_type", "url", "text", "spans", "annotation_sets"))
        reject_unless(type(idx) is int and idx >= 0 and idx not in seen and typ in FORMATS
                      and isinstance(row["file_name"], str) and bool(row["file_name"].strip()),
                      "author_document_identity")
        seen.add(idx)
        reject_unless(isinstance(url, str) and isinstance(text, str) and bool(text.strip())
                      and isinstance(spans, list) and len(spans) > 0, "author_text_or_offsets")
        parsed = urlsplit(url)
        reject_unless(parsed.scheme in {"http", "https"} and bool(parsed.hostname)
                      and not parsed.username and not parsed.password, "author_source_url")
        last = 0
        offsets = []
        whitespace_only = set()
        for ordinal, span in enumerate(spans):
            reject_unless(isinstance(span, list) and len(span) == 2
                          and all(type(i) is int for i in span), "span_interval_shape")
            start, last_end = span
            reject_unless(last <= start < last_end <= len(text),
                          "span_interval_not_canonical")
            offsets.append((start, last_end))
            if not text[start:last_end].strip():
                whitespace_only.add(ordinal)
            last = last_end
        reject_unless(isinstance(anns, list) and len(anns) == 1 and isinstance(anns[0], dict)
                      and isinstance(anns[0].get("annotations"), dict)
                      and set(anns[0]["annotations"]) == set(HYPOTHESES), "author_annotation_keys")
        gold = {}
        has_blank_gold = False
        for hid, ann in anns[0]["annotations"].items():
            reject_unless(isinstance(ann, dict) and {"choice", "spans"} <= set(ann)
                          and ann["choice"] in LABELS and isinstance(ann["spans"], list)
                          and all(type(i) is int and 0 <= i < len(offsets) for i in ann["spans"]),
                          "author_annotation_value")
            indices = ann["spans"]
            reject_unless(len(set(indices)) == len(indices)
                          and (ann["choice"] == "NotMentioned") == (len(indices) == 0),
                          "annotation_evidence_consistency")
            blank_found = not whitespace_only.isdisjoint(indices)
            reject_unless(role == "dev" or not blank_found, "annotated_span_has_no_text")
            has_blank_gold = has_blank_gold or blank_found
            gold[hid] = (ann["choice"], tuple(sorted(indices)))
        out.append(Doc(role, idx, typ, url, text, tuple(offsets), gold, has_blank_gold))
    reject_unless(Counter(d.source_format for d in out) == Counter(dict(zip(FORMATS, counts[role]))),
                  "author_role_format_distribution")
    return wording, out


def prior_attestation(raw):
    obj = parse_json(raw)
    keys = {"study", "protocol_sha256", "owner_reviewed_reservation_scope", "train_member_sha256",
            "prior_contractnli_studies", "external_sec"}
    reject_unless(isinstance(obj, dict) and set(obj) == keys and obj["study"] == PARENT_STUDY
                  and obj["protocol_sha256"] == PARENT_PROTOCOL and obj["train_member_sha256"] == TRAIN_PIN
                  and obj["owner_reviewed_reservation_scope"] is True
                  and obj["prior_contractnli_studies"] == PREVIOUS, "attested_prior_scope")
    declared = obj["external_sec"]
    reject_unless(isinstance(declared, dict)
                  and set(declared) == {"status", "provenance_sha256", "scope", "accessions"}
                  and declared["status"] in {"verified_complete", "verified_partial", "unavailable"}
                  and isinstance(declared["scope"], str) and bool(declared["scope"].strip())
                  and isinstance(declared["accessions"], list)
                  and all(isinstance(item, str) and re.fullmatch(r"[0-9]{18}", item)
                          for item in declared["accessions"])
                  and len(set(declared["accessions"])) == len(declared["accessions"]),
                  "attested_prior_accession_schema")
    if declared["status"] == "unavailable":
        reject_unless(declared["provenance_sha256"] is None and not declared["accessions"],
                      "attested_prior_unavailable")
    else:
        reject_unless(is_pin(declared["provenance_sha256"]), "attested_prior_external_provenance")
    return declared


def source_keys(doc):
    url = urlsplit(doc.url)
    host = url.netloc.casefold().removeprefix("www.")
    tail = url.path.casefold().rstrip("/")
    words = re.findall(r"[^\W\d_]+", doc.text.casefold())
    reject_unless(bool(words), "empty_normalized_document")
    exact = digest(" ".join(words).encode("utf-8"))
    shingles = frozenset(tuple(words[i:i+5]) for i in range(len(words)-4))
    if url.hostname and url.hostname.casefold() in {"sec.gov", "www.sec.gov"}:
        hits = {hit.replace("-", "") for hit in ACCESSION.findall(url.path)}
        reject_unless(len(hits) <= 1, "ambiguous_sec_accession")
        accession = next(iter(hits), None)
    else:
        accession = None
    return exact, (host, tail), shingles, accession


def related(first, second):
    if first[0] == second[0] or (all(first[1]) and first[1] == second[1])             or (first[3] is not None and first[3] == second[3]):
        return True
    a, b = first[2], second[2]
    if not a or not b or 5 * min(len(a), len(b)) < 4 * max(len(a), len(b)):
        return False
    overlap = len(a & b)
    return 5 * overlap >= 4 * (len(a) + len(b) - overlap)


def groups(docs, independent=False):
    keys = [source_keys(d) for d in docs]
    indices = range(len(docs))
    links = [(i, j) for i, j in combinations(indices, 2) if related(keys[i], keys[j])]
    if independent:
        neighbours = defaultdict(list)
        for i, j in links:
            neighbours[i].append(j)
            neighbours[j].append(i)
        remaining = set(indices)
        components = []
        for root in indices:
            if root not in remaining:
                continue
            stack, seen = [root], [root]
            remaining.remove(root)
            while stack:
                u = stack.pop()
                for v in neighbours[u]:
                    if v in remaining:
                        stack.append(v)
                        seen.append(v)
                        remaining.remove(v)
            components.append(tuple(sorted(seen)))
    else:
        parent = list(indices)

        def locate(i):
            while parent[i] != i:
                i = parent[i]
            return i

        for i, j in links:
            a, b = sorted((locate(i), locate(j)))
            parent[b] = a
        table = defaultdict(list)
        for i in indices:
            table[locate(i)].append(i)
        components = [tuple(v) for v in table.values()]
    return components, [key[3] for key in keys], len(links)


def candidate_pairs(doc):
    options = [(hid, set(doc.gold[hid][1])) for hid in HYPOTHESES if doc.gold[hid][0] == "Entailment"]
    return [tuple(sorted((p, q))) for (p, a), (q, b) in combinations(options, 2) if a-b and b-a]


def stable(value):
    return digest(json_bytes([SALT, value]))


def pair_matching(available):
    """Exact maximum cardinality matching of components to distinct template pairs."""
    matched = {}
    options = {family: sorted({pair for _, pair in candidates}, key=stable)
               for family, candidates in available.items()}

    def augment(family, seen):
        for pair in options[family]:
            if pair in seen:
                continue
            seen.add(pair)
            if pair not in matched or augment(matched[pair], seen):
                matched[pair] = family
                return True
        return False

    for family in sorted(available, key=stable):
        augment(family, set())
    return matched


def select(available, quota, required_pairs):
    matching = pair_matching(available)
    if len(available) < quota or len(matching) < required_pairs:
        return [], len(matching)
    chosen = {}
    witness_order = sorted(matching, key=stable)[:required_pairs]
    for pair in witness_order:
        family = matching[pair]
        i, _ = min((x for x in available[family] if x[1] == pair), key=stable)
        chosen[family] = i, pair
    for family in sorted(available, key=stable):
        if len(chosen) == quota:
            break
        if family not in chosen:
            chosen[family] = min(available[family], key=stable)
    return sorted(chosen.items(), key=stable), len(matching)


def opaque(nonce, label, value):
    return hmac.new(nonce, json_bytes([STUDY, label, value]), sha256).hexdigest()


def derive(role, wording, docs, external, nonce, upstream, selected_dev=(), independent=False,
           quotas=QUOTAS, requirements=MINIMUM_TEMPLATE_PAIRS):
    reject_unless(type(nonce) is bytes and len(nonce) == 32, "owner_nonce_bytes")
    reject_unless(len({d.native_id for d in docs}) == len(docs), "cross_role_author_identity_overlap")
    components, accessions, ties = groups(docs, independent)
    external_set, prior_selected = set(external["accessions"]), set(selected_dev)
    qualified, blocked = {}, Counter()
    bridge, quarantined_dev_documents = 0, 0
    canonical_order = sorted(docs, key=lambda d: d.native_id)
    index_for_id = {d.native_id: rank for rank, d in enumerate(canonical_order)}
    doc_for_rank = dict(enumerate(canonical_order))
    for component in components:
        scope = {docs[i].role for i in component}
        if sum(docs[i].native_id in prior_selected for i in component) > 1:
            bridge += 1
        if role not in scope:
            continue
        blocked_scope = ["train"] if "train" in scope else []
        if role == "dev" and any(docs[i].role == "dev" and docs[i].has_blank_gold for i in component):
            blocked_scope.append("dev_blank_gold_component")
            quarantined_dev_documents += sum(docs[i].role == "dev" for i in component)
        if role == "test" and "dev" in scope:
            blocked_scope.append("dev")
        if any(accessions[i] in external_set for i in component):
            blocked_scope.append("prior_external")
        if blocked_scope:
            for label in blocked_scope:
                blocked[label] += 1
            continue
        identity = sorted(docs[i].native_id for i in component)
        key = stable([role, identity])
        choices = [(index_for_id[docs[i].native_id], pair)
                   for i in component if docs[i].role == role for pair in candidate_pairs(docs[i])]
        if choices:
            qualified[key] = choices
    picks, theoretical_pairs = select(qualified, quotas[role], requirements[role])
    if bridge:
        picks = []
    projected = {"study": STUDY, "protocol_sha256": PROTOCOL, "role": role, "rows": []}
    owner_rows = []
    widths, overlap = [], []
    for family, (i, ordered_pair) in picks:
        doc = doc_for_rank[i]
        key = opaque(nonce, f"document:{role}", doc.native_id)
        order_pin = stable([role, doc.native_id, ordered_pair])
        pair = tuple(reversed(ordered_pair)) if int(order_pin[-1], 16) % 2 else ordered_pair
        projected["rows"].append({
            "row": key, "text": doc.text, "spans": [list(span) for span in doc.spans],
            "hypotheses": [wording[h] for h in pair],
        })
        gold = [{"hypothesis_id": h, "choice": doc.gold[h][0], "spans": list(doc.gold[h][1])} for h in pair]
        owner_rows.append({"row": key, "author_document_id": doc.native_id,
                           "family": opaque(nonce, f"family:{role}", family), "gold": gold})
        widths.append(len(doc.spans))
        A, B = (set(v["spans"]) for v in gold)
        overlap.append(len(A | B))
    carrier = json_bytes(projected) if picks else None
    key = json_bytes({"study": STUDY, "protocol_sha256": PROTOCOL, "role": role,
                      "carrier_sha256": digest(carrier), "rows": owner_rows}) if carrier else None
    aggregate = {
        "study": STUDY, "protocol_sha256": PROTOCOL, "role": role,
        "status": "admitted" if picks else "source_stop", "upstream": upstream,
        "publisher_role_documents": sum(d.role == role for d in docs),
        "all_roles_source_components": len(components), "all_roles_source_links": ties,
        "component_blocks": dict(blocked), "whitespace_gold_component_dev_document_quarantine":
            quarantined_dev_documents,
        "external_sec_reservation_status": external["status"],
        "external_sec_reservation_count": len(external_set),
        "development_components_joined_by_held_graph": bridge,
        "qualifying_components": len(qualified), "maximum_distinct_family_template_matching": theoretical_pairs,
        "required_rows": quotas[role], "required_distinct_template_pairs": requirements[role],
        "selected_rows": len(picks), "selected_distinct_template_pairs": len({p for _, (_, p) in picks}),
        "selected_candidate_count_histogram": {str(k): v for k, v in Counter(widths).items()},
        "selected_support_union_count_histogram": {str(k): v for k, v in Counter(overlap).items()},
        "carrier_sha256": digest(carrier) if carrier else None,
        "owner_key_sha256": digest(key) if key else None,
    }
    return aggregate, carrier, key


def input_member(path, receipt_path, pin, role):
    reject_unless(role == "dev" and pin == V2_BRIDGE_PIN, "v3_requires_exact_v2_dev_bridge")
    receipt_raw = bounded_read(receipt_path, 32_000, pin)
    member = authenticate_bridge(parse_json(receipt_raw))
    data = bounded_read(path, member["decoded_bytes"], member["decoded_sha256"])
    reject_unless(len(data) == member["decoded_bytes"], "member_decoded_length")
    return data, digest(receipt_raw)


def verify_existing(old, aggregate, carrier, key, docs=None, wording=None):
    reject_unless(bounded_read(old / "aggregate.safe.json", 128_000) == json_bytes(aggregate),
                  "independent_aggregate_mismatch")
    reject_unless(aggregate["status"] == "admitted", "cannot_verify_stopped_release")
    reject_unless(bounded_read(old / "reader.private.json", 48_000_000) == carrier
                  and bounded_read(old / "owner-key.private.json", 8_000_000) == key,
                  "independent_carrier_or_key_mismatch")
    if docs is not None:
        raw_to_doc = {doc.native_id: doc for doc in docs}
        blind = parse_json(carrier)["rows"]
        targets = parse_json(key)["rows"]
        reject_unless(len(blind) == len(targets) == aggregate["selected_rows"],
                      "independent_row_cardinality")
        for row, target in zip(blind, targets, strict=True):
            doc = raw_to_doc[target["author_document_id"]]
            reject_unless(not doc.has_blank_gold, "independent_annotated_whitespace_component_custody")
            reject_unless(set(row) == {"row", "text", "spans", "hypotheses"}
                          and row["row"] == target["row"] and row["text"] == doc.text
                          and tuple(tuple(s) for s in row["spans"]) == doc.spans
                          and doc.role == aggregate["role"], "independent_carrier_schema")
            first, second = target["gold"]
            for query, gold in zip(row["hypotheses"], (first, second), strict=True):
                hid = gold["hypothesis_id"]
                reject_unless(query == wording[hid] and gold["choice"] == "Entailment"
                              and doc.gold[hid] == (gold["choice"], tuple(gold["spans"])),
                              "independent_annotation_join")
            a, b = (set(first["spans"]), set(second["spans"]))
            reject_unless(a-b and b-a, "independent_mutual_exclusivity")
    return {
        "study": STUDY, "protocol_sha256": PROTOCOL, "role": aggregate["role"],
        "rows": aggregate["selected_rows"], "aggregate_sha256": digest(json_bytes(aggregate)),
        "carrier_sha256": digest(carrier), "owner_key_sha256": digest(key),
        "independent_source_projection_exact": True,
    }


def writer(out, aggregate, carrier, key):
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    if carrier is not None:
        exclusive_write(out / "reader.private.json", carrier)
        exclusive_write(out / "owner-key.private.json", key)
    exclusive_write(out / "aggregate.safe.json", json_bytes(aggregate))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("project", "verify"))
    parser.add_argument("role", choices=("dev",))
    for name in ("train", "dev", "dev-receipt", "attestation", "nonce", "output", "compare"):
        parser.add_argument("--" + name, type=Path, required=name != "compare")
    parser.add_argument("--dev-receipt-sha256", required=True)
    parser.add_argument("--attestation-sha256", required=True)
    args = parser.parse_args()
    documented()
    anomaly_census = parse_json(bounded_read(Path(__file__).with_name("dev-blank-diagnostic.safe.json"),
                                            32_000, DEV_ANOMALY_CENSUS_PIN))
    raw_attestation = bounded_read(args.attestation, 300_000, args.attestation_sha256)
    external = prior_attestation(raw_attestation)
    nonce = bounded_read(args.nonce, 32)
    raw_train = bounded_read(args.train, EXPANDED_LIMIT, TRAIN_PIN)
    wording, docs = read_role(raw_train, "train")
    reject_unless(digest(json_bytes(wording)) == TRAIN_CATALOG_PIN, "author_train_catalog_pin")
    raw_dev, dev_receipt = input_member(args.dev, args.dev_receipt, args.dev_receipt_sha256, "dev")
    wording_dev, dev_docs = read_role(raw_dev, "dev")
    reject_unless(wording == wording_dev, "dev_hypothesis_catalog_changed")
    docs += dev_docs
    upstream = {"train_sha256": TRAIN_PIN, "train_catalog_sha256": TRAIN_CATALOG_PIN,
                "dev_sha256": digest(raw_dev), "unchanged_v2_dev_bridge_sha256": dev_receipt,
                "preregistered_dev_anomaly_census_sha256": DEV_ANOMALY_CENSUS_PIN,
                "owner_reservation_attestation_sha256": digest(raw_attestation)}
    stage_args = ("dev", wording, docs, external, nonce, upstream)
    release = derive(*stage_args, independent=args.action == "verify")
    aggregate = release[0]
    reject_unless(aggregate["component_blocks"].get("dev_blank_gold_component", 0) ==
                  anomaly_census["affected_train_plus_dev_source_components"]
                  and aggregate["whitespace_gold_component_dev_document_quarantine"] ==
                  anomaly_census["all_dev_docs_in_affected_components"], "dev_quarantine_census_changed")
    if args.action == "project":
        reject_unless(args.compare is None, "unexpected_comparison_path")
        writer(args.output, *release)
    else:
        reject_unless(args.compare is not None, "independent_comparison_release_required")
        checked = verify_existing(args.compare, *release, docs, wording)
        exclusive_write(args.output, json_bytes(checked))


if __name__ == "__main__":
    main()
