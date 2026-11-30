#!/usr/bin/env python3
"""Freeze supplemental binding tests without replacing the original audit panels."""

import argparse
from collections import defaultdict, deque
from itertools import islice
from pathlib import Path
from shutil import copyfile

from tokenizers import Tokenizer

from audit_kam_natural_data import digest, stable
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_binding import (PROTOCOL, WIDTH, allocate, contains, dataset, endpoint, normal, panel_digest,
                                          reserve_musique_titles, templates, title_aliases, tokens)
from run_kam_evidence_binding import fixture, read

EXTENSIONS = ("hotpot-unseen-train", "twowiki-controlled", "twowiki-native")
CONTROLLED_TARGET = 512
CONTROLLED_MIN = 400
NATURAL_TARGET = 128


def prior_text(paths, reserved):
    blocked = set()
    for row in dataset(paths, columns=["id", "question", "supporting_facts"]):
        if row["id"] in reserved:
            blocked.update(set().union(*(title_aliases(t) for t in row["supporting_facts"]["title"])))
            blocked.add(normal(row["question"]))
    return blocked


def control_pool(paths, codec, reserved, allowed):
    return [new for row in dataset(paths) if row["id"] not in reserved
            if (new := endpoint(row, codec, allowed)) is not None]


def known_bindings(rows):
    found = set()
    for row in rows:
        if "keys" in row:
            for key in row["keys"]:
                found.update({key["id"], normal(key["question"]), *key["aliases"]})
        else:
            for key in row["members"]:
                found.update(key["bindings"])
    return found


def twowiki_cases(source, codec, reserved, used):
    groups = defaultdict(list)
    for row in dataset([source]):
        if row["id"] in reserved or row["type"] != "compositional" or len(row["evidences"]) != 2:
            continue
        first, second = row["evidences"]
        if len(first) != 3 or len(second) != 3:
            continue
        start, _, link = first
        end, relation, answer = second
        if normal(link) != normal(end) or normal(answer) != normal(row["answer"]) or normal(start) == normal(end):
            continue
        annotated = defaultdict(list)
        for title, i in zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"], strict=True):
            annotated[title].append(i)
        if len(annotated) != 2:
            continue
        actual = {t: s for t, s in zip(row["context"]["title"], row["context"]["sentences"], strict=True) if t in annotated}
        head = [t for t in actual if normal(start) in title_aliases(t)]
        tail = [t for t in actual if normal(end) in title_aliases(t)]
        if len(head) != 1 or len(tail) != 1 or head == tail:
            continue
        seen = ({row["id"], normal(row["question"])} | title_aliases(head[0]) | title_aliases(tail[0]))
        if used & seen:
            continue

        def evidence(t):
            sentences = actual[t]
            return t + ". " + " ".join(sentences[i].strip() for i in sorted(set(annotated[t])) if 0 <= i < len(sentences))

        earlier, endpoint = evidence(head[0]), evidence(tail[0])
        if not contains(normal(earlier), normal(end)) or not contains(normal(endpoint), normal(answer)):
            continue
        if contains(normal(earlier), normal(answer)):
            continue
        groups[relation].append({"id": row["id"], "relation": relation, "question": row["question"], "bridge": end,
            "answer": answer, "earlier": earlier, "endpoint": endpoint, "titles": [head[0], tail[0]], "bindings": sorted(seen)})
    def take_pair(relation, options):
        while len(options) > 1:
            a = options.popleft()
            sa = set(a["bindings"])
            if used & sa:
                continue
            for b in islice(options, 96):
                sb = set(b["bindings"])
                if used & sb or sa & sb or normal(a["answer"]) == normal(b["answer"]):
                    continue
                if any(contains(normal(x["earlier"] + " " + x["endpoint"]), normal(y[term]))
                       for x, y in ((a, b), (b, a)) for term in ("bridge", "answer")):
                    continue
                ident = stable(PROTOCOL + a["id"] + b["id"] + relation)
                pair = [a,b]
                key_order = pair if int(ident[0], 16) & 1 else pair[::-1]
                request = f"Find evidence for the {relation} of the entity identified by the earlier passage."
                views = [{"request": request, "note": x["earlier"], "query": request + "\n" + x["earlier"],
                          "gold": key_order.index(x)} for x in pair]
                passages = [x["endpoint"] for x in key_order]
                if any(len(tokens(codec, "query", x["query"])) > WIDTH for x in views) or any(
                        len(tokens(codec, "passage", passage)) > WIDTH for passage in passages):
                    continue
                used.update(sa | sb)
                return {"id": ident, "family": stable(relation), "members": pair, "passages": passages, "views": views}
        return None

    # Advance the hash-ordered relation queues one pair at a time.
    pools = {relation: deque(sorted(bank, key=lambda row: stable(PROTOCOL + row["id"])))
             for relation, bank in sorted(groups.items(), key=lambda r: stable(r[0]))}
    pairs = []
    while pools and len(pairs) < NATURAL_TARGET:
        for relation in tuple(pools):
            one = take_pair(relation, pools[relation])
            if one is None:
                del pools[relation]
            else:
                pairs.append(one)
                if len(pairs) == NATURAL_TARGET:
                    break
    return pairs, {relation: len(rows) for relation, rows in groups.items()}


def build(args):
    previous = args.base / "frozen" / "binding-manifest.json"
    manifest = read(previous)
    assert manifest["protocol"] == PROTOCOL
    assert not manifest["controlled_passes_size"] and not manifest["native_passes_size"]
    reserved = set(args.reserved.read_text().split())
    codec = Tokenizer.from_file(str(args.tokenizer))
    assert digest(args.tokenizer) == manifest["encoder"]["files"]["tokenizer.json"]
    pilot = read(args.pilot)
    assert digest(args.pilot) == manifest["pilot_sha256"]
    pilot_ids = set().union(*({r["id"], *title_aliases(r["endpoint_title"])} for r in pilot["pilot_reservations"]))
    assert digest(args.musique) == manifest["source_musique"]
    assert [digest(p) for p in args.train] == manifest["source_hotpotqa"]["train"]
    previous_rows = {key: fixture(args.base, manifest, key) for key in manifest["panels"]}
    used = set().union(*map(known_bindings, previous_rows.values()), pilot_ids, reserve_musique_titles(args.musique, reserved),
                       prior_text([*args.train, *args.dev, args.twowiki], reserved))
    named = EXTENSIONS
    families = templates()["test"]
    hotpot = control_pool(args.train, codec, reserved, ("bridge",))
    twowiki = control_pool([args.twowiki], codec, reserved, ("compositional",))
    natural, natural_available = twowiki_cases(args.twowiki, codec, reserved, used)
    use_2wiki, audits2 = allocate(codec, twowiki, families, CONTROLLED_TARGET, used)
    use_train, audits_train = allocate(codec, hotpot, families, CONTROLLED_TARGET, used)
    new = dict(zip(named, (use_train, use_2wiki, natural), strict=True))
    out = args.output / "frozen"
    out.mkdir(parents=True, exist_ok=True)
    for key in previous_rows:
        copyfile(args.base / "frozen" / f"{key}.json", out / f"{key}.json")
        assert digest(out / f"{key}.json") == manifest["panel_sha256"][key]
    for key, rows in new.items():
        p = out / f"{key}.json"
        write_json(p, rows)
        manifest["panels"][key] = panel_digest(codec, rows)
        manifest["panel_sha256"][key] = digest(p)
    inspection = sorted((row for panel in new.values() for row in panel),
                        key=lambda r: stable(PROTOCOL + ":supplement-audit:" + r["id"]))[:40]
    assert len(inspection) == 40
    write_json(out / "selected-supplement-audit.json", inspection)
    manifest["supplement"] = {
        "original_manifest_sha256": digest(previous), "new_reservations_sha256": digest(args.reserved),
        "twowiki_source": {"publisher_split": args.twowiki_split, "sha256": digest(args.twowiki)},
        "supplement_audit_sha256": digest(out / "selected-supplement-audit.json"),
        "audit_attempts": {named[0]: audits_train, named[1]: audits2}, "native_candidates_by_relation": natural_available,
        "passes_size": {key: len(new[key]) >= CONTROLLED_MIN for key in named[:2]},
        "native_passes_size": len(natural) >= 80 and len({p["family"] for p in natural}) >= 25,
    }
    write_json(out / "binding-manifest.json", manifest)
    print({k: (len(v), len({r["family"] for r in v})) for k, v in new.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("base", "reserved", "pilot", "tokenizer", "musique", "twowiki", "output"):
        p.add_argument("--" + f, type=Path, required=True)
    for group in ("train", "dev"):
        p.add_argument("--" + group, type=Path, required=True, action="append")
    p.add_argument("--twowiki-split", choices=("train", "dev"), required=True)
    build(p.parse_args())
