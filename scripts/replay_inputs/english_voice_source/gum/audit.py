"""Source-only character-free audit of normalized English cross-voice pairs."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import warnings

from fetch_pinned_train import LOCK, canonical, git_blob, read_roster, specification


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def family(label):
    return label.split(":", 1)[0]


@dataclass(frozen=True)
class Token:
    pos: int
    form: str
    lemma: str
    tag: str
    features: tuple
    head: int
    label: str


@dataclass(frozen=True)
class Item:
    key: str
    document: str
    sentence: str
    genre: str
    lemma: str
    active: bool
    a_first: bool
    a_type: str
    b_type: str
    arguments: tuple


def read_file(raw, expected_source):
    sentences, spans, tokens = [], [], []
    sent_id = None
    sent_ids = set()
    document_ids = set()

    def close_sentence():
        nonlocal tokens, spans, sent_id
        if tokens:
            if sent_id is None or sent_id in sent_ids:
                raise ValueError("missing or duplicate corpus sentence ID")
            sent_ids.add(sent_id)
            sentences.append((sent_id, tokens, spans))
        tokens, spans, sent_id = [], [], None

    for line in raw.decode().splitlines():
        if not line:
            close_sentence()
        elif line.startswith("#"):
            if line.startswith("# sent_id = "):
                sent_id = line.split(" = ", 1)[1]
            elif line.startswith("# newdoc id = "):
                document_ids.add(line.split(" = ", 1)[1])
        else:
            parts = line.split("\t")
            if len(parts) != 10:
                raise ValueError("unexpected CoNLL-U column structure")
            idx, form, lemma, upos, _, features, head, rel, _, _ = parts
            if idx.isdecimal():
                tokens.append(Token(int(idx), form, lemma, upos, tuple(features.split("|")), int(head), rel))
            elif re.fullmatch(r"\d+-\d+", idx):
                spans.append(tuple(map(int, idx.split("-"))))
            elif not re.fullmatch(r"\d+\.\d+", idx):
                raise ValueError("malformed CoNLL-U token ID")
    close_sentence()
    if not sentences or (document_ids and document_ids != {expected_source}):
        raise ValueError("per-object source identity disagrees with explicit treebank declaration")
    return sentences, bool(document_ids)


def geometry_children(tokens):
    if [row.pos for row in tokens] != list(range(1, len(tokens) + 1)):
        raise ValueError("repeated or noncontiguous basic token IDs")
    child = defaultdict(list)
    for row in tokens:
        if row.head < 0 or row.head > len(tokens) or row.head == row.pos:
            raise ValueError("a basic role points outside its native sentence tree")
        child[row.head].append(row)
    if len(child[0]) != 1:
        raise ValueError("basic dependency tree has multiple roots")
    if len(descendants(child, child[0][0].pos, lambda _: True)) != len(tokens):
        raise ValueError("basic dependency tree does not reach every token")
    return child


def descendants(children, pos, allowed):
    reached = set()
    pending = [pos]
    while pending:
        source = pending.pop()
        if source in reached:
            raise ArithmeticError("cycle in basic dependency tree")
        reached.add(source)
        pending.extend(row.pos for row in children[source] if allowed(row))
    return reached


def voices(verb, children):
    labels = defaultdict(list)
    for word in children[verb.pos]:
        labels[word.label].append(word)
    if (len(labels["nsubj"]) == len(labels["obj"]) == 1
            and not any(labels[x] for x in ("nsubj:pass", "obl:agent", "aux:pass", "csubj:pass"))
            and "Voice=Pass" not in verb.features):
        return True, labels["nsubj"][0], labels["obj"][0], None, bool(labels["aux:pass"])
    if len(labels["nsubj:pass"]) != 1 or len(labels["obl:agent"]) != 1 or labels["nsubj"] or labels["obj"]:
        return None
    a, b = labels["obl:agent"][0], labels["nsubj:pass"][0]
    qualifier = [row for row in children[a.pos] if row.label == "case"]
    if (len(qualifier) != 1 or qualifier[0].tag != "ADP" or
            normalized(qualifier[0].form) != "by" or normalized(qualifier[0].lemma) != "by"):
        return False, a, b, None, bool(labels["aux:pass"])
    return False, a, b, qualifier[0].pos, bool(labels["aux:pass"])


def interval(points):
    return set(range(min(points), max(points) + 1))


def source_geometry(verb, endpoint_a, endpoint_b, by, rows, child, multiword, config):
    geometry = config["geometry"]
    nominal = set(geometry["nominal_edges"])
    excluded = set(geometry["clause_edge_boundaries"])
    allowed_tags = config["heads"]["allowed_nominal_upos"]
    if endpoint_a.tag not in allowed_tags or endpoint_b.tag not in allowed_tags:
        return None, "endpoint_not_nominal"
    a = descendants(child, endpoint_a.pos, lambda row: family(row.label) in nominal)
    b = descendants(child, endpoint_b.pos, lambda row: family(row.label) in nominal)
    if a != interval(a) or b != interval(b):
        return None, "discontinuous_core_nominal"
    predicate = {verb.pos, *(row.pos for row in child[verb.pos] if family(row.label) == "aux")}
    if by is not None:
        predicate.add(by)
    if a & b or (a | b) & predicate:
        return None, "overlapping_nominal_or_qualifier"
    full = interval(a | b | predicate)
    in_clause = descendants(child, verb.pos, lambda row: family(row.label) not in excluded)
    if not full <= in_clause:
        return None, "window_crosses_basic_clausal_boundary"
    if any(min(full) <= hi and max(full) >= lo for lo, hi in multiword):
        return None, "window_touches_unexpanded_multiword_source_token"
    role_a_first = max(a) < min(b)
    if role_a_first != (endpoint_a.pos < endpoint_b.pos):
        return None, "head_span_order_disagreement"
    forms = [normalized(" ".join(rows[pos - 1].form for pos in sorted(points))) for points in (a, b)]
    if not all(forms) or forms[0] == forms[1]:
        return None, "empty_or_repeated_exact_argument_wording"
    return (a, b, full, role_a_first, tuple(sha(x) for x in forms)), None


def extract(sentences, genre, config):
    doc_hash = sha([[normalized(token.form) for token in sentence] for _, sentence, _ in sentences])
    rows, loss, hist = [], Counter(), Counter()
    for sent_name, sentence, multiword in sentences:
        child = geometry_children(sentence)
        sent_hash = sha([normalized(token.form) for token in sentence])
        for token in sentence:
            if token.tag != config["heads"]["valid_verb_upos"] or token.lemma in ("", "_"):
                continue
            entry = voices(token, child)
            if entry is None:
                continue
            active, a, b, by, aux_pass = entry
            voice = "active" if active else "passive"
            hist[f"head_labels:{voice}"] += 1
            if not active and by is None:
                loss[f"{voice}:missing_exact_single_by_case"] += 1
                continue
            if not active:
                hist["explicit_by_with_aux_pass" if aux_pass else "explicit_by_without_aux_pass"] += 1
            checked, reason = source_geometry(token, a, b, by, sentence, child, multiword, config)
            if reason:
                loss[f"{voice}:{reason}"] += 1
                continue
            sa, sb, clause, a_first, forms = checked
            key = sha(("kam-gum-cross-voice-syntax-source-v1", doc_hash, sent_name, token.pos,
                       sorted(sa), sorted(sb), sorted(clause), by))
            rows.append(Item(key, doc_hash, sent_hash, genre, normalized(token.lemma), active,
                             a_first, a.tag, b.tag, forms))
    if sum(x for k, x in hist.items() if k.startswith("head_labels:")) != len(rows) + sum(loss.values()):
        raise ArithmeticError("voice criteria exclusions failed count reconciliation")
    return rows, doc_hash, hist, loss


def slot(row, same_genre, same_types):
    return (row.lemma, row.genre if same_genre else "pooled", row.a_first == row.active,
            row.a_type if same_types else "all")


def check_witness(rows, same_genre, same_types):
    rosters = ({row.document for row in rows}, {row.sentence for row in rows}, {row.key for row in rows})
    if any(len(roster) != len(rows) for roster in rosters) or len({w for row in rows for w in row.arguments}) != 2 * len(rows):
        raise ArithmeticError("chosen role sources are not globally disjoint")
    by_slot = defaultdict(list)
    for row in rows:
        by_slot[slot(row, same_genre, same_types)].append(row)
    seen_lemmas, pairs = set(), []
    genres = Counter()
    for key, matching in sorted(by_slot.items()):
        if len(matching) != 2 or key[0] in seen_lemmas:
            raise ArithmeticError("verb family has multiple or incomplete voice matches")
        active, passive = sorted(matching, key=lambda x: not x.active)
        if not active.active or passive.active or active.a_first == passive.a_first:
            raise ArithmeticError("matched role case does not reverse native A and B position")
        seen_lemmas.add(key[0])
        pairs.append((active.key, passive.key))
        genres.update((active.genre, passive.genre))
    return {"pairs": len(pairs), "lemma_families": len(seen_lemmas), "distinct_document_fingerprints": len(rows),
            "source_items_by_genre": dict(genres), "same_genre_matching": same_genre,
            "matching_same_type_inside_and_across_rows": same_types, "meets_gate": len(pairs) >= 12 and len(genres) >= 2,
            "pair_witness_sha256": sha(pairs)}


def solve(rows, same_genre, same_types, require_gate=False):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    cells = {(slot(row, same_genre, same_types), row.active) for row in rows}
    rows = sorted((row for row in rows if (slot(row, same_genre, same_types), not row.active) in cells),
                  key=lambda row: row.key)
    if not rows:
        empty = check_witness([], same_genre, same_types)
        empty["solver_status"] = "no_eligible_voice_cells"
        return empty
    collision = defaultdict(list)
    lemmas, genres, balance = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        for kind, token in (("doc", row.document), ("sent", row.sentence), *(('arg', w) for w in row.arguments)):
            collision[kind, token].append((i, 1))
        lemmas[row.lemma].append((i, 1))
        genres[row.genre].append((i, 1))
        balance[slot(row, same_genre, same_types)].append((i, 1 if row.active else -1))
    mapping = {genre: len(rows) + i for i, genre in enumerate(sorted(genres))} if require_gate else {}
    ri, ci, data, lb, ub = [], [], [], [], []

    def constrain(entries, lo, hi):
        for i, weight in entries:
            ri.append(len(lb))
            ci.append(i)
            data.append(weight)
        lb.append(lo)
        ub.append(hi)

    for terms in collision.values():
        if len(terms) > 1:
            constrain(terms, 0, 1)
    for terms in lemmas.values():
        constrain(terms, 0, 2)
    for terms in balance.values():
        constrain(terms, 0, 0)
    if require_gate:
        constrain(((i, 1) for i in range(len(rows))), 24, np.inf)
        constrain(((i, 1) for i in mapping.values()), 2, np.inf)
        for label, index in mapping.items():
            terms = genres[label]
            constrain(terms + [(index, -1)], 0, np.inf)
            constrain(terms + [(index, -len(terms))], -np.inf, 0)
    n = len(rows) + len(mapping)
    objective = np.zeros(n)
    objective[:len(rows)] = (-1 if not require_gate else 1) + np.arange(len(rows)) / (len(rows) + 1) ** 2
    matrix = coo_matrix((data, (ri, ci)), shape=(len(lb), n)).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads")
        fit = milp(objective, integrality=np.ones(n), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(matrix, lb, ub), options={"time_limit": 15.0, "threads": 1, "mip_rel_gap": 0.0})
    chosen = []
    if fit.x is not None:
        if np.max(np.abs(fit.x - np.rint(fit.x))) > 1e-5:
            raise ArithmeticError("fractional solution offered for exact source census")
        chosen = [row for row, selected in zip(rows, fit.x[:len(rows)], strict=True) if selected > 0.5]
    result = check_witness(chosen, same_genre, same_types)
    result["solver_status"] = {0: "optimal", 1: "time_or_resource_limit", 2: "infeasible"}.get(fit.status, "indeterminate")
    if require_gate and fit.status == 0 and not result["meets_gate"]:
        raise ArithmeticError("gate status and validated witness disagree")
    return result


def summary(rows, same_genre, types):
    keys = defaultdict(list)
    for row in rows:
        keys[slot(row, same_genre, types)].append(row)
    joint = 0
    present = set()
    for key, cell in keys.items():
        active = {x.document for x in cell if x.active}
        passive = {x.document for x in cell if not x.active}
        if active and passive and len(active | passive) >= 2:
            joint += 1
            present.add(key[0])
    cols = Counter((row.genre, "active" if row.active else "passive", "a_first" if row.a_first else "a_second") for row in rows)
    return {"eligible_joint_voice_cells": joint, "distinct_lemma_upper_bound": len(present),
            "source_items_by_genre_voice_order": {"/".join(k): v for k, v in sorted(cols.items())},
            "global_maximum": solve(rows, same_genre, types), "minimum_gate": solve(rows, same_genre, types, require_gate=True)}


def fixture():
    config = specification()
    header = "# sent_id = synthetic\n"
    active = "1\tThis\tthis\tDET\t_\t_\t2\tdet\t_\t_\n2\tdevice\tdevice\tNOUN\t_\t_\t3\tnsubj\t_\t_\n3\tcalls\tcall\tVERB\t_\t_\t0\troot\t_\t_\n4\tworkers\tworker\tNOUN\t_\t_\t3\tobj\t_\t_\n"
    passive = "1\tGuests\tguest\tNOUN\t_\t_\t3\tnsubj:pass\t_\t_\n2\twere\tbe\tAUX\t_\t_\t3\taux:pass\t_\t_\n3\tcalled\tcall\tVERB\t_\t_\t0\troot\t_\t_\n4\tby\tby\tADP\t_\t_\t5\tcase\t_\t_\n5\tclerks\tclerk\tNOUN\t_\t_\t3\tobl:agent\t_\t_\n"
    samples = []
    for relation in (active, passive):
        data, _ = read_file((header + relation).encode(), "fixture")
        sample, _, _, _ = extract(data, "news", config)
        samples.extend(sample)
    assert len(samples) == 2 and samples[0].a_first and not samples[1].a_first
    assert solve(samples, True, True)["pairs"] == 1
    data, _ = read_file((header + passive.replace("obl:agent", "obl:tmod")).encode(), "fixture")
    assert not extract(data, "news", config)[0]
    data, _ = read_file((header + passive.replace("\tby\tby\t", "\tfrom\tfrom\t")).encode(), "fixture")
    assert not extract(data, "news", config)[0]
    assert solve(samples, True, True, require_gate=True)["solver_status"] == "infeasible"


def run(private):
    import numpy
    import scipy
    config = specification()
    manifest, identity = read_roster(config["source"], private / "roster.json")
    items, articles, hist, lost = [], set(), Counter(), Counter()
    sentences, stated_ids = 0, 0
    for member in manifest["entries"]:
        path = private / "conllu" / Path(member["path"]).name
        raw = path.read_bytes()
        if len(raw) != member["bytes"] or git_blob(raw) != member["git_blob"]:
            raise ValueError("licensed native training source digest mismatch")
        prepared, stated = read_file(raw, path.stem)
        found, article, counts, exclusions = extract(prepared, member["genre"], config)
        items.extend(found)
        articles.add(article)
        hist.update(counts)
        lost.update(exclusions)
        sentences += len(prepared)
        stated_ids += stated
    no_pronouns = [row for row in items if row.a_type != "PRON" and row.b_type != "PRON"]
    same_type = [row for row in no_pronouns if row.a_type == row.b_type]
    return {"protocol": config["protocol"], "protocol_sha256": LOCK, "source_metadata": config["source"],
            "private_roster_sha256": identity, "nontrain_document_overlap": manifest["held_out_overlap"],
            "unique_ordered_document_fingerprints": len(articles), "explicit_source_document_ids": stated_ids,
            "sentences": sentences, "eligible_geometry_counts": dict(Counter("active" if row.active else "passive" for row in items)),
            "eligible_no_pronouns": dict(Counter("active" if row.active else "passive" for row in no_pronouns)),
            "eligible_no_pronouns_equal_type": dict(Counter("active" if row.active else "passive" for row in same_type)),
            "publisher_role_label_counts": dict(hist), "exclusions": dict(lost),
            "primary_same_genre": summary(items, True, False), "pooled_genre_sensitivity": summary(items, False, False),
            "no_pronoun_sensitivity": summary(no_pronouns, True, False),
            "no_pronoun_equal_type_sensitivity": summary(same_type, True, True),
            "runtime": {"numpy": numpy.__version__, "scipy": scipy.__version__},
            "audit_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--private", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.self_test:
        fixture()
        print("Generated same-lemma, explicit by-passive, reversed order and count-gate fixtures passed")
        return
    if not args.private or not args.out:
        parser.error("expected committed native source directory and aggregate-only destination")
    output = run(args.private)
    with args.out.open("x") as out:
        out.write(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
