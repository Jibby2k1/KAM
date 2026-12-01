"""Verify publisher-anchored controlled passivization without saving natural examples."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import warnings

LOCK = "7b02be5683b72a8fc9b273e48d5c90d7a382f27afc39c5d03ebc7af342f5df8c"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError("source artifact changed relative to its fixed published checksum")
    return data


def normalized(text):
    import unicodedata
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def protocol():
    return json.loads(pinned(Path(__file__).with_name("protocol.json"), LOCK))


@dataclass(frozen=True)
class Source:
    document: str
    sentence: str
    genre: str
    lemma: str
    form: str
    geometry: str
    arguments: tuple


def prepare_native(folder, spec):
    prior = spec["native_result"]
    pinned(folder / "audit.py", prior["audit_sha256"])
    pinned(folder / "fetch_pinned_train.py", prior["fetch_sha256"])
    pinned(folder / "protocol.json", prior["protocol_sha256"])
    native_aggregate = json.loads(pinned(folder / "aggregate.json", prior["aggregate_sha256"]))
    sys.path.insert(0, str(folder))
    import audit
    import fetch_pinned_train as fetch
    if Path(audit.__file__).parent != folder or Path(fetch.__file__).parent != folder:
        raise ValueError("historical core not imported from its pinned source directory")
    config = fetch.specification()
    private = folder / "private"
    manifest, identity = fetch.read_roster(config["source"], private / "roster.json")
    if identity != native_aggregate["private_roster_sha256"]:
        raise ValueError("old private corpus commitment no longer matches")
    documents, items = {}, []
    for record in manifest["entries"]:
        path = private / "conllu" / Path(record["path"]).name
        raw = path.read_bytes()
        if len(raw) != record["bytes"] or fetch.git_blob(raw) != record["git_blob"]:
            raise ValueError("native source byte verification failed")
        parsed, _ = audit.read_file(raw, path.stem)
        candidates, doc, _, _ = audit.extract(parsed, record["genre"], config)
        if doc in documents:
            raise ValueError("archive document uniqueness has changed")
        documents[doc] = (record["genre"], parsed, supplement_xpos(raw))
        items.extend(candidates)

    checks = {"primary_same_genre": (True, False, items), "pooled_genre_sensitivity": (False, False, items)}
    without_pronouns = [item for item in items if item.a_type != "PRON" and item.b_type != "PRON"]
    checks.update({"no_pronoun_sensitivity": (True, False, without_pronouns),
                   "no_pronoun_equal_type_sensitivity": (True, True, [item for item in without_pronouns if item.a_type == item.b_type])})
    touched, excluded_count = set(), {}
    validator = audit.check_witness
    for key in prior["held_native_witnesses"]:
        same_genre, same_types, rows = checks[key]
        local = []

        def record_selection(selected, *args):
            local.extend(row.document for row in selected)
            return validator(selected, *args)

        with patch.object(audit, "check_witness", record_selection):
            result = audit.solve(rows, same_genre, same_types)
        if result != native_aggregate[key]["global_maximum"] or len(local) != result["distinct_document_fingerprints"]:
            raise ArithmeticError("past complete witness could not be exactly reproduced")
        touched.update(local)
        excluded_count[key] = len(local)
    return audit, config, documents, touched, excluded_count


def supplement_xpos(data):
    parsed = defaultdict(dict)
    sentence_id = None
    for line in data.decode().splitlines():
        if line.startswith("# sent_id = "):
            sentence_id = line.split(" = ", 1)[1]
        elif line and not line.startswith("#"):
            fields = line.split("\t")
            if fields[0].isdecimal():
                if sentence_id is None or int(fields[0]) in parsed[sentence_id]:
                    raise ValueError("XPOS supplement failed exact integer token join")
                parsed[sentence_id][int(fields[0])] = fields[4]
    return parsed


def surface(points, rows):
    return [rows[i - 1] for i in sorted(points)]


def first_letter(word, make_initial):
    text = word.form
    if not text or not text[0].isalpha() or word.tag == "PROPN":
        return text if word.tag == "PROPN" and text and text[0].isalpha() else None
    if not (text.islower() or text.istitle()):
        return None
    result = (text[0].upper() if make_initial else text[0].lower()) + text[1:]
    return result if normalized(result) == normalized(text) else None


def transform(subject, verb, object_, number):
    if number not in {"Sing", "Plur"}:
        raise ValueError("explicit publisher noun agreement is required")
    old_a, old_b = [word.form for word in subject], [word.form for word in object_]
    new_a = [first_letter(subject[0], False), *old_a[1:]]
    new_b = [first_letter(object_[0], True), *old_b[1:]]
    if new_a[0] is None or new_b[0] is None:
        return None
    auxiliary = {"Sing": "was", "Plur": "were"}[number]
    tokens = [*new_b, auxiliary, verb.form, "by", *new_a, "."]
    slot_b = (0, len(new_b))
    slot_a = (len(new_b) + 3, len(tokens) - 1)
    if (slot_a[0] <= slot_b[1] or normalized(" ".join(tokens[slice(*slot_a)])) != normalized(" ".join(old_a))
            or normalized(" ".join(tokens[slice(*slot_b)])) != normalized(" ".join(old_b))
            or tokens[len(new_b):len(new_b) + 3] != [auxiliary, verb.form, "by"]):
        raise ArithmeticError("controlled render violated source span/surface identity")
    return tokens, slot_a, slot_b


def census(audit, config, spec, documents, excluded):
    actives, anchors, stages = [], [], Counter()
    forbidden = set(spec["active_source_rules"]["negators"])
    for document, (genre, parsed, xpos) in sorted(documents.items()):
        if document in excluded:
            continue
        for sent_id, tokens, mwt in parsed:
            children = audit.geometry_children(tokens)
            if set(xpos[sent_id]) != {word.pos for word in tokens}:
                raise ValueError("GUM XPOS and basic release use different coordinates")
            sentence = audit.sha([normalized(token.form) for token in tokens])
            for verb in tokens:
                if verb.tag != "VERB" or verb.lemma == "_" or not verb.form.isalpha():
                    continue
                entry = audit.voices(verb, children)
                if entry is None:
                    continue
                active, a, b, by, _ = entry
                label = "active" if active else "anchor"
                stages[label + ":native_grammatical_labels"] += 1
                if not active and (by is None or xpos[sent_id][verb.pos] != "VBN" or "VerbForm=Part" not in verb.features):
                    stages["anchor:excluded_explicit_past_participle_check"] += 1
                    continue
                if active and (verb.head != 0 or xpos[sent_id][verb.pos] != "VBD"
                        or not {"VerbForm=Fin", "Tense=Past"} <= set(verb.features)):
                    stages["active:excluded_finite_root_past"] += 1
                    continue
                geometry, reason = audit.source_geometry(verb, a, b, by, tokens, children, mwt, config)
                if reason:
                    stages[label + ":excluded_parent_geometry"] += 1
                    continue
                sa, sb, clause, first, words = geometry
                if active:
                    if mwt or any(w.tag in ("PRON", "AUX") or (w.tag == "VERB" and verb.pos != w.pos)
                            or w.label == "neg" or "Polarity=Neg" in w.features or normalized(w.form) in forbidden for w in tokens):
                        stages["active:excluded_pronoun_aux_negation_extra_verb_or_mwt"] += 1
                        continue
                    form_order = sorted(sa) + [verb.pos] + sorted(sb) + [tokens[-1].pos]
                    if (a.tag not in ("NOUN", "PROPN") or b.tag not in ("NOUN", "PROPN") or not first
                            or tokens[-1].form != "." or tokens[-1].label != "punct" or tokens[-1].head != verb.pos
                            or any(w.tag == "PUNCT" for w in tokens[:-1]) or form_order != [w.pos for w in tokens]):
                        stages["active:excluded_exact_subject_verb_object_period_layout"] += 1
                        continue
                    numbers = {f.split("=", 1)[1] for f in b.features if f in ("Number=Sing", "Number=Plur")}
                    if len(numbers) != 1:
                        stages["active:excluded_explicit_object_agreement"] += 1
                        continue
                    rendered = transform(surface(sa, tokens), verb, surface(sb, tokens), numbers.pop())
                    if rendered is None:
                        stages["active:excluded_case_change_shape"] += 1
                        continue
                row = Source(document, sentence, genre, normalized(verb.lemma), verb.form,
                             audit.sha(("kam-gum-anchored-controlled-passive-source-v1", document, sentence,
                                        verb.pos, sorted(sa), sorted(sb), sorted(clause))), words)
                (actives if active else anchors).append(row)
                stages[label + ":through_all_geometry_checks"] += 1
    return actives, anchors, stages


def diagnose(audit, actives, anchors, detailed=True):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    by_word = defaultdict(list)
    for anchors_ in anchors:
        by_word[anchors_.lemma, anchors_.form].append(anchors_)
    possible = sorted(((a, w) for a in actives for w in by_word[a.lemma, a.form] if a.document != w.document
                       and a.sentence != w.sentence), key=lambda x: (x[0].geometry, x[1].geometry))
    if not possible:
        return {"forms_after_disjoint_attestation": 0, "candidate_assignments": 0, "max_pairs": 0,
                "solver_status": "no_exact_attested_pairs", "meets_gate": False}
    limits, active_genres = defaultdict(list), defaultdict(list)
    for i, (a, w) in enumerate(possible):
        for key in (("L", a.lemma), ("D", a.document), ("D", w.document), ("S", a.sentence), ("S", w.sentence),
                    *(("W", h) for h in a.arguments)):
            limits[key].append(i)
        active_genres[a.genre].append(i)

    def solve(require_gate):
        ri, ci, data, lower, upper = [], [], [], [], []

        def constraint(terms, lo, hi):
            for i_, v in terms:
                ri.append(len(lower))
                ci.append(i_)
                data.append(v)
            lower.append(lo)
            upper.append(hi)

        for indices in limits.values():
            if len(indices) > 1:
                constraint(((i, 1) for i in indices), 0, 1)
        genre_flags = {genre: len(possible) + i for i, genre in enumerate(sorted(active_genres))} if require_gate else {}
        if require_gate:
            constraint(((i, 1) for i in range(len(possible))), 12, np.inf)
            constraint(((i, 1) for i in genre_flags.values()), 2, np.inf)
            for genre, index in genre_flags.items():
                terms = [(i, 1) for i in active_genres[genre]]
                constraint(terms + [(index, -1)], 0, np.inf)
                constraint(terms + [(index, -len(terms))], -np.inf, 0)
        n = len(possible) + len(genre_flags)
        vector = np.zeros(n)
        vector[:len(possible)] = (-1 if not require_gate else 1) + np.arange(len(possible)) / (len(possible) + 1) ** 2
        matrix = coo_matrix((data, (ri, ci)), shape=(len(lower), n)).tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads")
            fit = milp(vector, integrality=np.ones(n), bounds=Bounds(0, 1), constraints=LinearConstraint(matrix, lower, upper),
                       options={"time_limit": 15.0, "threads": 1, "mip_rel_gap": 0.0})
        selected = []
        if fit.x is not None:
            if np.max(np.abs(fit.x - np.rint(fit.x))) > 1e-5:
                raise ArithmeticError("non-integral source witness")
            selected = [row for row, value in zip(possible, fit.x[:len(possible)], strict=True) if value > 0.5]
        doc = {row.document for pair in selected for row in pair}
        sent = {row.sentence for pair in selected for row in pair}
        words = {word for a, _ in selected for word in a.arguments}
        lemmas = {a.lemma for a, _ in selected}
        genres = Counter(a.genre for a, _ in selected)
        if not len(doc) == len(sent) == len(words) == 2 * len(selected) or len(lemmas) != len(selected):
            raise ArithmeticError("independent readback found repeated source role or lemma")
        if any(a.form != w.form or a.lemma != w.lemma for a, w in selected):
            raise ArithmeticError("same lemma plus exact surface agreement failed")
        meets_gate = len(selected) >= 12 and len(genres) >= 2
        if fit.status == 0 and require_gate and not meets_gate:
            raise ArithmeticError("verified count does not reach the asserted gate")
        return {"pairs": len(selected), "unique_articles": len(doc), "unique_lemmas": len(lemmas), "active_genres": dict(genres),
                "witness_sha256": audit.sha([(a.geometry, w.geometry) for a, w in selected]), "meets_gate": meets_gate,
                "solver_status": {0: "optimal", 1: "time_or_resource_limit", 2: "infeasible"}.get(fit.status, "indeterminate")}
    return {"candidate_assignments": len(possible), "different_lemma_form_keys": len({(a.lemma, a.form) for a, _ in possible}),
            "distinct_lemma_ceiling": len({a.lemma for a, _ in possible}), "eligible_active_sentences_after_attestation": len({a.sentence for a, _ in possible}),
            "maximum": solve(False), "minimum_gate": solve(True)}


def fixture():
    from types import SimpleNamespace
    def word(form, tag="NOUN"):
        return SimpleNamespace(form=form, tag=tag)
    single = transform([word("The", "DET"), word("technician")], word("closed", "VERB"),
                       [word("the", "DET"), word("valve")], "Sing")
    assert single == (["The", "valve", "was", "closed", "by", "the", "technician", "."], (5, 7), (0, 2))
    plural = transform([word("Marin", "PROPN")], word("cut", "VERB"), [word("the", "DET"), word("sheets")], "Plur")
    assert plural == (["The", "sheets", "were", "cut", "by", "Marin", "."], (5, 6), (0, 2))
    assert transform([word("THE", "DET")], word("cut", "VERB"), [word("sheets")], "Plur") is None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        fixture()
        print("Generated singular/plural, native lexical-surface and disjoint role remap fixtures passed")
        return
    if not (args.source and args.out):
        parser.error("expected immutable prior train archive and aggregate destination")
    spec = protocol()
    audit, old, docs, excluded, constituents = prepare_native(args.source.resolve(), spec)
    active, anchor, counts = census(audit, old, spec, docs, excluded)
    result = {"protocol": spec["protocol"], "protocol_sha256": LOCK, "prior_result": spec["native_result"],
              "exact_prior_maximum_witness_article_counts": constituents,
              "union_excluded_prior_native_witness_articles": len(excluded), "eligible_unreused_author_train_articles": len(docs) - len(excluded),
              "active_candidates_before_attestation": len(active), "exact_native_passive_anchor_candidates": len(anchor),
              "eligible_active_genre_counts": dict(Counter(row.genre for row in active)),
              "native_passive_anchor_genre_counts": dict(Counter(row.genre for row in anchor)),
              "active_and_passive_exclusion_census": dict(counts), "matching_result": diagnose(audit, active, anchor),
              "audit_sha256": digest(Path(__file__).read_bytes())}
    with args.out.open("x") as out:
        out.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
