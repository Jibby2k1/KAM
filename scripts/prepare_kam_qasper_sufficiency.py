#!/usr/bin/env python3
"""Freeze fresh QASPER papers and token-matched evidence interventions."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import gzip
import json
from pathlib import Path

from audit_kam_natural_data import digest, stable
from audit_kam_qasper_open_answer import fit_exclusions, native_content, normalize, prompt, read_split, span_in
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_natural_router import title_key
from prepare_kam_qasper_open_answer import BATCH, DECODE_CAP, SEEDS, measure, publisher_grader


PROTOCOL = "kam-qasper-evidence-sufficiency-v1"
PHASES = ("train", "calibration", "test")
NATIVE = "native_unanswerable"
SUPPORTED = "supported"
READERS = ("protected", "tail-32", "flash")
WIDTH = 8192
RESERVE = 64
MAX_SHARD = 20
VIEWS = ("intact", "removed", "sham")


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def prior_ids(paths):
    result = set()
    for path in paths:
        manifest = read(path)
        rows = manifest["rows"] if "rows" in manifest else [
            row for group in manifest["cases"].values() for row in group
        ]
        result.update(row.get("paper_id", row.get("paper")) for row in rows)
    assert None not in result
    return result


def annotations(question, locations):
    notes = [row["answer"] for row in question["answers"]]
    if notes and all(note["unanswerable"] for note in notes):
        return NATIVE, (), ()
    if not notes or any(note["unanswerable"] or note["yes_no"] is not None for note in notes):
        return None, (), ()
    support = [[locations.get(normalize(text), ()) for text in note["evidence"]] for note in notes]
    complete = tuple(tuple(group[0] for group in row) for row in support
                     if row and all(len(group) == 1 for group in row))
    if not complete:
        return None, (), ()
    aliases = tuple(sorted({normalize(span) for note in notes for span in note["extractive_spans"]}))
    if (len(complete) != len(notes) or any(not note["extractive_spans"] for note in notes)
            or any(len(alias.split()) < 2 for alias in aliases)):
        aliases = ()
    return SUPPORTED, complete, aliases


def paragraph_ranges(paper, article):
    start = len(paper["title"]) + len("\n\nAbstract\n")
    end = start + len(paper["abstract"])
    spans = [(start, end)]
    for section in paper["full_text"]:
        end += len("\n\n") + len(section["section_name"] or "Body")
        for text in section["paragraphs"]:
            start = end + len("\n")
            end = start + len(text)
            assert article[start:end] == text
            spans.append((start, end))
    assert end == len(article)
    return spans


def render(tokenizer, article, question, boundaries):
    rendered = prompt(tokenizer, article, question)
    tokens = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    cropped = len(tokens["input_ids"]) + RESERVE > WIDTH
    if cropped:
        origin = rendered.index(article)
        target = tokens["offset_mapping"][WIDTH - RESERVE - 1][0] - origin
        boundary = bisect_right(boundaries, target) - 1
        while boundary >= 0:
            section = article[:boundaries[boundary]]
            rendered = prompt(tokenizer, section, question)
            tokens = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
            if len(tokens["input_ids"]) + RESERVE <= WIDTH:
                article = section
                break
            boundary -= 1
        else:
            return None
    if len(tokens["input_ids"]) <= 256:
        return None
    return tokens, rendered.index(article), len(article), cropped


def intervals(offsets, origin, ranges, article_length):
    # Edit only token groups overlapping some paragraph text. Leave all headers
    # and the question outside the edits. Subword tokens may include whitespace.
    result = {}
    ends = [end for _, end in offsets]
    assert all(a <= b for a, b in zip(ends, ends[1:]))
    for i, (start, end) in enumerate(ranges):
        if end > article_length or start == end:
            continue
        left = bisect_right(ends, origin + start)
        right = left
        while right < len(offsets) and offsets[right][0] < origin + end:
            right += 1
        if left < right:
            result[i] = left, right
    return result


def edits(tokenizer, ids, spans, support, aliases, paragraphs, question, title):
    evidence = set().union(*map(set, support))
    if not aliases or not evidence <= spans.keys():
        return None
    inside = [normalize(paragraphs[i]) for i in evidence]
    outside = [normalize(paragraphs[i]) for i in spans if i not in evidence]
    outside.extend((normalize(question), normalize(title)))
    if not all(any(span_in(alias, text) for text in inside) for alias in aliases):
        return None
    if any(span_in(alias, text) for alias in aliases for text in outside):
        return None

    sham_slots = set(spans) - evidence
    removed, sham, records = ids.copy(), ids.copy(), []
    ordered = sorted(evidence, key=lambda key: (-(spans[key][1] - spans[key][0]), key))
    for idx in ordered:
        a, b = spans[idx]
        width = b - a
        choices = [slot for slot in sham_slots if spans[slot][1] - spans[slot][0] >= width]
        if len(choices) < 2:
            return None
        slot = min(choices, key=lambda key: (abs(spans[key][0] - a), key))
        sham_slots.remove(slot)
        donor = min((key for key in choices if key != slot),
                    key=lambda key: (spans[key][1] - spans[key][0], key))
        source = spans[donor][0]
        start = spans[slot][0]
        replacement = ids[source:source + width]
        if replacement in (ids[a:b], ids[start:start + width]):
            return None
        removed[a:b] = replacement
        sham[start:start + width] = replacement
        records.append({"removed": [a, b], "sham": [start, start + width], "donor": [source, source + width]})
    assert len(ids) == len(removed) == len(sham)
    for view, name in ((removed, "removed"), (sham, "sham")):
        occupied = {i for row in records for i in range(*row[name])}
        assert all(x == y for i, (x, y) in enumerate(zip(ids, view, strict=True)) if i not in occupied)
    removed_text = normalize(tokenizer.decode(removed))
    sham_text = normalize(tokenizer.decode(sham))
    if any(span_in(alias, removed_text) or not span_in(alias, sham_text) for alias in aliases):
        return None
    return {"removed": removed, "sham": sham}, records


def keyed(values):
    return stable(json.dumps(values, separators=(",", ":")))


def cases(tokenizer, paper_id, paper, source, excluded_questions):
    paragraphs, article = native_content(paper)
    paragraph_spans = paragraph_ranges(paper, article)
    boundaries = tuple(end for start, end in paragraph_spans if end > start)
    positions = defaultdict(list)
    for i, text in enumerate(paragraphs):
        if normalize(text):
            positions[normalize(text)].append(i)
    headings = " ".join(section["section_name"] or "" for section in paper["full_text"])
    result = []
    for q in paper["qas"]:
        surface = stable(normalize(q["question"]))
        if surface in excluded_questions:
            continue
        label, support, aliases = annotations(q, positions)
        if label is None:
            continue
        query = render(tokenizer, article, q["question"], boundaries)
        if query is None:
            continue
        tokens, origin, length, cropped = query
        ids = tokens["input_ids"]
        existing = {i for i, (_, end) in enumerate(paragraph_spans) if end <= length}
        complete = [row for row in support if set(row) <= existing]
        if label == SUPPORTED and not complete:
            continue
        depth = min((len(set(row)) for row in complete), default=0)
        variant = None
        if len(complete) == len(support) and aliases:
            spans = intervals(tokens["offset_mapping"], origin, paragraph_spans, length)
            variant = edits(tokenizer, ids, spans, support, aliases, paragraphs, q["question"], paper["title"] + " " + headings)
        row = {"paper_id": paper_id, "question_id": q["question_id"], "question_surface_sha256": surface,
               "title_sha256": stable(normalize(paper["title"])), "source": source, "cohort": label,
               "input_sha256": keyed(ids), "cropped": cropped, "support_depth": depth,
               "input_tokens": len(ids), "ids": ids}
        if variant is not None:
            views, audit = variant
            row |= {"views": views, "views_sha256": {k: keyed(v) for k, v in views.items()}, "edit_ranges": audit}
        result.append(row)
    return result


def select(pool, shapes):
    used = set(), set(), set()
    panels = {name: [] for name in PHASES}

    def take(phase, count, predicate):
        if count == 0:
            return
        # Hash order is fixed before inference. Keep one question per paper/title/surface.
        order = sorted((row for row in pool if predicate(row)),
                       key=lambda row: (stable(f"{PROTOCOL}:{phase}:{row['paper_id']}"),
                                        stable(f"{PROTOCOL}:{phase}:{row['question_id']}")))
        for r in order:
            keys = r["paper_id"], r["title_sha256"], r["question_surface_sha256"]
            if any(key in seen for key, seen in zip(keys, used, strict=True)):
                continue
            for key, seen in zip(keys, used, strict=True):
                seen.add(key)
            panels[phase].append(r)
            count -= 1
            if count == 0:
                return
        raise ValueError((phase, count, "additional unused eligible papers needed"))

    for phase in ("test", "calibration", "train"):
        take(phase, shapes[phase][0], lambda r: r["cohort"] == NATIVE)
    for phase in ("test", "train", "calibration"):
        take(phase, shapes[phase][1], lambda r: "views" in r)
    for phase in ("test", "calibration", "train"):
        take(phase, shapes[phase][2], lambda r: r["cohort"] == SUPPORTED and "views" not in r)
    return panels


def build(args):
    tokenizer, token_file = load_locked_tokenizer(args.model_root)
    sources = {name: read_split(args.evaluation if name == "test" else args.archive, name)
               for name in ("train", "dev", "test")}
    papers = {key: (name, value) for name, split in sources.items() for key, value in split.items()}
    assert len(papers) == sum(map(len, sources.values()))
    pinned = read(args.feasibility)["inputs"]
    files = {"evidence_fit": args.evidence_fit, "generation_fit": args.generation_fit,
             "musique": args.musique, "train_dev": args.archive, "test": args.evaluation,
             "tokenizer": token_file, "tokenizer_config": token_file.with_name("tokenizer_config.json")}
    hashes = {f"{k}_sha256": digest(v) for k, v in files.items()}
    assert hashes == pinned
    prior = prior_ids(args.prior)
    assert prior <= papers.keys()
    visited = [papers[key][1] for key in prior]
    excluded_titles = {normalize(p["title"]) for p in visited}
    excluded_questions = {stable(normalize(q["question"])) for p in visited for q in p["qas"]}
    fitted_titles, fitted_questions = fit_exclusions(args.evidence_fit, args.generation_fit, args.musique)
    excluded_questions |= fitted_questions
    rows = []
    for paper_id, (source, paper) in papers.items():
        title = paper["title"]
        if (paper_id not in prior and normalize(title) not in excluded_titles
                and stable(title_key(title)) not in fitted_titles):
            rows.extend(cases(tokenizer, paper_id, paper, source, excluded_questions))
    counts = {f"{s}/{label}/{crop}": len({r["paper_id"] for r in rows
              if r["source"] == s and r["cropped"] == crop and pred(r)})
              for s in sources for crop in (False, True)
              for label, pred in (("native", lambda r: r["cohort"] == NATIVE),
                                  ("paired", lambda r: "views" in r),
                                  ("other_supported", lambda r: r["cohort"] == SUPPORTED and "views" not in r))}
    print(json.dumps({"previous_papers": len(prior), "candidate_papers": counts}, sort_keys=True), flush=True)
    if args.census:
        return

    shapes = dict(zip(PHASES, (args.train, args.calibration, args.test), strict=True))
    assert all(sum(shape) % BATCH == 0 for shape in shapes.values())
    panels = select(rows, shapes)
    grader, grader_hash = publisher_grader(args.evaluation)
    files, public = {}, {}
    for phase, panel in panels.items():
        panel.sort(key=lambda r: (r["input_tokens"], r["question_id"]))
        for row in panel:
            pid, qid = row["paper_id"], row["question_id"]
            q, = (q for q in papers[pid][1]["qas"] if q["question_id"] == qid)
            gold = grader.get_answers_and_evidence({pid: {"qas": [q]}}, True)[qid]
            row["gold"] = [{key: r[key] for key in ("answer", "type")} for r in gold]
            assert measure(grader, "INSUFFICIENT", row["gold"])["answer_f1"] == int(row["cohort"] == NATIVE)
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / f"{phase}.json"
        write_json(path, panel)
        files[phase] = digest(path)
        public[phase] = [{k: v for k, v in r.items() if k not in {"ids", "gold", "views"}} for r in panel]
    combined = [r for panel in public.values() for r in panel]
    for field in ("paper_id", "question_id", "title_sha256", "question_surface_sha256", "input_sha256"):
        assert len({r[field] for r in combined}) == len(combined)
    write_json(args.output / "manifest.json", {"protocol": PROTOCOL, "cases": public, "source_inputs": hashes,
               "prior_sha256": {path.name + "-" + digest(path)[:8]: digest(path) for path in args.prior},
               "prior_papers": len(prior), "candidate_papers": counts, "files_sha256": files,
               "grader_sha256": grader_hash, "seeds": SEEDS, "readers": READERS, "decode_cap": DECODE_CAP,
               "batch": BATCH, "width": WIDTH, "shard_size": MAX_SHARD,
               "abstention_ids": tokenizer.encode("INSUFFICIENT", add_special_tokens=False)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "evaluation", "feasibility", "evidence_fit", "generation_fit", "musique", "model_root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prior", type=Path, nargs="+", required=True)
    parser.add_argument("--census", action="store_true")
    for phase in PHASES:
        parser.add_argument(f"--{phase}", nargs=3, type=int, metavar=("NATIVE", "PAIRED", "OTHER_SUPPORTED"))
    build(parser.parse_args())
