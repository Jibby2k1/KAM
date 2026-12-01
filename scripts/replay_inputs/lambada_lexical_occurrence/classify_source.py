"""Create blinded whole-word recurrence strata from the pinned E164 source."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import unicodedata

import regex

ROOT = Path(__file__).resolve().parent
P = ROOT / "protocol.json"
CONNECTORS = {"'", "\u2019", "-", "\u2010", "\u2011"}
BASE = r"[\p{L}\p{N}]"
BODY = r"[\p{L}\p{M}\p{N}]*"
JOINS = "['’‐‑-]"
REFERENCE = regex.compile(rf"{BASE}{BODY}(?:{JOINS}{BASE}{BODY})*", regex.VERSION1)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def save(path, obj):
    with path.open("xb") as out:
        out.write(encode(obj))
    return sha(path)


def norm(text):
    return unicodedata.normalize("NFKC", text).casefold()


def family(char):
    return unicodedata.category(char)[0]


def word_spans(text):
    kinds = [family(c) for c in text]
    i = 0
    spans = []
    while i < len(text):
        if kinds[i] not in "LN":
            i += 1
            continue
        start = i
        i += 1
        while i < len(text):
            if kinds[i] in "LMN":
                i += 1
            elif text[i] in CONNECTORS and i + 1 < len(text) and kinds[i + 1] in "LN":
                i += 2
            else:
                break
        if "L" in kinds[start:i]:
            spans.append((start, i))
    return spans


def independent_spans(text):
    return [m.span() for m in REFERENCE.finditer(text) if regex.search(r"\p{L}", m[0])]


def checked_spans(text):
    a = word_spans(text)
    b = independent_spans(text)
    assert a == b
    return a


def supported_target(target):
    raw = target.strip()
    canon = norm(raw)
    if not raw or not canon:
        return None
    if checked_spans(raw) != [(0, len(raw))] or checked_spans(canon) != [(0, len(canon))]:
        return None
    return canon


def source_context_target(text):
    head, mark, tail = text.rpartition(" ")
    assert mark and tail and head.rstrip()
    stripped = head.rstrip()
    extra = head[len(stripped):]
    return stripped, extra + mark + tail


def checked_offsets(offsets, text_width):
    assert all(len(p) == 2 and all(type(x) is int for x in p) and
               0 <= p[0] <= p[1] <= text_width for p in offsets)
    return offsets


def match_status(span, offsets, cut):
    a, b = span
    touched, covered = [], set()
    for i, (lo, hi) in enumerate(offsets):
        if lo < hi and lo < b and hi > a:
            touched.append(i)
            covered.update(range(max(a, lo), min(b, hi)))
    if len(covered) != b-a:
        return "uncovered_match_offset"
    assert touched
    if max(touched) < cut:
        return "distal"
    if min(touched) >= cut:
        return "local"
    return "crossing_match"


def classify(context, literal_target, offsets, local_width):
    checked_offsets(offsets, len(context))
    source_spans = checked_spans(context)
    target = supported_target(literal_target)
    if target is None:
        return "crossing_or_unsupported", "target_not_one_lexical_word", 0
    candidates = [s for s in source_spans if norm(context[s[0]:s[1]]) == target]
    if not candidates:
        return "no_exact_occurrence", None, 0
    cut = max(0, len(offsets) - local_width)
    seen = {match_status(span, offsets, cut) for span in candidates}
    for reason in ("uncovered_match_offset", "crossing_match"):
        if reason in seen:
            return "crossing_or_unsupported", reason, len(candidates)
    return {frozenset(("local",)): "local_only", frozenset(("distal",)): "distal_only",
            frozenset(("local", "distal")): "both"}[frozenset(seen)], None, len(candidates)


def loaded_source(args, cfg):
    from transformers import AutoTokenizer, __version__ as hf_version
    from tokenizers import __version__ as tokenizers_version

    assert (hf_version, tokenizers_version, unicodedata.unidata_version) == (
        cfg["transformers"], cfg["tokenizers"], cfg["unicode_database"])
    parent = args.parent
    pins = cfg["registered_parent"]
    cases = (
        ("source.py", "source_script_sha256"),
        ("source-v1/source-receipt.json", "source_receipt_sha256"),
        ("gpu-design/plan.json", "scoring_plan_sha256"),
        ("gpu-design/grade_local.py", "scorer_source_sha256"),
    )
    assert all(sha(parent / relative) == pins[k] for relative, k in cases)
    parent_plan = read(parent / "gpu-design/plan.json")
    assert parent_plan["local_context"] == cfg["local_context_tokens"] and parent_plan["rows"] == cfg["rows"]
    assert parent_plan["source_receipt_sha256"] == pins["source_receipt_sha256"]
    source = read(parent / "source-v1/source-receipt.json")
    assert all(sha(args.tokenizer / name) == h for name, h in source["stack_tokenizer_file_pins"].items())
    file = parent / "source.py"
    module_spec = spec_from_file_location("parent_source", file)
    adapter = module_from_spec(module_spec)
    module_spec.loader.exec_module(adapter)
    texts = adapter.source_rows()
    assert len(texts) == cfg["rows"]
    wire_path = parent / "source-v1/private-held.json"
    group_path = parent / "source-v1/private-groups.json"
    assert sha(wire_path) == source["held_wire_sha256"]
    assert sha(group_path) == source["group_map_sha256"]
    wire, group = read(wire_path), read(group_path)
    assert len(wire) == len(group) == len(texts)
    return source, texts, wire, group, adapter, AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)


def build(args):
    cfg = read(P)
    source, texts, wire, groups, tools, tokenizer = loaded_source(args, cfg)
    assert tokenizer.is_fast
    counts, excluded, component_replay = Counter(), Counter(), {}
    by_category, shapes, duplicate_cross = defaultdict(set), defaultdict(Counter), defaultdict(set)
    group_counts = Counter()
    private = []
    category_hash = sha256()
    max_matches = 0
    for i, (text, frozen) in enumerate(zip(texts, wire, strict=True)):
        ctx, target = source_context_target(text)
        assert ctx + target == text
        ids, target_ids = tools.harness_pair(text, tokenizer)
        assert frozen == {"id": i, "context": ids, "target": target_ids}
        translation = tokenizer(ctx, return_offsets_mapping=True)
        offsets = translation["offset_mapping"]
        assert translation["input_ids"] == ids and len(offsets) == len(ids)
        assert len(ids) > cfg["local_context_tokens"]
        g = groups[str(i)]
        assert type(g) is int and g == component_replay.setdefault(tools.normalized(text), i)
        group_counts[g] += 1
        cell, reason, matches = classify(ctx, target, offsets, cfg["local_context_tokens"])
        assert cell in cfg["categories"]
        assert reason is None or reason in cfg["unsupported_reasons"]
        counts[cell] += 1
        by_category[cell].add(g)
        duplicate_cross[g].add(cell)
        shapes[cell][len(target_ids)] += 1
        max_matches = max(max_matches, matches)
        category_hash.update(bytes([cfg["categories"].index(cell)]))
        if reason is not None:
            excluded[reason] += 1
        private.append({"i": i, "g": g, "stratum": cell, "reason": reason,
                        "context_tokens": len(ids), "target_tokens": len(target_ids)})
    assert len(component_replay) == len(group_counts) == source["groups"]
    assert sum(excluded.values()) == counts["crossing_or_unsupported"]
    assert sum(counts.values()) == len(wire) == cfg["rows"]
    args.out.mkdir(mode=0o700)
    map_path = args.out / "private-strata.json"
    map_hash = save(map_path, private)
    map_path.chmod(0o600)
    summary = {k: {"rows": counts[k], "exact_source_groups": len(by_category[k]),
                   "target_token_histogram": shapes[k],
                   "target_tokens": sum(key * n for key, n in shapes[k].items()),
                   "duplicated_rows_within_stratum": counts[k] - len(by_category[k])}
               for k in cfg["categories"]}
    result = {"study": cfg["study"], "parent_source_only": True, "rows": len(wire), "groups": source["groups"],
              "compared_original_target_and_context_tokens_for_all_rows": True,
              "independent_original_word_offset_scanners_agree": True,
              "duplicate_groups_spanning_strata": sum(len(g) > 1 for g in duplicate_cross.values()),
              "largest_group": max(group_counts.values()), "most_exact_mentions_on_a_row": max_matches,
              "strata": summary, "exclusion_reasons": excluded,
              "ordered_category_sha256": category_hash.hexdigest(), "private_map_sha256": map_hash,
              "native_wire_sha256": source["held_wire_sha256"], "parent_groups_sha256": source["group_map_sha256"],
              "protocol_sha256": sha(P), "protocol_text_sha256": sha(ROOT / "PROTOCOL.md"), "source_code_sha256": sha(Path(__file__)),
              "locale": {"unicode_database": unicodedata.unidata_version, "regex": regex.__version__},
              "model_result_files_read": 0, "raw_rows_exported": 0, "hpg_calls": 0}
    save(args.out / "source-counts.json", result)


def fixture():
    def offsets(text):
        return [(i, i+1) for i in range(len(text))]

    cases = [
        ("there was a bat", "  at", 5, "no_exact_occurrence", None),
        ("an early word and later clues", " word", 5, "distal_only", None),
        ("some clues and a local word", " word", 5, "local_only", None),
        ("WORD followed by a final word", " word", 5, "both", None),
        ("a word", " word", 2, "crossing_or_unsupported", "crossing_match"),
        ("a good word", " word.", 5, "crossing_or_unsupported", "target_not_one_lexical_word"),
        ("STRASSE near Berg", " Straße", 3, "distal_only", None),
        ("Un café puis fin", " cafe\u0301", 3, "distal_only", None),
        ("alpha‐beta and beta", " alpha‐beta", 4, "distal_only", None),
        ("can't be equivalent to can’t", " can’t", 5, "local_only", None),
        ("42 during the year", " 42", 5, "crossing_or_unsupported", "target_not_one_lexical_word"),
        ("a bird's wing", " bird", 5, "no_exact_occurrence", None),
        ("the ﬁnal clue", " final", 5, "distal_only", None),
    ]
    for context, tail, keeping, stratum, reason in cases:
        assert classify(context, tail, offsets(context), keeping)[:2] == (stratum, reason)
    assert classify("éa", "éa", [(0,1), (0,1), (1,2)], 2)[:2] == ("crossing_or_unsupported", "crossing_match")
    assert classify("bob", "bob", [(0,1),(2,3)], 1)[:2] == ("crossing_or_unsupported", "uncovered_match_offset")
    for line in ("first last", "first  last", "first\n last", "first\u2003  last"):
        a, b = source_context_target(line)
        assert a+b == line and b.strip() == "last"
    return {"lexical_cases": len(cases)+2, "separator_reconstructions": 4, "fixtures_generated_only": True,
            "checks_unicode_offsets_and_hyphen_whole_word_rules": True, "raw_rows_exported": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("parent", "tokenizer", "out"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--fixture", action="store_true")
    arguments = parser.parse_args()
    if arguments.fixture:
        save(arguments.out, fixture())
    else:
        build(arguments)
