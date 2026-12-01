"""Blind, fixed-rule prediction. The only corpus inputs are three reader JSONL files."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

LOCK = "5ce68e670065cc42ca756dd822d52f0b1812ee81d55fdd869108cd54e6526187"
EXPECTED = {"visible": 96, "masked": 68, "identity": 28}
CHANNELS = ("bm25", "marker_rule")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pack(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def pinned(path, sha256):
    raw = path.read_bytes()
    if digest(raw) != sha256:
        raise ValueError("input does not match the preregistered commitment")
    return raw


def protocol():
    return json.loads(pinned(Path(__file__).with_name("protocol.json"), LOCK))


def preregistration(path):
    loaded = json.loads(path.read_bytes())
    if loaded["protocol_sha256"] != LOCK:
        raise ValueError("pre-outcome protocol changed")
    for name in ("predict.py", "evaluate.py"):
        pinned(Path(__file__).with_name(name), loaded["frozen_source_sha256"][name])
    return loaded


def lex(text, preserve_masks=False):
    words = re.findall(r"\[mask\]|\w+", unicodedata.normalize("NFKC", text).casefold())
    return words if preserve_masks else [word for word in words if word != "[mask]"]


def bm25(question, candidates, spec):
    terms = set(lex(question)) - set(spec["stop_words"])
    doc_terms = [Counter(lex(text)) for text in candidates]
    lengths = [sum(doc.values()) for doc in doc_terms]
    average = sum(lengths) / 2
    if average <= 0:
        return None
    weights = {}
    for token in sorted(terms):
        freq = sum(token in doc for doc in doc_terms)
        weights[token] = math.log1p((2 - freq + 0.5) / (freq + 0.5))
    scores = []
    k1, b = spec["k1"], spec["b"]
    for length, doc in zip(lengths, doc_terms, strict=True):
        scale = k1 * (1 - b + b * length / average)
        scores.append(sum(idf * doc[token] * (k1 + 1) / (doc[token] + scale)
                          for token, idf in weights.items() if doc[token]))
    return int(scores[1] > scores[0]) if abs(scores[1] - scores[0]) > 1e-12 else None


def cue_vote(candidates, query_role, cue_spec):
    votes = set()
    for slot, text in enumerate(candidates):
        words = lex(text, preserve_masks=True)
        found = []
        for side, cues in enumerate((cue_spec["canonical"], cue_spec["complement"])):
            for cue in cues:
                target = lex(cue)
                for i in range(min(5, len(words))):
                    stop = i + len(target)
                    if words[i:stop] == target:
                        found.append((i, stop, side))
        for lo, hi, side in found:
            subordinate = any(a <= lo and hi <= b and (hi - lo) < (b - a) for a, b, _ in found)
            if not subordinate:
                votes.add(slot if side == 0 else 1 - slot)
    if len(votes) != 1:
        return None
    selected = votes.pop()
    return selected if query_role == 0 else 1 - selected


def predictions(row, config):
    if set(row) != {"id", "question", "choices"} or re.fullmatch(r"[0-9a-f]{64}", row["id"]) is None:
        raise ValueError("unexpected label or metadata field in reader")
    question, choices = row["question"], row["choices"]
    if len(choices) != 2 or not all(isinstance(options, str) for options in choices):
        raise ValueError("two raw candidate strings are required")
    questions = {q: (rel, i) for rel, roles in config["questions_and_canonical_roles"].items() for i, q in enumerate(roles)}
    rel, role = questions[question]
    return {"id": row["id"], "bm25": bm25(question, choices, config["candidate_pool_bm25"]),
            "marker_rule": cue_vote(choices, role, config["frozen_marker_rule"][rel])}


def fixture():
    config = protocol()
    causal, conditional, evidence = (config["frozen_marker_rule"][rel] for rel in ("cause", "condition", "evidence"))
    c = ["The ground froze", "Because the temperature fell"]
    assert cue_vote(c, 0, causal) == 1 and cue_vote(c, 1, causal) == 0
    assert cue_vote(c[::-1], 0, causal) == 0
    assert cue_vote(["It broke", "[MASK] the temperature fell"], 0, causal) is None
    assert cue_vote(["As a [MASK] result water froze", "Temperatures fell"], 1, causal) is None
    assert cue_vote(["Only if an event passes", "Then record it"], 0, conditional) == 0
    assert cue_vote(["If the valve is open", "Unless the latch is stuck"], 0, conditional) is None
    assert cue_vote(["For example, event A qualifies", "Therefore, this class can recur"], 0, evidence) == 0
    assert bm25("Which span gives the cause?", ["A cause", "A test"], config["candidate_pool_bm25"]) == 0
    assert bm25("Which span gives the cause?", ["A result", "A test"], config["candidate_pool_bm25"]) is None


def run(reader_paths, sealed, prereg_path):
    config = protocol()
    preregistration(prereg_path)
    sealed.mkdir(mode=0o700)
    results = {}
    for name, path in reader_paths.items():
        raw = pinned(path, config["input_digests"][name])
        rows = [predictions(json.loads(line), config) for line in raw.splitlines()]
        if len(rows) != EXPECTED[name] or len({row["id"] for row in rows}) != len(rows):
            raise ArithmeticError("unexpected reader presentation inventory")
        scored = b"".join(pack(row) + b"\n" for row in sorted(rows, key=lambda row: row["id"]))
        target = sealed / f"scores-{name}.jsonl"
        with target.open("xb") as stream:
            stream.write(scored)
        target.chmod(0o600)
        results[name] = {"row_count": len(rows), "source_input_sha256": config["input_digests"][name],
                         "private_prediction_sha256": digest(scored)}
    manifest = {"protocol_sha256": LOCK, "preregistration_sha256": digest(prereg_path.read_bytes()),
                "label_accessed": False, "raw_score_files": results}
    sealed_manifest = pack(manifest) + b"\n"
    with (sealed / "manifest.json").open("xb") as stream:
        stream.write(sealed_manifest)
    print("Blind prediction commitment SHA-256", digest(sealed_manifest))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--visible", type=Path)
    parser.add_argument("--masked", type=Path)
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--preregistration", type=Path)
    args = parser.parse_args()
    if args.self_test:
        fixture()
        print("Blind lexical, marker direction, overlap, abstention, and candidate exchange fixtures passed")
        return
    if not all((args.visible, args.masked, args.identity, args.seal, args.preregistration)):
        parser.error("expected exactly three reader files and committed code and score paths")
    run({k: getattr(args, k) for k in EXPECTED}, args.seal, args.preregistration)


if __name__ == "__main__":
    main()
