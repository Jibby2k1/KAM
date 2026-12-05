"""Replay the locked OpenStax predictor on three Project Gutenberg works."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from scipy.special import logit

from aggregate import SEEDS, aggregate
from cache_tape import prepare
from evaluate import WIDTH, evaluate, prior
from fit import cache_probs, cache_view, get, held_counts, train_rows
from fresh_tape import hashes
from mixture import fixture, switching

SOURCES = {
    "austen": ("1342", 61, r"(?im)^chapter ([ivxlcdm]+)\.?\]?[ \t]*$", r"(?im)^\s*CHISWICK PRESS:", "3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75"),
    "melville": ("2701", 135, r"(?m)^CHAPTER (\d+)\. [^\n]+$", r"(?m)^Epilogue\s*$", "b5e88b71a1cda068e9ab1d94344c9d932338ba6da1a66def97a1aecd9cfcc87d"),
    "douglass": ("23", 11, r"(?m)^ CHAPTER ([IVXLCDM]+)[ \t]*$", r"(?m)^ APPENDIX\s*$", "234c15348a66919bad1d534cdd48ee8ddf91f50115a706cbefaa8edd049672fd"),
}
FIT_SHA = "311af8b77ef781732e9d6886fb9abd5c75df8ec7704c3efab6ac97e9b9026879"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def chapters(raw, expected, pattern, stop):
    body = raw.split("*** START OF THE PROJECT GUTENBERG EBOOK", 1)[1]
    body = body.split("*** END OF THE PROJECT GUTENBERG EBOOK", 1)[0]
    headings = list(re.finditer(pattern, body))
    # When titles are duplicated in the table of contents, the final sequence is the body.
    headings = headings[-expected:]
    if len(headings) != expected or len({m[1].upper() for m in headings}) != expected:
        raise ValueError("unexpected ordered chapter headings")
    end = re.search(stop, body[headings[-1].end():])
    if end is None:
        raise ValueError("missing end-of-chapters boundary")
    last = headings[-1].end() + end.start()
    for i, start in enumerate(headings):
        finish = headings[i + 1].start() if i + 1 < expected else last
        section = re.sub(r"\[Illustration:[^\]]*\]", "", body[start.end():finish], flags=re.I)
        para = [" ".join(p.split()) for p in re.split(r"\n[ \t]*\n", section) if p.split()]
        if len(" ".join(para).encode()) < 256:
            raise ValueError(f"not a prose chapter: {start[1]}")
        yield f"{i + 1:03d}", para


def make_tapes(root, old, switch):
    seen_paragraphs = set()
    for path in (old / "documents.json", switch / "documents.json"):
        for batch in json.loads(path.read_text()).values():
            for document in batch.values():
                seen_paragraphs.update(normalize(p) for p in document.splitlines())
    seen_windows = set()
    for folder, names in ((old, ("train", "dev", "test_government", "test_history")),
                          (switch, ("economics", "philosophy", "writing"))):
        for name in names:
            seen_windows.update(hashes(get(folder, name)["windows"]))
    drafts = {}
    for name, (number, count, pattern, stop, sha) in SOURCES.items():
        path = root / f"{number}.txt"
        if prior.stamp(path) != sha:
            raise ValueError(f"source digest mismatch: {path.name}")
        drafts[name] = dict(chapters(path.read_text(encoding="utf-8-sig"), count, pattern, stop))
    copies = Counter(normalize(p) for book in drafts.values() for chapter in book.values() for p in chapter)
    receipt = {}
    for name, book in drafts.items():
        clean = {}
        excluded = 0
        for number, para in book.items():
            kept = [p for p in para if normalize(p) not in seen_paragraphs and copies[normalize(p)] == 1]
            excluded += len(para) - len(kept)
            clean[f"{name}:{number}"] = "\n".join(kept)
        tape, fixtures = prepare(clean, name)
        windows = tape["windows"]
        keep = []
        for row in windows:
            digest = hashlib.sha256(row.tobytes()).hexdigest()
            keep.append(digest not in seen_windows)
            seen_windows.add(digest)
        keep = np.asarray(keep)
        pack = {k: v[keep] if k in ("windows", "chapter") else v[keep.repeat(WIDTH)] for k, v in tape.items()}
        path = root / f"{name}.npz"
        np.savez_compressed(path, **pack)
        receipt[name] = {
            "source_url": f"https://www.gutenberg.org/ebooks/{SOURCES[name][0]}",
            "raw_sha256": SOURCES[name][-1], "sha256": prior.stamp(path),
            "source_chapters":len(book), "held_chapters":len(set(pack["chapter"])), "held_bytes":int(keep.sum()) * WIDTH,
            "excluded_paragraphs":excluded, "excluded_windows":int((~keep).sum()), "causality_fixtures":fixtures,
        }
    prior.write(root / "source-receipt.json", receipt)


def stability(root, old, config, seed, domain):
    data = get(root, domain)
    anchor = config["seeds"][str(seed)]
    sample = train_rows(get(old, "train")["windows"], seed)
    count = anchor["count"]
    base = np.exp(held_counts(sample, data["windows"], count["order"], count["alpha_idx"]))
    cache, _, visible = cache_probs(cache_view(data, 4096), anchor["caches"]["count_long"])
    rule = config["switch"]
    a, b, weight = rule["p01"], rule["p10"], rule["heavy_cache_weight"]
    high = np.where(visible, (1-weight)*base + weight*cache, base)
    lo_loss, lo = switching(base, high, a, b, .01)
    hi_loss, hi = switching(base, high, a, b, .99)
    gap = (logit(hi) - logit(lo)).reshape(-1, WIDTH)
    A, B = np.sqrt((1-a)*(1-b)), np.sqrt(a*b)
    factor = (A-B)/(A+B)
    bound = gap[0, 0] * factor**np.arange(WIDTH)
    loss_gap = np.abs(hi_loss-lo_loss).reshape(gap.shape)
    tol = 1e-12
    if gap.min() < -tol or (gap[:, 1:] > factor * gap[:, :-1] + tol).any():
        raise ValueError("log-odds contraction failure")
    if (loss_gap > gap + tol).any():
        raise ValueError("log-likelihood Lipschitz failure")
    return {"windows":len(gap), "rho":factor, "bounds":bound.tolist(),
            "max_logit_gap":gap.max(axis=0).tolist(), "median_logit_gap":np.median(gap,axis=0).tolist(),
            "max_nll_gap":loss_gap.max(axis=0).tolist()}


def score(root, old, seal, seed):
    fixture()
    if prior.stamp(seal) != FIT_SHA:
        raise ValueError("frozen comparator or policy changed")
    config = json.loads(seal.read_text())
    report = {"seed":seed, "fit_seal_hash":FIT_SHA, "domains":{}}
    for domain in SOURCES:
        result = evaluate(root, old, seal, seed, domain)
        result["stability"] = stability(root, old, config, seed, domain)
        report["domains"][domain] = result
    prior.write(root / f"held-{seed}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("tapes", "score", "summary"))
    parser.add_argument("root", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("switch", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.mode == "tapes":
        make_tapes(args.root, args.old, args.switch)
    elif args.mode == "score":
        if args.seed is None:
            parser.error("--seed is required for scoring")
        score(args.root, args.old, args.switch / "fit-seal.json", args.seed)
    else:
        prior.write(args.root / "summary.json", aggregate(args.root))
