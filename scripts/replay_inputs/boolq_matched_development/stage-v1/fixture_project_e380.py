"""Prove staging and component boundaries on fabricated BoolQ-style rows."""
from project_e380 import components, digest, encode, geometry, lanes, prompt, source, tokenize


class GeneratedTokenizer:
    bos_token_id = 99

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [sum(map(ord, word)) % 4000 + 100 for word in text.split()]


items = [
    {"title": "Map A", "passage": "A source", "question": "Different?", "answer": True},
    {"title": "ＭＡＰ  a", "passage": "Second source", "question": "Similar?", "answer": False},
    {"title": "Map B", "passage": "SECOND SOURCE", "question": "Connected?", "answer": True},
    {"title": "Map C", "passage": "Third source", "question": "Other?", "answer": False},
]
raw = b"".join(map(encode, items))
rows = source(raw, len(raw), digest(raw), n=len(items))
assert all("answer" not in row for row in rows)
assert source(raw, len(raw), digest(raw), n=len(items), grade=True) == items
assert components(rows) == [0, 0, 0, 3]
text = [prompt(rows[0], mode) for mode in ("full", "title-only", "question-only")]
assert "Passage: A source" in text[0] and "Passage:" not in text[1]
assert "Title: Map A" in text[1] and "Title:" not in text[2]
assert all(item.endswith("Question: Different?\nAnswer:") for item in text)
wire, targets = tokenize(rows, GeneratedTokenizer())
assert len(wire) == 12 and len(set(targets)) == 2
assert all(item["tokens"][0] == 99 for item in wire)
assert all(row["rows"] == 4 and row["batches"] == 1 for row in geometry(lanes(wire, len(items))))
try:
    lanes(list(reversed(wire)), len(items))
except ValueError:
    pass
else:
    raise RuntimeError("reordered row unexpectedly admitted")
print("E380 generated source, title ablation, token boundaries and grouping pass.")
