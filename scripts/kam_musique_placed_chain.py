"""Freeze a full earlier chain beyond the protected first block at both widths."""
from audit_kam_natural_data import stable
from prepare_kam_evidence_loss_intervention import replace
from prepare_kam_long_sparse import display, literal, retrieval_segments

PROTOCOL = "kam-musique-placed-chain-v1"
EVIDENCE_TAG = "\n\nEarlier passage:\n"
WIDTHS = (4096, 8192)


def placed_chain(tokenizer, raw, examples):
    def encode(text, maximum=None):
        options = {} if maximum is None else {"truncation": True, "max_length": maximum}
        return tokenizer.encode(text, add_special_tokens=False, **options)

    earlier, gold, foil = (tokenizer.decode(encode(display(raw[k]), 256)) for k in ("earlier", "gold", "foil"))
    first_header = encode("\n\nOther reference passages:\n")
    next_header = encode("\n\nMore reference passages:\n")
    passage = tokenizer(EVIDENCE_TAG + earlier, add_special_tokens=False, return_offsets_mapping=True)
    body = [i for i,(a,b) in enumerate(passage["offset_mapping"]) if len(EVIDENCE_TAG) <= a < b]
    if not body or not literal(raw["anchor"], tokenizer.decode(passage["input_ids"][body[0]:body[-1]+1])):
        return None
    # Use the same ID-based position assignment rule in each depth stratum.
    # Move whole blocks of background so the entire earlier span is unprotected.
    first_filler = 128 + 64 * (int(stable(PROTOCOL + raw["id"])[:8], 16) % 5)
    evidence = passage["input_ids"]
    outcomes, controls = {}, {}
    spans, donor = None, None
    for width in WIDTHS:
        outcomes[width], controls[width] = [], {"earlier": [], "background": []}
        for row in examples[width]:
            ends = (gold, foil) if row["expected"] == 0 else (foil, gold)
            left, right = retrieval_segments(tokenizer, raw, earlier, ends)
            old_head, tail = encode(left), encode(right)
            assert row["ids"][:len(old_head)] == old_head and row["ids"][-len(tail):] == tail
            prefix = encode(left.split(EVIDENCE_TAG, 1)[0])
            limit = width-len(prefix)-len(first_header)-len(evidence)-len(next_header)-len(tail)
            bank = row["ids"][len(old_head):-len(tail)]
            assert first_filler+len(evidence)+384 <= limit <= len(bank)
            filler = bank[:limit]
            head = prefix + first_header + filler[:first_filler]
            background = len(head) + len(evidence) + len(next_header)
            start, stop = len(head)+body[0], len(head)+body[-1]+1
            length = stop-start
            literal_text = lambda tokens: any(literal(a, tokenizer.decode(tokens)) for a in [raw["anchor"], *raw["answers"]])
            selected = filler[first_filler+384:first_filler+384+length]
            if donor is None:
                donor = selected
                spans = {"earlier": [start,stop], "background": [background,background+length],
                         "donor": [background+384,background+384+length], "first_filler_tokens": first_filler}
            if selected != donor or spans["earlier"] != [start,stop] or spans["background"][0] != background:
                return None
            before = head + evidence + next_header + filler[first_filler:] + tail
            edits = {"earlier": replace(before,start,donor), "background": replace(before,background,donor)}
            if literal_text(edits["earlier"][:-len(tail)]):
                return None
            assert len(before) == width and start >= 64
            assert literal(raw["anchor"], tokenizer.decode(before[start:stop]))
            assert all(len(ids) == width and ids[:64] == before[:64] and ids[-len(tail):] == tail for ids in edits.values())
            outcomes[width].append(row | {"ids": before})
            for name, ids in edits.items():
                controls[width][name].append(row | {"ids": ids})
    return outcomes, spans, controls
