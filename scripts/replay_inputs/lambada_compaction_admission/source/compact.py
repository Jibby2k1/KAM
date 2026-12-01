"""Exactly preserve each live token and its rotary coordinate when compacting."""
from common import require
from distal_geometry import PRIVATE_POS, valid_source_spans
from geometry import Batch


RESTRICTED = ("local", "keep_a", "keep_b")


def original_live(row, mode):
    require(mode in RESTRICTED,"Unexpected restricted view")
    if mode in PRIVATE_POS:
        valid_source_spans(row)
        extra = row[PRIVATE_POS[mode]]
    else:
        extra = ()
    cut = len(row["context"]) - 32
    require(cut > 0, "Source context does not admit a 32-key cutoff")
    tail = len(row["context"]) + len(row["target"]) - 1
    return [*extra, *range(cut, tail)]


def build_compact(torch, rows, pad, device, mode, *, renumber=False):
    sequences, positions, offsets = [], [], []
    counts, contexts, row_indices, score_positions, labels = [], [], [], [], []
    live = [original_live(row, mode) for row in rows]
    width = ((max(map(len, live)) + 7) // 8) * 8
    for i, (row, absolute) in enumerate(zip(rows, live, strict=True)):
        context, target = row["context"], row["target"]
        raw = context + target[:-1]
        pad_count = width - len(absolute)
        offsets.append(pad_count)
        sequences.append([pad] * pad_count + [raw[j] for j in absolute])
        positions.append([0] * pad_count + (list(range(len(absolute))) if renumber else absolute))
        counts.append(len(target))
        contexts.append(len(context))
        row_indices.extend([i] * len(target))
        score_positions.extend(range(width - len(target), width))
        labels.extend(target)
    ids = torch.tensor(sequences, device=device, dtype=torch.long)
    pos = torch.tensor(positions, device=device, dtype=torch.long)
    valid = torch.arange(width, device=device)[None, :] >= torch.tensor(offsets, device=device)[:, None]
    target_rows = torch.tensor(row_indices, device=device, dtype=torch.long)
    target_at = torch.tensor(score_positions, device=device, dtype=torch.long)
    gold = torch.tensor(labels, device=device, dtype=torch.long)
    return Batch(ids, pos, valid, valid, target_rows, target_at, gold, tuple(counts), tuple(contexts))


def support_audit(physical, compact, rows, mode):
    """Cross-check original index, ordered key IDs, scored queries and visible values."""
    physical_keys = physical.local_keys if mode=="local" else physical.restored_keys[mode]
    require(physical.counts==compact.counts and physical.contexts==compact.contexts and
            physical.gold.tolist()==compact.gold.tolist() and physical.target_rows.tolist()==compact.target_rows.tolist(),
            "Visible-sequence scoring denominator changed")
    for i, row in enumerate(rows):
        a = physical_keys[i]
        b = compact.valid[i]
        ids = original_live(row, mode)
        require(physical.positions[i,a].tolist() == compact.positions[i,b].tolist() == ids and
                physical.ids[i,a].tolist() == compact.ids[i,b].tolist(),
                "Original position or live carriers changed")
        old_targets = physical.target_positions[physical.target_rows==i]
        new_targets = compact.target_positions[compact.target_rows==i]
        for q, r in zip(old_targets.tolist(), new_targets.tolist(), strict=True):
            a_keys = physical.positions[i,:q+1][a[:q+1]].tolist()
            b_keys = compact.positions[i,:r+1][b[:r+1]].tolist()
            require(int(physical.positions[i,q]) == int(compact.positions[i,r]) and
                    a_keys==b_keys and a_keys, "Mapped causal query or exact preceding key order changed")
