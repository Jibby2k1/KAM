"""Extract frozen QA features, with no held scoring before the seal exists."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
import transformers

from panels import PANEL_NAMES, hits, panels

FEATURES = (
    "is_null", "log_count", "lexical_12", "lexical_24", "span_margin",
    "start_margin", "end_margin", "span_cosine", "relative_position", "no_answer_score",
)


def tokens(text):
    return set(re.findall(r"\w+", text))


def lexical(question, text, start, end, radius):
    left = " ".join(text[:start].split()[-radius:])
    right = " ".join(text[end:].split()[:radius])
    query = tokens(question)
    return len(query & tokens(left + " " + right)) / max(1, len(query))


def encode(split, rows, model_dir, device, destination):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(
        model_dir, use_safetensors=True, local_files_only=True
    ).eval().to(device)
    tape = []
    for pair_index, row in enumerate(rows):
        for side in (0, 1):
            values, gold, views = panels(row, split, side)
            for panel, view in enumerate(views):
                tape.append((pair_index, side, panel, row[1], values, gold, view))
    examples = []
    masks = []
    raw = []
    truncated = Counter()
    for base in range(0, len(tape), 32):
        batch = tape[base:base + 32]
        payload = tokenizer([r[3] for r in batch], [r[-1] for r in batch], padding=True,
                            truncation="only_second", max_length=256, return_offsets_mapping=True,
                            return_tensors="pt")
        offsets = payload.pop("offset_mapping").numpy()
        segments = payload["token_type_ids"].numpy()
        sequence_masks = [payload.sequence_ids(i) for i in range(len(batch))]
        with torch.inference_mode():
            result = model(**{k: v.to(device) for k, v in payload.items()}, output_hidden_states=True)
        start = result.start_logits.cpu().numpy()
        end = result.end_logits.cpu().numpy()
        hidden = result.hidden_states[-1].cpu().numpy()
        for i, (_, _, panel, question, values, _, context) in enumerate(batch):
            positions = np.flatnonzero((segments[i] == 1) & (offsets[i, :, 1] > 0))
            query_positions = [j for j, seq in enumerate(sequence_masks[i]) if seq == 0]
            pooled = hidden[i, query_positions].mean(0)
            null = float(start[i, 0] + end[i, 0])
            feats, scores, available = [], [], []
            for value in values:
                spans = hits(context, value)
                candidates = []
                for hit in spans:
                    cells = positions[(offsets[i, positions, 0] < hit.end()) &
                                      (offsets[i, positions, 1] > hit.start())]
                    if len(cells) and offsets[i, cells[0], 0] <= hit.start() and offsets[i, cells[-1], 1] >= hit.end():
                        candidates.append((float(start[i, cells[0]] + end[i, cells[-1]]), cells))
                available.append(bool(candidates))
                truncated[PANEL_NAMES[panel]] += bool(spans and not candidates)
                if not candidates:
                    feats.append([0.0] * len(FEATURES))
                    scores.append(-10000.0)
                    continue
                score, cells = max(candidates, key=lambda x: x[0])
                anchor = hidden[i, cells].mean(0)
                cosine = np.dot(pooled, anchor) / (np.linalg.norm(pooled) * np.linalg.norm(anchor) + 1e-8)
                feats.append([
                    0.0, np.log1p(len(spans)),
                    max(lexical(question, context, h.start(), h.end(), 12) for h in spans),
                    max(lexical(question, context, h.start(), h.end(), 24) for h in spans),
                    score - null, float(start[i, cells[0]] - start[i, 0]),
                    float(end[i, cells[-1]] - end[i, 0]), float(cosine),
                    float(cells[0] / max(1, positions[-1])), 0.0,
                ])
                scores.append(score)
            feats.append([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, null])
            examples.append(feats)
            masks.append([*available, True])
            raw.append([*scores, null])
    y = np.array([r[5] if r[2] != 2 else 2 for r in tape], dtype=np.int64)
    x = np.array(examples, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite encoder features")
    np.savez_compressed(destination, x=x, y=y, available=np.array(masks, dtype=bool),
                        raw=np.array(raw, dtype=np.float32),
                        meta=np.array([r[:3] for r in tape], dtype=np.int64),
                        articles=np.array([r[0] for r in rows]))
    return {"pairs": len(rows), "panel_records": len(tape), "features": FEATURES,
            "truncated_or_unaligned_candidates": dict(truncated), "torch": torch.__version__,
            "transformers": transformers.__version__, "device": str(device),
            "feature_sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("split", choices=["train", "dev", "test"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.split == "test" and not (args.output / "fit-seal.json").exists():
        raise RuntimeError("test encoder invoked before calibration seal")
    rows = json.loads(args.roster.read_text())[args.split]
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU was not assigned")
    result = encode(args.split, rows, args.model, torch.device(args.device),
                    args.output / f"{args.split}.npz")
    (args.output / f"{args.split}-encoding.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
