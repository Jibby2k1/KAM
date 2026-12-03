"""Two fixed owner-local scorers. The scorer only receives blind table views."""

from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import math
import os
import stat
import unicodedata

import source_e665 as s


def lexical_terms(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    prior = None
    for char in normalized:
        if unicodedata.category(char)[0] not in "LN":
            prior = None
            continue
        yield (char,)
        if prior is not None:
            yield (prior, char)
        prior = char


def feature_counts(fields):
    counts = Counter()
    for value in fields:
        if value is None:
            continue
        text = value if type(value) is str else s.wire(value).decode("ascii").removesuffix("\n")
        counts.update(lexical_terms(text))
    return counts


def lexical_input(table):
    by_arm = [[feature_counts(row) for row in arm] for arm in table]
    flat = [row for arm in by_arm for row in arm]
    df = Counter()
    sizes = []
    for row in flat:
        df.update(row.keys())
        sizes.append(sum(row.values()))
    avg_len = math.fsum(sizes) / len(sizes)
    idf = {term: math.log1p((len(flat) - n + 0.5) / (n + 0.5)) for term, n in df.items()}
    atom_rows = [[tuple(sorted(row.items())) for row in arm] for arm in by_arm]
    ids = atom_ids(atom_rows)
    return by_arm, ids, idf, avg_len


def atom_ids(keys):
    dictionary = {value: idx for idx, value in enumerate(sorted(set(v for row in keys for v in row)))}
    return [[dictionary[value] for value in row] for row in keys]


def bm25_query(query, prepared):
    arms, ids, idf, avg_len = prepared
    terms = sorted(set(lexical_terms(query)) & idf.keys())
    lookup = {}
    scores = []
    k1, b = 1.2, 0.75
    for docs, known_ids in zip(arms, ids, strict=True):
        row = []
        for doc, identifier in zip(docs, known_ids, strict=True):
            if identifier not in lookup:
                length_scale = k1 * (1.0 - b + b * sum(doc.values()) / avg_len) if avg_len else k1
                lookup[identifier] = math.fsum(idf[t] * (doc[t] * (k1 + 1.0))
                                               / (doc[t] + length_scale) for t in terms if t in doc)
            row.append(lookup[identifier])
        scores.append(row)
    return scores


def doc_text(fields):
    return "passage: " + s.wire(dict(zip(("cell", "row", "column"), fields, strict=True))
                               ).decode("utf-8").removesuffix("\n")


def count_file(path, spec):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            a = os.fstat(f.fileno())
            s.require(stat.S_ISREG(a.st_mode) and a.st_size == spec["bytes"], "encoder-asset-size")
            h256 = hashlib.sha256()
            h1 = hashlib.sha1(b"blob " + str(a.st_size).encode("ascii") + b"\0")
            n = 0
            for piece in iter(lambda: f.read(1024 * 1024), b""):
                n += len(piece)
                s.require(n <= a.st_size, "encoder-asset-size")
                h256.update(piece)
                h1.update(piece)
            b = os.fstat(f.fileno())
            s.require(n == a.st_size == b.st_size and a.st_mtime_ns == b.st_mtime_ns, "encoder-asset-changed")
    except OSError:
        raise s.Stop("encoder-required-local-assets-unavailable") from None
    hashes = {"sha256": h256.hexdigest(), "git_blob_sha1": h1.hexdigest()}
    s.require(all(spec[key] == hashes[key] for key in spec if key != "bytes"), "encoder-asset-hash")
    return {"bytes": n, **hashes}


class FrozenE5:
    def __init__(self, assets, lock):
        expected = lock["assets"]
        try:
            filenames = {p.name for p in assets.iterdir()}
        except OSError:
            raise s.Stop("encoder-required-local-assets-unavailable") from None
        s.require(filenames == expected.keys(), "encoder-exact-asset-roster")
        self.assets = {name: count_file(assets / name, spec) for name, spec in expected.items()}
        try:
            self.versions = {name: importlib.metadata.version(name) for name in lock["packages"]}
            import torch
            from transformers import AutoModel, AutoTokenizer
        except (ImportError, importlib.metadata.PackageNotFoundError, RuntimeError):
            raise s.Stop("encoder-required-offline-packages-unavailable") from None
        s.require(self.versions == lock["packages"], "encoder-runtime-package-pins")
        self.torch = torch
        self.dim = lock["dimension"]
        self.batch = lock["batch_size"]
        self.widths = tuple(lock["padded_widths"])
        torch.set_num_threads(lock["cpu_threads"])
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(assets), use_fast=True, local_files_only=True, trust_remote_code=False,
            )
            self.model = AutoModel.from_pretrained(
                str(assets), local_files_only=True, trust_remote_code=False,
                use_safetensors=True, attn_implementation="eager",
            ).to(device="cpu", dtype=torch.float32).eval()
        except Exception:
            raise s.Stop("encoder-offline-model-load") from None
        s.require(self.tokenizer.is_fast and type(self.tokenizer.pad_token_id) is int
                  and self.model.config.hidden_size == self.dim
                  and self.model.config.num_hidden_layers == 12
                  and not self.model.training and all(
                      p.dtype == torch.float32 and p.device.type == "cpu"
                      for p in self.model.parameters()), "encoder-registered-parameter-geometry")
        self.pad = self.tokenizer.pad_token_id

    def tokens(self, texts):
        out = {}
        ordered = sorted(set(texts))
        for start in range(0, len(ordered), 256):
            batch = ordered[start:start + 256]
            try:
                rows = self.tokenizer(batch, padding=False, truncation=False,
                                      add_special_tokens=True, verbose=False)["input_ids"]
            except Exception:
                raise s.Stop("encoder-blind-tokenization-failure") from None
            s.require(len(rows) == len(batch) and all(
                0 < len(row) <= self.widths[-1] and all(
                    type(x) is int and 0 <= x < self.model.config.vocab_size for x in row
                ) for row in rows
            ), "encoder-untruncated-max-width-or-token-domain")
            out.update((text, tuple(row)) for text, row in zip(batch, rows, strict=True))
        return out

    def batch_fn(self, rows, width):
        torch = self.torch
        s.require(0 < len(rows) <= self.batch and all(len(row) <= width for row in rows),
                  "encoder-physical-batch-shape")
        fed = [*rows, *([rows[-1]] * (self.batch - len(rows)))]
        inputs = [list(row) + [self.pad] * (width - len(row)) for row in fed]
        mask = [[1] * len(row) + [0] * (width - len(row)) for row in fed]
        ids = torch.tensor(inputs, dtype=torch.int64, device="cpu")
        attention = torch.tensor(mask, dtype=torch.int64, device="cpu")
        try:
            with torch.inference_mode():
                hidden = self.model(input_ids=ids, attention_mask=attention).last_hidden_state
                hidden = hidden.masked_fill(~attention[..., None].bool(), 0.0)
                pooled = hidden.sum(dim=1) / attention.sum(dim=1, keepdim=True)
                norms = torch.linalg.vector_norm(pooled, dim=1, keepdim=True)
                unit = pooled / norms
                s.require(unit.shape == (self.batch, self.dim) and unit.dtype == torch.float32
                          and bool(torch.isfinite(unit).all()) and bool((norms > 0).all()),
                          "encoder-finite-normalized-features")
        except RuntimeError:
            raise s.Stop("encoder-cpu-forward-failure") from None
        return tuple(tuple(row) for row in unit[:len(rows)].tolist())

    def canary(self):
        a = "query: 生成测试的栏位是什么？"
        b = "query: 水量与气压完全不同。"
        encoded = self.tokens([a, b])
        rows = [encoded[a], encoded[a], encoded[b]]
        s.require(rows[0] != rows[2] and max(map(len, rows)) <= self.widths[0],
                  "encoder-generated-token-canary")
        first = self.batch_fn(rows, self.widths[0])
        s.require(first == self.batch_fn(rows, self.widths[0])
                  and first[0] == first[1] and first[0] != first[2], "encoder-generated-exact-canary")
        return {"fixed_shape_repeat_exact": True, "duplicate_token_row_exact": True,
                "distinct_generated_row_differs": True}

    def encode(self, rows):
        lanes = defaultdict(list)
        for row in sorted(set(rows)):
            width = next(w for w in self.widths if len(row) <= w)
            lanes[width].append(row)
        out = {}
        for width, tuples in sorted(lanes.items()):
            for start in range(0, len(tuples), self.batch):
                these = tuples[start:start + self.batch]
                out.update(zip(these, self.batch_fn(these, width), strict=True))
        return out, {str(width): len(items) for width, items in sorted(lanes.items())}


def score_payload(blind, e5):
    """Lexical and E5 see the same fixed bank and the same original question."""
    lexical_tables = [lexical_input(table) for table in blind["tables"]]
    doc_banks = [[[doc_text(fields) for fields in arm] for arm in table]
                 for table in blind["tables"]]
    qstrings = ["query: " + row["question"] for row in blind["requests"]]
    tokens = e5.tokens([*qstrings, *(x for table in doc_banks for arm in table for x in arm)])
    unit, width_counts = e5.encode(tokens.values())
    token_banks = [[[tokens[text] for text in arm] for arm in table] for table in doc_banks]
    e5_ids = [atom_ids(table) for table in token_banks]
    scores = []
    for q, row in zip(qstrings, blind["requests"], strict=True):
        table = row["table"]
        lexical = bm25_query(row["question"], lexical_tables[table])
        query_vec = unit[tokens[q]]
        seen = {}
        e5_scores = []
        for arm in token_banks[table]:
            result = []
            for token_ids in arm:
                if token_ids not in seen:
                    seen[token_ids] = math.fsum(a * b for a, b in zip(
                        query_vec, unit[token_ids], strict=True))
                result.append(seen[token_ids])
            e5_scores.append(result)
        scores.append([lexical, e5_scores])
    return {"scores": scores, "atom_ids_by_table": [[lexical[1], enc]
            for lexical, enc in zip(lexical_tables, e5_ids, strict=True)]}, {
        "unique_text_inputs": len(tokens),
        "unique_token_rows": len(unit),
        "maximum_tokens_without_truncation": max(map(len, unit)),
        "unique_token_rows_by_padded_width": width_counts,
    }


def rank(worker, worker_pin, stage_pin, lock, assets, output):
    s.require_fresh(output)
    blind_seal, blind, _ = s.load_blind(worker, worker_pin, stage_pin, lock)
    encoder = FrozenE5(assets, lock["encoder"])
    canary = encoder.canary()
    scored, geometry = score_payload(blind, encoder)
    s.private_dir(output)
    score_claim = s.write_private(output / s.SCORE, s.wire(scored))
    safe = {"study": s.STUDY, "scope": lock["scope"], "status": "sealed-blind-owner-local-scores",
            "stage_sha256": stage_pin, "blind_receipt_sha256": worker_pin,
            "blind_private_sha256": blind_seal["private"]["sha256"],
            "e658_census_sha256": lock["e658_census_sha256"],
            "arms": list(s.ARMS), "methods": list(s.METHODS),
            "endpoints": lock["endpoints"], "tables": lock["tables"],
            "candidate_occurrences_per_arm": lock["candidate_occurrences_per_arm"],
            "kept_owner_key_unopened": True, "no_raw_text_in_score": True,
            "encoder_revision": lock["encoder"]["revision"], "encoder_asset_hashes": encoder.assets,
            "encoder_packages": encoder.versions, "cpu_threads": lock["encoder"]["cpu_threads"],
            "canary": canary, "token_geometry": geometry, "private": score_claim}
    pin = s.write_private(output / s.SCORE_SAFE, s.wire(safe))["sha256"]
    return {"status": safe["status"], "score_receipt_sha256": pin}
