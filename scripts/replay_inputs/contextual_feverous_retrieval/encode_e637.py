"""Keyless E637 B32 frozen E5 scoring worker and generated-testable arithmetic."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import ceil, isfinite
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
STUDY = 'kam-e637-context-frozen-e5-v1'
ROLE = 'project-held-original-train'
WIRE_STUDY = 'kam-e637-context-token-projection-v1'
PROTOCOL = 'ad3f19047e6b56857e93e518b352642c6307c2fa719077c2cd4b9219806a12ac'
PARTITION = '2f1f8ef836da9fac591edaa696d3661d74f8c9a7a50b16388e26c81264b94821'
E419_STAGE = '97c249cc94c7e3d7082a0251e1b47c08e9093f09e1de0ffcde98dd8c7dba6230'
E419_CODE = '3d93016444e279aeb4e2a6f7d347abf4f7c2606c83a6b131292b51561a70fa3e'
E419_LOCK = '23b011c841d0802e32fe7e07ab23af60b02c6c8556321540ed9ba96eaecb787d'
E419_REV = 'ffb93f3bd4047442299a41ebb6fa998a38507c52'
BATCH, DIMENSION, CONTEXT = 32, 384, 512
BUCKETS = (24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
ARMS = ('bare', 'true', 'sham')
MAX_OCCURRENCES, MAX_LOGICAL, MAX_PADDED = 500_000, 20_000_000, 48_000_000
MAX_WALL, MAX_WIRE_BYTES, MAX_SCORE_BYTES = 1800, 112*2**20, 13*2**20
REQUESTS, VOCAB = 526, 30522
GPU_NAME, TORCH_VERSION = 'NVIDIA RTX PRO 6000 Blackwell Server Edition', '2.8.0+cu128'
SHAPES = ('tokens', 'token_indptr', 'query_ref', 'bare_ref', 'true_ref', 'sham_ref', 'sham_from',
          'candidate_indptr', 'request_ids')
RECEIPT_FIELDS = {'study', 'role', 'status', 'e636_protocol_sha256', 'e635_partition_sha256', 'e419_lock_sha256',
                  'source_text_receipt_sha256', 'compact_sha256', 'compact_bytes', 'requests', 'candidate_occurrences',
                  'unique_sequences', 'original_nonpadding_tokens', 'scheduled_padded_slots',
                  'sham_token_moved_requests', 'sham_token_moved_slots', 'contains_truth'}


class Stop(ValueError):
    """A typed fail-closed input, numerical, or resource condition."""


def need(ok, code):
    if not ok:
        raise Stop(code)


def pin(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)+'\n').encode('ascii')


def exact_json(raw):
    def pairs(items):
        data = dict(items)
        need(len(data) == len(items), 'duplicate-json-fields')
        return data

    def invalid(_):
        raise Stop('nonfinite-json')

    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
    need(type(result) is dict and raw == wire(result), 'noncanonical-json-receipt')
    return result


def pinned_file(path, expected, cap, *, private=False):
    need(pin(expected), 'external-exact-sha256')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        meta = os.fstat(f.fileno())
        need(stat.S_ISREG(meta.st_mode) and 0 < meta.st_size <= cap, 'bounded-regular-artifact')
        if private:
            need(meta.st_uid == os.geteuid() and stat.S_IMODE(meta.st_mode) == 0o600, 'owner-only-blind-artifact')
        raw = f.read(cap+1)
    need(len(raw) == meta.st_size and sha256(raw).hexdigest() == expected, 'exact-artifact-size-and-pin')
    return raw


def bounded_count(receipt, key, low, high):
    value = receipt.get(key)
    need(type(value) is int and low <= value <= high, 'token-receipt-bounded-census')
    return value


def token_receipt(raw, external_source_text_pin, *, expected_requests=REQUESTS):
    receipt = exact_json(raw)
    need(set(receipt) == RECEIPT_FIELDS, 'token-receipt-exact-fields')
    for k, v in {'study': WIRE_STUDY, 'role': ROLE, 'status': 'sealed-blind-token-wire',
                 'e636_protocol_sha256': PROTOCOL, 'e635_partition_sha256': PARTITION,
                 'e419_lock_sha256': E419_LOCK, 'source_text_receipt_sha256': external_source_text_pin}.items():
        need(receipt[k] == v, 'token-receipt-exact-parent-chain')
    need(pin(external_source_text_pin) and pin(receipt['compact_sha256']) and receipt['contains_truth'] is False,
         'keyless-token-scope-and-commitments')
    requests = bounded_count(receipt, 'requests', expected_requests, expected_requests)
    n = bounded_count(receipt, 'candidate_occurrences', requests, MAX_OCCURRENCES)
    bounded_count(receipt, 'unique_sequences', 1, min(2*n+requests, MAX_LOGICAL//4))
    bounded_count(receipt, 'original_nonpadding_tokens', 1, MAX_LOGICAL)
    bounded_count(receipt, 'scheduled_padded_slots', 1, MAX_PADDED)
    bounded_count(receipt, 'sham_token_moved_requests', 0, requests)
    bounded_count(receipt, 'sham_token_moved_slots', 0, n)
    bounded_count(receipt, 'compact_bytes', 1, MAX_WIRE_BYTES)
    return receipt


def expected_arrays(receipt):
    n, e, rows = (receipt[k] for k in ('candidate_occurrences', 'requests', 'unique_sequences'))
    return {'tokens': ('<i4', None), 'token_indptr': ('<i8', rows+1), 'query_ref': ('<i4', e),
            'bare_ref': ('<i4', n), 'true_ref': ('<i4', n), 'sham_ref': ('<i4', n),
            'sham_from': ('<i4', n), 'candidate_indptr': ('<i8', e+1), 'request_ids': ('|S64', e)}


def read_arrays(raw, receipt):
    schema = expected_arrays(receipt)
    result = {}
    with ZipFile(BytesIO(raw)) as archive:
        entries = archive.infolist()
        need(len(entries) == len(schema) and {e.filename for e in entries} == {f'{k}.npy' for k in schema}
             and sum(e.file_size for e in entries) <= MAX_WIRE_BYTES, 'exact-bounded-token-zip')
        for key, (dtype, length) in schema.items():
            entry = archive.getinfo(key+'.npy')
            need(entry.compress_type in (ZIP_STORED, ZIP_DEFLATED), 'unsupported-token-zip-member')
            buf = BytesIO(archive.read(entry))
            need(np.lib.format.read_magic(buf) == (1, 0), 'token-npy-version')
            shape, fortran, actual = np.lib.format.read_array_header_1_0(buf, max_header_size=1024)
            need(not fortran and len(shape) == 1 and actual.str == dtype
                 and (0 < shape[0] <= MAX_LOGICAL if length is None else shape[0] == length), 'token-array-header')
            body = buf.read(shape[0]*actual.itemsize+1)
            need(len(body) == shape[0]*actual.itemsize and buf.tell() == entry.file_size, 'token-array-exact-envelope')
            result[key] = np.frombuffer(body, dtype=actual)
    return result


@dataclass(frozen=True)
class Layout:
    rows: tuple
    widths: dict
    lengths: np.ndarray
    mapped_sham: np.ndarray
    counts: dict


def geometry(arr, receipt, prefixes):
    token, ptr, query, bare, true, sham, sh_from, banks, request_ids = (arr[k] for k in SHAPES)
    need(((0 < token) & (token < VOCAB)).all(), 'exact-unpadded-token-vocabulary')
    need(ptr[0] == banks[0] == 0 and ptr[-1] == len(token) and banks[-1] == len(true)
         and ((0 <= ptr) & (ptr <= len(token))).all() and ((0 <= banks) & (banks <= len(true))).all(),
         'complete-token-and-candidate-pointer-boundaries')
    lens, widths = np.diff(ptr), np.diff(banks)
    need(((4 <= lens) & (lens <= CONTEXT)).all() and (widths > 0).all(), 'no-truncation-and-complete-nonempty-banks')
    atom_count = len(lens)
    refs = (query, bare, true, sham)
    need(all(((0 <= x) & (x < atom_count)).all() for x in refs), 'token-reference-range')
    need(all(pin(x.decode('ascii')) for x in request_ids)
         and np.array_equal(request_ids, np.unique(request_ids)), 'unique-sorted-opaque-request-order')
    rows = tuple(token[lo:hi] for lo, hi in zip(ptr[:-1], ptr[1:], strict=True))
    h = sha256()
    seen = set()
    q_atoms, p_atoms = set(map(int, query)), set(map(int, np.concatenate((bare, true, sham))))
    need(not q_atoms & p_atoms and len(q_atoms | p_atoms) == atom_count, 'all-distinct-role-prefix-atoms-actively-used')
    routes = defaultdict(list)
    for i, row in enumerate(rows):
        atom = row.tobytes()
        need(atom not in seen, 'exact-global-token-atoms-must-be-deduplicated')
        seen.add(atom)
        need(row[0] == 101 and row[-1] == 102 and tuple(row[1:3]) == prefixes['query' if i in q_atoms else 'passage'],
             'exact-e419-cls-prefix-sep')
        h.update(len(row).to_bytes(2, 'little'))
        h.update(atom)
        routes[next(b for b in BUCKETS if len(row) <= b)].append(i)
    mapped = np.empty(len(true), dtype=np.int64)
    moved_requests = 0
    for lo, hi in zip(banks[:-1], banks[1:], strict=True):
        local = sh_from[lo:hi]
        need(np.array_equal(np.sort(local), np.arange(hi-lo))
             and np.array_equal(true[lo+local], sham[lo:hi]), 'whole-bank-ordinal-permutation-and-exact-token-equality')
        mapped[lo:hi] = lo+local
        moved_requests += np.any(true[lo:hi] != sham[lo:hi])
    orig_nonpad = int(lens[query].sum()+lens[bare].sum()+lens[true].sum())
    planned = sum(ceil(len(values)/BATCH)*BATCH*b for b, values in routes.items())
    counts = {'unique_sequences': atom_count, 'original_nonpadding_tokens': orig_nonpad,
              'scheduled_padded_slots': planned, 'sham_token_moved_requests': int(moved_requests),
              'sham_token_moved_slots': int(np.count_nonzero(true != sham))}
    need(all(counts[k] == receipt[k] for k in counts) and orig_nonpad <= MAX_LOGICAL and planned <= MAX_PADDED,
         'exact-canonical-schedule-and-source-census')
    counts['unique_nonpadding_tokens'] = int(lens.sum())
    counts['ordered_unique_token_rows_sha256'] = h.hexdigest()
    counts['canonical_width_census'] = {str(b): {'unique_sequences': len(ids), 'primary_b32_calls': ceil(len(ids)/BATCH),
                                                'primary_padded_slots': ceil(len(ids)/BATCH)*BATCH*b}
                                         for b, ids in sorted(routes.items())}
    return Layout(rows, dict(sorted(routes.items())), lens, mapped, counts)


def token_digest_replay(arr, expected):
    # Derive the same stream from the authenticated flat buffer and pointers.
    flat, offsets = arr['tokens'], arr['token_indptr']
    commitment = sha256()
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        commitment.update(int(hi-lo).to_bytes(2, 'little')+flat[lo:hi].tobytes())
    need(commitment.hexdigest() == expected, 'ordered-token-row-digest-replay')


DUMMY = np.array([101, 102], dtype='<i4')
TECH_REQUESTS = 8


def bit_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def normalize(means):
    need(means.shape == (BATCH, DIMENSION) and means.dtype.str == '<f4' and np.isfinite(means).all(),
         'finite-exact-e419-fp32-b32-means')
    wide = means.astype(np.float64)
    norm = np.sqrt(np.sum(wide*wide, dtype=np.float64, axis=1, keepdims=True))
    need(np.isfinite(norm).all() and (norm > 0).all(), 'positive-finite-e5-norms')
    ans = (wide/norm).astype('<f4')
    check = ans.astype(np.float64)
    need(np.max(np.abs(np.sqrt(np.sum(check*check, dtype=np.float64, axis=1))-1)) < 2e-6,
         'frozen-e419-fp32-norm-guard')
    return ans


def fixed_cosine(query, keys):
    # Coordinate-order running sum makes each output independent of batch neighbours.
    need(query.shape == (DIMENSION,) and keys.ndim == 2 and keys.shape[1] == DIMENSION,
         'fixed-frozen-score-coordinate-axis')
    result = (keys.astype(np.float64)*query.astype(np.float64)).cumsum(axis=1, dtype=np.float64)[:, -1]
    need(np.isfinite(result).all() and (np.abs(result) <= 1.0000041).all(), 'finite-bounded-frozen-cosine')
    return result


def scalar_cosine(query, key):
    pairs = iter(zip(query, key, strict=True))
    q0, k0 = next(pairs)
    value = float(q0)*float(k0)
    for q, k in pairs:
        value += float(q)*float(k)
    return value


def input_batch(layout, ids):
    rows = [layout.rows[i] for i in ids]
    return rows + [DUMMY]*(BATCH-len(rows))


class Executor:
    def __init__(self, model, guard):
        self.model = model
        self.guard = guard
        self.counts = defaultdict(int)
        self.slots = 0

    def forward(self, rows, width, phase):
        self.guard()
        need(width in BUCKETS and len(rows) == BATCH and all(0 < len(r) <= width for r in rows),
             'exact-full-b32-canonical-geometry')
        need(self.slots+BATCH*width <= MAX_PADDED, 'executed-padded-position-cap')
        self.slots += BATCH*width
        self.counts[phase] += 1
        decoded = normalize(self.model.forward(rows, width))
        self.guard()
        return decoded


def generated_rows(width):
    def sample(i):
        interior = 160+(np.arange(width-2, dtype=np.int32)+791*i) % 28000
        return np.concatenate(([101], interior, [102])).astype('<i4')
    first = [sample(i) for i in range(BATCH)]
    first[-1] = first[0]
    return first


def generated_admission(executor, layout, elapsed, candidate_count):
    rows24 = generated_rows(24)
    canary24 = executor.forward(rows24, 24, 'generated')
    canary64 = executor.forward(rows24, 64, 'generated')
    alternate = float(np.max(np.abs(canary24.astype(np.float64)-canary64.astype(np.float64))))
    need(alternate <= 3e-5, 'generated-alternate-padding-tolerance')
    timings = {}
    for width in layout.widths:
        synthetic = generated_rows(width)
        trials = []
        values = []
        for rows in (synthetic, synthetic, list(reversed(synthetic))):
            start = perf_counter()
            values.append(executor.forward(rows, width, 'generated'))
            trials.append(perf_counter()-start)
        original, repeat, reversed_rows = values
        need(bit_equal(original, repeat) and bit_equal(original, reversed_rows[::-1])
             and bit_equal(original[0], original[-1]) and np.max(np.abs(original[0]-original[1])) > 1e-5,
             'generated-b32-repeat-reorder-duplicate-distinction')
        need(all(isfinite(t) and t > 0 for t in trials), 'generated-finite-shape-clock')
        timings[width] = max(trials)
    # Score clock includes the same conversion, accumulation, and gather widths.
    scores_start = perf_counter()
    for _ in range(8):
        for lane in range(3):
            fixed_cosine(canary24[lane], np.tile(canary24, (8, 1)))
    per_occurrence = (perf_counter()-scores_start)/(8*256)
    need(isfinite(per_occurrence) and per_occurrence > 0, 'generated-finite-score-clock')
    repeats = sum(BATCH*width for width in layout.widths)
    need(executor.slots + layout.counts['scheduled_padded_slots'] + repeats <= MAX_PADDED,
         'registered-full-executed-padded-ceiling-at-admission')
    model_seconds = sum((ceil(len(ids)/BATCH)+1)*timings[width] for width, ids in layout.widths.items())
    spent = elapsed()
    score_seconds = per_occurrence*candidate_count
    total = 1.25*(spent+model_seconds+score_seconds+8.0)
    need(isfinite(total) and 0 < total < MAX_WALL, 'generated-worst-full-b32-projection-wall-gate')
    return {'projected_seconds': total, 'safety_multiple': 1.25, 'fixed_score_and_seal_overhead_s': 8.0,
            'application_elapsed_before_projection_s': spent, 'projected_model_and_repeat_seconds': model_seconds,
            'projected_score_seconds': score_seconds,
            'generated_b32_seconds_max_by_width': {str(b): t for b, t in timings.items()},
            'score_seconds_per_occurrence_generated': per_occurrence,
            'generated_full_shape_repeat_exact': True, 'generated_b32_row_reorder_exact': True,
            'generated_duplicate_exact': True, 'generated_distinct_input_nontrivial': True,
            'generated_alternate_padding_max_abs': alternate,
            'generated_alternate_padding_tolerance': 3e-5, 'generated_forward_calls': executor.counts['generated'],
            'generated_padded_slots': executor.slots, 'planned_native_repeat_padded_slots': repeats,
            'native_forward_or_scores_before_gate': False}


def encode_once(executor, layout):
    vectors = np.empty((len(layout.rows), DIMENSION), dtype='<f4')
    seen = np.zeros(len(layout.rows), dtype=bool)
    for width, indices in layout.widths.items():
        for start in range(0, len(indices), BATCH):
            batch = indices[start:start+BATCH]
            need(not seen[batch].any(), 'encode-primary-atom-once-only')
            vectors[batch] = executor.forward(input_batch(layout, batch), width, 'native-primary')[:len(batch)]
            seen[batch] = True
    need(seen.all(), 'complete-active-atom-encoding')
    for width, indices in layout.widths.items():
        batch = indices[:BATCH]
        replay = executor.forward(input_batch(layout, batch), width, 'native-technical-repeat')[:len(batch)]
        need(bit_equal(vectors[batch], replay), 'native-fixed-b32-canonical-bucket-repeat-bits')
    return vectors


def score_all(vectors, arr, layout, guard):
    ranks = np.empty((3, len(arr['true_ref'])), dtype='<f8')
    indptr, qref = arr['candidate_indptr'], arr['query_ref']
    for i, (lo, hi) in enumerate(zip(indptr[:-1], indptr[1:], strict=True)):
        guard()
        q = vectors[qref[i]]
        # Compute each visible atom for this request once and map back to physical occurrences.
        ids, local = np.unique(np.concatenate((arr['bare_ref'][lo:hi], arr['true_ref'][lo:hi])), return_inverse=True)
        atom_scores = np.concatenate([fixed_cosine(q, vectors[ids[start:start+256]]) for start in range(0, len(ids), 256)])
        ranks[:2, lo:hi] = atom_scores[local].reshape(2, hi-lo)
        ranks[2, lo:hi] = ranks[1, layout.mapped_sham[lo:hi]]
    need(bit_equal(ranks[2], ranks[1, layout.mapped_sham]), 'sham-true-permutation-score-bits')
    technical = min(TECH_REQUESTS, len(qref))
    replay_slots = 0
    for i in range(technical):
        guard()
        lo, hi = indptr[i:i+2]
        for lane, tag in enumerate(ARMS):
            q = vectors[qref[i]]
            references = arr[tag+'_ref'][lo:hi]
            replay = np.array([scalar_cosine(q, vectors[ref]) for ref in references], dtype='<f8')
            need(bit_equal(replay, ranks[lane, lo:hi]), 'independent-scalar-replay-all-three-arm-bits')
            replay_slots += len(replay)
    return ranks, {'all_sham_scores_exact_true_ordinal_permutation': True,
                   'duplicate_token_atom_score_bits_reused': True, 'technical_scalar_replay_exact': True,
                   'technical_native_token_rows_repeated_once_at_same_canonical_b32_geometry': True,
                   'technical_requests': technical, 'technical_arm_occurrences': replay_slots}


def exact_stage(path, expected, required):
    root = path.parent
    seen = {}
    for line in pinned_file(path, expected, 32_768).decode('ascii').splitlines():
        stamp, name = line.split('  ', 1)
        member = Path(name)
        need(pin(stamp) and name not in seen and not member.is_absolute() and '..' not in member.parts
             and name == member.as_posix(), 'exact-relative-stage-manifest-members')
        seen[name] = stamp
    for name, known in required.items():
        need(name in seen and (known is None or seen[name] == known), 'missing-required-stage-source-member')
        pinned_file(root/name, seen[name], 262_144)


def asset_hash(path, cap):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        info = os.fstat(fd)
        need(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= cap, 'bounded-local-e5-asset')
        h = sha256()
        count = 0
        while (data := f.read(1024*1024)):
            count += len(data)
            need(count <= info.st_size, 'frozen-e5-asset-length')
            h.update(data)
    need(count == info.st_size, 'frozen-e5-asset-length')
    return h.hexdigest()


class E419Physical:
    def __init__(self, model, torch):
        self.model = model
        self.torch = torch

    def forward(self, rows, width):
        torch = self.torch
        ids = np.zeros((BATCH, width), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = row
            mask[i, :len(row)] = 1
        with torch.inference_mode():
            x = torch.from_numpy(ids).to('cuda')
            a = torch.from_numpy(mask).to('cuda')
            out = self.model(input_ids=x, attention_mask=a, return_dict=True).last_hidden_state.float()
            need(out.shape == (BATCH, width, DIMENSION), 'frozen-e5-physical-token-state-shape')
            sums = (out*a.unsqueeze(-1)).sum(dim=1)
            means = (sums/a.sum(dim=1, keepdim=True)).cpu().numpy()
        torch.cuda.synchronize()
        return means


def init_frozen(args):
    # Keep heavyweight imports and model loading absent from the generated fixture.
    need(os.environ.get('HF_HUB_OFFLINE') == '1' and os.environ.get('TRANSFORMERS_OFFLINE') == '1'
         and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'offline-e419-deterministic-runtime-env')
    import tokenizers
    import torch
    import transformers

    lock = json.loads(pinned_file(HERE/'E5_LOCK.json', E419_LOCK, 8192))
    need(lock['revision'] == E419_REV and lock['capacity'] == CONTEXT and lock['dimension'] == DIMENSION,
         'frozen-e5-runtime-checkpoint-geometry')
    for name, expected in lock['files'].items():
        need(asset_hash(args.assets/name, 140*2**20 if name == 'model.safetensors' else 4*2**20) == expected,
             'exact-frozen-e5-local-asset-hash')
    need(str(torch.__version__) == TORCH_VERSION and torch.cuda.is_available() and torch.cuda.device_count() == 1
         and torch.cuda.get_device_name(0) == GPU_NAME, 'registered-e419-single-rtx-pytorch-runtime')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = tokenizers.Tokenizer.from_file(str(args.assets/'tokenizer.json'))
    prefixes = {role: tuple(tok.encode(role+': ', add_special_tokens=False).ids) for role in ('query', 'passage')}
    need(all(len(x) == 2 for x in prefixes.values()), 'pinned-e419-role-prefix-length')
    torch.cuda.reset_peak_memory_stats()
    model = transformers.AutoModel.from_pretrained(args.assets, local_files_only=True, trust_remote_code=False,
                                                    use_safetensors=True, torch_dtype=torch.float32)
    model.eval().requires_grad_(False).to('cuda')
    need(model.config.hidden_size == DIMENSION and model.config.max_position_embeddings == CONTEXT
         and model.config.vocab_size == VOCAB and all(x.dtype == torch.float32 for x in model.parameters()),
         'frozen-e419-exact-model-geometry-and-precision')
    torch.cuda.synchronize()
    runtime = {'device': GPU_NAME, 'torch': TORCH_VERSION, 'transformers': transformers.__version__,
               'tokenizers': tokenizers.__version__, 'numpy': np.__version__, 'parameter_dtype': 'float32',
               'pooling': 'masked-fp32-mean', 'norm': 'fp64-squared-norm-then-fp32',
               'score': 'fp64-coordinate-ordered-dot', 'tf32': False, 'deterministic_algorithms': True,
               'batch': BATCH, 'canonical_width_buckets': list(BUCKETS)}
    return E419Physical(model, torch), prefixes, runtime, lambda: int(torch.cuda.max_memory_allocated(0))


def write_private(path, data):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return sha256(data).hexdigest()


def headers(args, receipt):
    return {'study': STUDY, 'role': ROLE, 'stage_sha256': args.stage_sha256,
            'e636_protocol_sha256': PROTOCOL, 'e635_partition_sha256': PARTITION,
            'e419_stage_sha256': E419_STAGE, 'e419_embed_source_sha256': E419_CODE,
            'e419_lock_sha256': E419_LOCK, 'encoder_revision': E419_REV,
            'source_text_receipt_sha256': args.source_text_receipt_sha256, 'token_receipt_sha256': args.receipt_sha256,
            'token_compact_sha256': receipt['compact_sha256'], 'requests': receipt['requests'],
            'candidate_occurrences': receipt['candidate_occurrences'], 'arms': list(ARMS),
            'contains_truth': False, 'full_vectors_archived': False}


def publish(root, common, admission, arr, score, metrics, checks, runtime, elapsed, peak, guard):
    expected = {'scores': score, 'candidate_indptr': arr['candidate_indptr'], 'request_ids': arr['request_ids']}
    need(score.dtype.str == '<f8' and score.shape == (3, len(arr['true_ref']))
         and np.isfinite(score).all(), 'complete-keyless-score-constraint')
    with TemporaryDirectory(dir=root, prefix='.e637-seal-') as directory:
        temp = Path(directory)
        sink = BytesIO()
        np.savez(sink, **expected)
        raw = sink.getvalue()
        need(0 < len(raw) <= MAX_SCORE_BYTES, 'bounded-ragged-score-egress')
        compact = {'file': 'e5-scores.private.npz', 'bytes': len(raw), 'sha256': write_private(temp/'e5-scores.private.npz', raw),
                   'arrays': {k: {'dtype': a.dtype.str, 'shape': list(a.shape)} for k, a in expected.items()}}
        result = common | {'status': 'complete-keyless-e5-scores', 'compact': compact, 'geometry': metrics,
                           'admission': admission, 'checks': checks, 'runtime': runtime,
                           'application_wall_s': elapsed(), 'peak_cuda_allocated_bytes': peak()}
        receipt_pin = write_private(temp/'e5-scores.safe.json', wire(result))
        guard()
        os.link(temp/'e5-scores.private.npz', root/'e5-scores.private.npz', follow_symlinks=False)
        try:
            os.link(temp/'e5-scores.safe.json', root/'e5-scores.safe.json', follow_symlinks=False)
        except OSError:
            (root/'e5-scores.private.npz').unlink()
            raise
    return receipt_pin


def work(args, elapsed, guard):
    code_relative = Path(__file__).resolve().relative_to(args.stage_manifest.parent.resolve()).as_posix()
    lock_relative = (HERE/'E5_LOCK.json').relative_to(args.stage_manifest.parent.resolve()).as_posix()
    exact_stage(args.stage_manifest, args.stage_sha256, {code_relative: None, lock_relative: E419_LOCK})
    exact_stage(args.e419_source/'E419_STAGE.sha256', E419_STAGE, {'E5_LOCK.json': E419_LOCK,
                                                                   'embed_finqa_e5.py': E419_CODE})
    receipt = token_receipt(pinned_file(args.receipt, args.receipt_sha256, 32_768, private=True),
                            args.source_text_receipt_sha256)
    native_array = pinned_file(args.tokens, receipt['compact_sha256'], MAX_WIRE_BYTES, private=True)
    need(len(native_array) == receipt['compact_bytes'], 'exact-token-compact-size')
    arr = read_arrays(native_array, receipt)
    del native_array
    guard()
    model, prefixes, runtime, peak = init_frozen(args)
    layout = geometry(arr, receipt, prefixes)
    executor = Executor(model, guard)
    common = headers(args, receipt)
    timing = generated_admission(executor, layout, elapsed, receipt['candidate_occurrences'])
    admission = common | {'status': 'complete-generated-only-timing-admission', 'runtime': runtime,
                          'geometry': layout.counts, 'timing': timing}
    safe = write_private(args.output/'e5-admission.safe.json', wire(admission))
    token_digest_replay(arr, layout.counts['ordered_unique_token_rows_sha256'])
    vectors = encode_once(executor, layout)
    scores, checks = score_all(vectors, arr, layout, guard)
    del vectors
    token_digest_replay(arr, layout.counts['ordered_unique_token_rows_sha256'])
    checks['ordered_unique_token_rows_digest_replayed'] = True
    expected_calls = sum(ceil(len(ids)/BATCH) for ids in layout.widths.values())
    need(executor.counts['native-primary'] == expected_calls
         and executor.counts['native-technical-repeat'] == len(layout.widths)
         and executor.slots == layout.counts['scheduled_padded_slots'] + timing['generated_padded_slots']
             + timing['planned_native_repeat_padded_slots'], 'complete-actual-executed-canonical-b32-ledger')
    geom = layout.counts | {'executed_padded_slots': executor.slots, 'forward_calls': dict(executor.counts)}
    return publish(args.output, common, {'sha256': safe, 'projected_seconds': timing['projected_seconds']},
                   arr, scores, geom, checks, runtime, elapsed, peak, guard)


def main():
    p = ArgumentParser(description=__doc__)
    for name in ('assets', 'e419-source', 'tokens', 'receipt', 'stage-manifest', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    for name in ('stage-sha256', 'receipt-sha256', 'source-text-receipt-sha256'):
        p.add_argument('--'+name, required=True)
    args = p.parse_args()
    begin = perf_counter()
    elapsed = lambda: perf_counter()-begin

    def guard():
        need(elapsed() < MAX_WALL, 'application-wall-cap')

    created = False
    try:
        need(args.output.is_absolute() and args.output.parent == args.output.parent.resolve(strict=True),
             'fresh-canonical-keyless-output')
        args.output.mkdir(mode=0o700)
        created = True
        print(work(args, elapsed, guard))
    except Exception as exc:
        if created:
            status = {'study': STUDY, 'role': ROLE, 'status': 'stopped', 'contains_truth': False,
                      'reason': str(exc) if isinstance(exc, Stop) else 'frozen-e5-runtime-or-artifact-stop',
                      'error_type': type(exc).__name__, 'application_wall_s': elapsed()}
            write_private(args.output/'e5-stopped.safe.json', wire(status))
        raise SystemExit('e637-keyless-stop') from None


if __name__ == '__main__':
    main()
