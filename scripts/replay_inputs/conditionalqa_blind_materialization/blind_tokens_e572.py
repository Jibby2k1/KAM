"""Tokenize an anonymous owner-local pipe with no access to source or grading keys."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import sys

import numpy as np


STUDY = 'kam-conditionalqa-blind-materialization-e572-v1'
ROLE = 'project-held-original-author-train'
ENCODER_REVISION = 'ffb93f3bd4047442299a41ebb6fa998a38507c52'
TOKENIZER_SHA = 'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'
LONG_POLICY = '38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4'
PIPE_CAP = 64 * 1024**2
HEX64 = re.compile(r'[0-9a-f]{64}')
WORD = re.compile(r'[\w]+', re.UNICODE)
BLIND_FILES = {'tokens.private.npz', 'request-index.private.npz', 'lexical-terms.private.npz', 'token-receipt.safe.json'}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def wire(data):
    return (json.dumps(data, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False) + '\n').encode('ascii')


def decode(data):
    def unique(rows):
        result = {}
        for key, value in rows:
            require(key not in result, 'repeated_fields_in_blind_pipe')
            result[key] = value
        return result
    return json.loads(data.decode('ascii'), object_pairs_hook=unique)


def private_folder(path):
    require(path.is_absolute() and path.resolve(strict=True) == path, 'canonical_private_folder')
    info = path.stat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077, 'owner_private_folder')


def write_new(path, data):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(data)


def tokenizer(path):
    from tokenizers import Tokenizer
    require(path.is_absolute() and path.is_file() and path.stat().st_size < 12 * 1024**2, 'bounded_local_tokenizer')
    raw = path.read_bytes()
    require(digest(raw) == TOKENIZER_SHA, 'exact_existing_e419_tokenizer')
    tok = Tokenizer.from_str(raw.decode('utf-8'))
    tok.no_truncation()
    tok.no_padding()
    require(tok.get_vocab_size() == 30522 and tuple(tok.token_to_id(v) for v in ('[PAD]', '[CLS]', '[SEP]')) == (0,101,102),
            'exact_e5_special_ids')
    return tok


def flat(sequences):
    bounds = np.zeros(len(sequences) + 1, dtype=np.int64)
    bounds[1:] = np.cumsum([len(v) for v in sequences], dtype=np.int64)
    values = np.fromiter((token for row in sequences for token in row), dtype=np.int32, count=int(bounds[-1]))
    return bounds, values


def npz(arrays):
    data = BytesIO()
    np.savez_compressed(data, **arrays)
    return data.getvalue()


def shape_inputs(payload, expected_n):
    require(type(payload) is dict and set(payload) == {'study', 'role', 'requests'} and payload['study'] == STUDY
            and payload['role'] == ROLE and type(payload['requests']) is list and len(payload['requests']) == expected_n > 0,
            'exact_study_blind_pipe_envelope')
    samples = payload['requests']
    ids = []
    for row in samples:
        require(type(row) is dict and set(row) == {'request', 'query', 'bank'} and type(row['request']) is str
                and HEX64.fullmatch(row['request']) is not None and type(row['query']) is str and row['query'].strip()
                and type(row['bank']) is list and row['bank'] and all(type(x) is str for x in row['bank']),
                'blind_pipe_contains_unexpected_fields_or_shape')
        ids.append(row['request'])
    require(ids == sorted(set(ids)), 'unique_fixed_opaque_request_order')
    return samples, np.frombuffer(b''.join(bytes.fromhex(x) for x in ids), dtype=np.uint8).copy().reshape(-1, 32)


def build_payload(tok, payload, expected_n):
    samples, request_ids = shape_inputs(payload, expected_n)
    prefixes = {mode: tuple(tok.encode(mode + ': ', add_special_tokens=False).ids) for mode in ('query', 'passage')}
    require(all(len(v) == 2 for v in prefixes.values()), 'registered_e5_role_prefix')
    token_rosters = {'query': {}, 'passage': {}}
    token_text_refs = {'query': {}, 'passage': {}}
    word_rosters = {'query': {}, 'passage': {}}
    query_ref, candidate_ref, lexical_refs, offsets = [], [], [], [0]
    word_query_rows = []

    def token_ref(mode, text):
        if text not in token_text_refs[mode]:
            ids = tuple(tok.encode(mode + ': ' + text).ids)
            require(4 <= len(ids) <= 8192 and ids[0] == 101 and ids[-1] == 102 and ids[1:3] == prefixes[mode]
                    and all(0 < atom < 30522 for atom in ids), 'exact_e419_sequence_envelope')
            token_text_refs[mode][text] = token_rosters[mode].setdefault(ids, len(token_rosters[mode]))
        return token_text_refs[mode][text]

    def words(mode, text):
        if text not in word_rosters[mode]:
            word_rosters[mode][text] = tuple(WORD.findall(text.casefold()))
        return word_rosters[mode][text]

    unique_lexical_passages = {}
    for row in samples:
        query_ref.append(token_ref('query', row['query']))
        word_query_rows.append(words('query', row['query']))
        for term in row['bank']:
            candidate_ref.append(token_ref('passage', term))
            words_one = words('passage', term)
            lexical_refs.append(unique_lexical_passages.setdefault(words_one, len(unique_lexical_passages)))
        offsets.append(len(candidate_ref))
    q_seqs, p_seqs = list(token_rosters['query']), list(token_rosters['passage'])
    qoff, qt = flat(q_seqs)
    poff, pt = flat(p_seqs)
    bounds = np.asarray(offsets, dtype=np.int64)
    token_arrays = {'query_sequence_indptr': qoff, 'query_tokens': qt, 'query_reference': np.asarray(query_ref, np.int32),
                    'candidate_sequence_indptr': poff, 'candidate_tokens': pt, 'candidate_reference': np.asarray(candidate_ref, np.int32),
                    'candidate_kind': np.zeros(len(candidate_ref), np.uint8), 'candidate_indptr': bounds}
    vocab = sorted({word for row in (*word_query_rows, *unique_lexical_passages) for word in row})
    lexicon = {word: i for i, word in enumerate(vocab)}
    qbound, qw = flat([tuple(lexicon[w] for w in row) for row in word_query_rows])
    pbound, pw = flat([tuple(lexicon[w] for w in row) for row in unique_lexical_passages])
    terms = {'query_word_indptr': qbound, 'query_words': qw,
             'candidate_word_sequence_indptr': pbound, 'candidate_words': pw,
             'candidate_word_reference': np.asarray(lexical_refs, np.int32), 'candidate_indptr': bounds}
    note = {'questions': len(query_ref), 'candidate_instances': len(candidate_ref), 'table_rows': 0,
            'unique_query_tokens': len(q_seqs), 'unique_passage_tokens': len(p_seqs),
            'query_unique_token_total': len(qt), 'passage_unique_token_total': len(pt),
            'query_max_tokens': max(map(len, q_seqs)), 'passage_max_tokens': max(map(len, p_seqs)),
            'long_query_sequences': sum(len(v) > 512 for v in q_seqs), 'long_passage_sequences': sum(len(v) > 512 for v in p_seqs),
            'long_query_instances': sum(len(q_seqs[i]) > 512 for i in query_ref),
            'long_passage_instances': sum(len(p_seqs[i]) > 512 for i in candidate_ref),
            'no_truncation': True, 'gold_or_model_scores_opened': False, 'request_handle_bytes': 32,
            'lexical_term_count': len(vocab), 'lexical_passage_sequence_count': len(unique_lexical_passages),
            'lexical_word_dictionary_emitted': False, 'all_lexical_and_e5_occurrence_offsets_match': True}
    return token_arrays, {'request_ids': request_ids}, terms, note


def produce(args, incoming):
    private_folder(args.output)
    require(not any(args.output.iterdir()), 'fresh_blind_output_folder')
    require(0 < args.pipe_bytes <= PIPE_CAP and HEX64.fullmatch(args.pipe_sha256) is not None and
            HEX64.fullmatch(args.source_safe_sha256) is not None, 'bounded_ephemeral_pipe_contract')
    raw = incoming.read(args.pipe_bytes + 1)
    require(len(raw) == args.pipe_bytes and digest(raw) == args.pipe_sha256, 'untampered_ephemeral_blind_pipe')
    arrays, handles, terms, result = build_payload(tokenizer(args.tokenizer), decode(raw), args.requests)
    pins = {name: write_new(args.output / name, npz(bundle)) for name, bundle in
            (('tokens.private.npz', arrays), ('request-index.private.npz', handles), ('lexical-terms.private.npz', terms))}
    out = {'study': STUDY, 'role': ROLE, 'source_safe_sha256': args.source_safe_sha256,
           'tokenizer_sha256': TOKENIZER_SHA, 'encoder_revision': ENCODER_REVISION, 'long_input_policy_sha256': LONG_POLICY,
           'tokens_sha256': pins['tokens.private.npz'], 'request_index_sha256': pins['request-index.private.npz'],
           'lexical_terms_sha256': pins['lexical-terms.private.npz'], 'blind_input_sha256': args.pipe_sha256,
           'native_raw_files_or_gold_key_opened_by_blind_process': False, 'no_encoding_or_ranking_ran': True, **result}
    return write_new(args.output / 'token-receipt.safe.json', wire(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--pipe-bytes', type=int, required=True)
    p.add_argument('--pipe-sha256', required=True)
    p.add_argument('--source-safe-sha256', required=True)
    p.add_argument('--requests', type=int, required=True)
    try:
        print(produce(p.parse_args(), sys.stdin.buffer))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, OverflowError):
        raise SystemExit('e572-blind-tokenization-boundary-stop') from None


if __name__ == '__main__':
    main()
