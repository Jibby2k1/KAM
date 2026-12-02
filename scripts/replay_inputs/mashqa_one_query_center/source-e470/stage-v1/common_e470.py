"""Authenticated E466 blind inputs and unmodified E451/E441 source parents."""
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from io import BytesIO
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = ROOT / 'e451'
E441 = PARENT / 'e441-verified'
PROTOCOL = 'eca1d8d71257d839156e9d8b1fda3403f7aa20645a0107b8e77d31a4df4b064a'
E451_STAGE = '25e9f262f45721fd2a7e6180bdd3eddcec686e407645723ef0268fca285eb2b8'
E451_SELECTION = '23bb72323f23dd84bd5e3e30db035e5e709502185be71c58a2e98393a0dd81a6'
E450_STAGE = '4015af5045de2eee8d79b2be8f65030baeb723e2aa1dab1aeab5f2141c7095f1'
E450_HANDOFF = '667b8f230e404156c07ab741b2664c3709737e951c5025dc2d2585418169c0e8'
E466_STAGE = '8bb7a5b60a2e0c9046b9441da5afd3257913de719ef300e5c8f0261b394515e2'
E466_PROTOCOL = '15b5842b015d7ab09f2b01a76da8d388f5d80bb899ee536172a73513ab668933'
E466_STUDY = 'kam-mashqa-unused-train-assessment-e466-v1'
E461_PROJECTION = '58b9e0844b53e1e7bcac567b1d6651fe1a0248b9e3711af43aec57e7c8ae9299'
SOURCE_CAPACITY = 'b61dc2ee121e74aa5108eb8b7700dcdf85b6f721e4a366fa3330ab04f022c246'
ROLE = 'unused-train-assessment'
RANK_STUDY = 'kam-mashqa-e470-unused-train-stock-ranked-v1'
LEXICAL_STUDY = 'kam-mashqa-e470-original-sentence-bm25-v1'
E441_LEXICAL = '5ce5933ee15d2775c984d291bfcf25cbc4b2fb3bc9074cd74c60b727c62c8a87'
CAP = 384 * 1024**2
FILES = {'PROSPECTIVE_E470.md', 'README.md', 'common_e470.py', 'lexical_e470.py', 'rank_e470.py', 'fixture_e470.py',
         'GENERATED_E470.safe.json'}


@dataclass(frozen=True)
class Target:
    source: str
    wire: str
    token: str
    encoding: str
    questions: int
    candidates: int
    min_width: int
    max_width: int


NATIVE = Target(
    '98784d2345cad49cecd415d3362360f305c3dff3de297088f85fa8745fbfefa5',
    'efb3f0d73939309ece161d51252f6a1f33a5457edb6e8eddce67c4ff29038c34',
    'f058ab15912d5ba448e9dfeea9a056a514a5c5728a746e4d96d1f44e8d439779',
    '555c9d16a0516501346117c79f00139bd1039d24f7e60e1074c59380360f72f0',
    1544, 58904, 6, 207,
)


def need(value, code):
    if not value:
        raise ValueError(code)


def pin(raw):
    return sha256(raw).hexdigest()


def manifest(root, name, expected):
    loc = root / name
    need(loc.resolve() == loc, 'e470-source-manifest-path')
    raw = loc.read_bytes()
    need(pin(raw) == expected, 'e470-source-manifest-sha256')
    items = set()
    for line in raw.decode('ascii').splitlines():
        sha, filename = line.split('  ', 1)
        item = root / filename
        need(filename not in items and item.resolve() == item and item.is_relative_to(root) and item.is_file()
             and pin(item.read_bytes()) == sha, 'e470-source-file-roster-or-sha256')
        items.add(filename)
    return items


def verify_stage(expected):
    upstream = manifest(PARENT, 'E451_STAGE.sha256', E451_STAGE)
    actual = manifest(ROOT, 'E470_STAGE.sha256', expected)
    need(actual == FILES | {f'e451/{name}' for name in upstream | {'E451_STAGE.sha256'}}
         and pin((ROOT / 'PROSPECTIVE_E470.md').read_bytes()) == PROTOCOL, 'e470-stage-source-scope')


def load_module(directory, name):
    sys.path.insert(0, str(directory))
    try:
        mod = import_module(name)
        need(Path(mod.__file__).resolve() == directory / (name + '.py'), 'e470-parent-module-origin')
    finally:
        sys.path.remove(str(directory))
    return mod


def lexical_modules():
    return tuple(load_module(E441, name) for name in ('e424_io', 'custody_e441', 'e424_features', 'lexical_e441'))


def safe_source(receipt, plan):
    shape = receipt['shape']
    need(receipt['study'] == E466_STUDY and receipt['role'] == ROLE and receipt['literal_source_role'] == '_train'
         and receipt['protocol_sha256'] == E466_PROTOCOL and receipt['stage_sha256'] == E466_STAGE
         and receipt['source_capacity_sha256'] == SOURCE_CAPACITY and receipt['e461_projection_sha256'] == E461_PROJECTION
         and receipt['explicit_twin_group_in_blind_wire'] is False and receipt['owner_keys_transfer_authorized'] is False
         and shape['blind_sha256'] == plan.wire and shape['documents'] == shape['questions'] == plan.questions
         and shape['candidate_instances'] == plan.candidates
         and (shape['candidate_width_min'], shape['candidate_width_max']) == (plan.min_width, plan.max_width),
         'e470-exact-original-training-source-shape')
    return {key: shape[key] for key in ('documents', 'questions', 'candidate_instances')}


def safe_tokens(tok, custody, io, plan):
    need(tok['study'] == E466_STUDY and tok['role'] == ROLE and tok['protocol_sha256'] == E466_PROTOCOL
         and tok['stage_sha256'] == E466_STAGE and tok['source_safe_sha256'] == plan.source
         and tok['source_capacity_sha256'] == SOURCE_CAPACITY and tok['e461_projection_sha256'] == E461_PROJECTION
         and tok['blind_input_sha256'] == plan.wire and (tok['questions'], tok['candidate_instances']) == (plan.questions, plan.candidates)
         and tok['table_rows'] == 0 and tok['encoder_revision'] == custody.E5_REVISION
         and tok['tokenizer_sha256'] == custody.E5_TOKENIZER and tok['long_input_policy_sha256'] == custody.E5_POLICY
         and tok['source_archive_opened_by_token_process'] is False and tok['owner_keys_opened_by_token_process'] is False
         and tok['no_truncation'] is True and tok['gold_or_model_scores_opened'] is False and io.pin(tok['tokens_sha256']),
         'e470-exact-e466-blind-token-receipt')


def token_inputs(folder, io, custody, feature_io, plan):
    custody.ensure_dir(folder, custody.TOKENS_ROSTER)
    tok = custody.safe(folder / 'token-receipt.safe.json', plan.token)
    safe_tokens(tok, custody, io, plan)
    scope = feature_io.Scope(ROLE, plan.source, plan.wire, plan.questions, None, candidates=plan.candidates)
    raw = io.read_bytes(folder / 'tokens.private.npz', tok['tokens_sha256'], CAP)
    numeric = feature_io.lexical_arrays(raw, tok, scope)
    _, _, kinds, offsets, _, _ = numeric
    widths = np.diff(offsets)
    need(not kinds.any() and (int(widths.min()), int(widths.max())) == (plan.min_width, plan.max_width),
         'e470-single-sentence-type-ordered-width-bounds')
    prefixes = {'query': (23032, 1024), 'candidate': (6019, 1024)}
    with np.load(BytesIO(raw), allow_pickle=False) as bundle:
        for name, prefix in prefixes.items():
            starts = bundle[name + '_sequence_indptr'][:-1]
            ids = bundle[name + '_tokens']
            need(np.all(ids[starts + 1] == prefix[0]) and np.all(ids[starts + 2] == prefix[1]),
                 'e470-actual-e419-prefixes')
    return scope, numeric, tok


def numeric_npz(**slots):
    stream = BytesIO()
    np.savez(stream, **slots)
    return stream.getvalue()
