"""E466 handoff identities and the exact private artifact boundary."""
from hashlib import sha256
import importlib
from pathlib import Path
import sys

from e437 import e435_source as io

ROOT = Path(__file__).resolve().parent
STUDY = 'kam-mashqa-unused-train-assessment-e466-v1'
LABEL_STUDY = 'kam-mashqa-unused-train-assessment-owner-key-e466-v1'
ROLE = 'unused-train-assessment'
PROTOCOL = '15b5842b015d7ab09f2b01a76da8d388f5d80bb899ee536172a73513ab668933'
E461_STAGE = 'af12bbcd78b5dc56588fe502faf4e484d0bf727f51e4546996227472a3a01a3e'
E461_PROJECTION = '58b9e0844b53e1e7bcac567b1d6651fe1a0248b9e3711af43aec57e7c8ae9299'
E450_STAGE = '4015af5045de2eee8d79b2be8f65030baeb723e2aa1dab1aeab5f2141c7095f1'
E450_HANDOFF = '667b8f230e404156c07ab741b2664c3709737e951c5025dc2d2585418169c0e8'
ARCHIVE = '66c5b829d961a697fad4e2a6ecbb413cf1e2640fbf8b0962ec3ae9f5a55dea72'
GRAPH = '7096fce5e6cb7d3c29fc400986915e9627188381b1c960550c9eec72a400bf0c'
CAPACITY = 'b61dc2ee121e74aa5108eb8b7700dcdf85b6f721e4a366fa3330ab04f022c246'
ROLE_COUNTS = {'fit': 2533, 'tuning': 383, 'unused-strict': 772, 'unused-other': 598}
PURE_DOCUMENTS = 4395
COUNT = ROLE_COUNTS['unused-strict']
GEOMETRY = {'canonical_position_matches': 597, 'any_strict_pair_position_matches': 674,
            'union_fits_at_5': 231, 'both_endpoint_supports_fit_at_5': 501}
MAX_BLIND = 64 * 1024**2
E437_ENGINE = 'ac37716de5653f8e9be187ebfd05694cc6b64f589390e86dae0bdd77ba099391'
E435_IO = 'ec329addee9f8b1be8f6bee135e2f63118e8a12fd709d252e1bfe71be27c6047'

PARENT_REPLAY = {
    'mashqa_pure_train_projector_e461/project_e461.py': '25357ee0dad68a7d530005297558e71a159ffaf23dd5bdc05b46dae30c9ee704',
    'mashqa_unused_train_census_e459/census_e459.py': '4f9d9d5ed429b3d71349729e9a6ca9f7c6c9c06f96545f79ff8df45ebd1fa7f2',
    'mashqa_unused_train_census_e459/reconcile_e459.py': '0015fb7776e1ecd1d8d466b4c1182c6b60cfbea43428cbc1f5a180e68d57f5e7',
    'mashqa_e450_handoff/E450_STAGE.sha256': E450_STAGE,
    'mashqa_pure_train_projector_e461/E461_STAGE.sha256': E461_STAGE,
}

STAGE_NAMES = {
    'PROSPECTIVE_E466.md', 'README.md', 'common_e466.py', 'materialize_e466.py', 'tokenize_e466.py',
    'fixture_e466.py', 'GENERATED_E466.safe.json', 'e437/e435_source.py', 'e437/handoff_e437.py',
}
need = io.need


def pin(raw):
    return sha256(raw).hexdigest()


def stage(expected):
    raw = io.read(ROOT / 'E466_STAGE.sha256', expected, 8192)
    members = {}
    for line in raw.decode('ascii').splitlines():
        parts = line.split('  ', 1)
        need(len(parts) == 2 and parts[1] in STAGE_NAMES and parts[1] not in members,
             'e466-stage-source-roster')
        members[parts[1]] = parts[0]
    need(members.keys() == STAGE_NAMES and members['PROSPECTIVE_E466.md'] == PROTOCOL
         and members['e437/handoff_e437.py'] == E437_ENGINE and members['e437/e435_source.py'] == E435_IO,
         'e466-stage-source-roster')
    for name, value in members.items():
        io.read(ROOT / name, value, 256 * 1024)


def engine():
    """The portable token process requires only the two vendored source files."""
    base = ROOT / 'e437'
    io.read(base / 'e435_source.py', E435_IO, 256 * 1024)
    io.read(base / 'handoff_e437.py', E437_ENGINE, 256 * 1024)
    sys.path.insert(0, str(base))
    module = importlib.import_module('handoff_e437')
    need(Path(module.__file__).resolve() == base / 'handoff_e437.py', 'e466-token-parent-origin')
    return module


def replay_parent(base):
    need(base.is_absolute() and base == base.resolve(), 'e466-parent-root-path')
    for name, expected in PARENT_REPLAY.items():
        io.read(base / name, expected, 256 * 1024)
    # Verify source hashes before importing transitive modules, including the E448/E443 sources.
    raw = (base / 'mashqa_e450_handoff/E450_STAGE.sha256').read_bytes()
    for line in raw.decode('ascii').splitlines():
        expected, name = line.split('  ', 1)
        target = base / name
        need(target.is_relative_to(base), 'e466-parent-source-path')
        io.read(target, expected, 256 * 1024)
    directory = base / 'mashqa_pure_train_projector_e461'
    sys.path.insert(0, str(directory))
    module = importlib.import_module('project_e461')
    need(Path(module.__file__).resolve() == directory / 'project_e461.py', 'e466-source-parent-origin')
    module.stage_identity(E461_STAGE)
    module.gate.old.verify_stage(E450_STAGE)
    return module
