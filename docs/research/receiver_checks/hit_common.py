"""Constants and provenance shared by training and independent verification."""
import json
from hashlib import sha256

SEEDS = (1101,1102,1103)
AGES = ('0','8','32','128')
BASES = ('full','diagonal')
SHAMS = tuple('perm_%d'%i for i in range(1,9))
ARMS = (*BASES,'observed','observed_diagonal',*SHAMS)
CONTROLS = ('adam03','adam10','metadata_affine','frozen','native','stock')
TERMS = ('linear','predictive_kl','correction','gain','conditional_kl')
ONLINE = '1a85b58e5ae343c9af4c8f86dc6cd774a3e64e47279775f8bb45df7519418caf'
TRANSFER = 'c7bfab95bca650b71f8cab77526c30177087d46572f44f268a84320f0f2d4f17'
TARGETS = {'web':53999,'apnic':68510,'datacite':36896}
GROUPS = {'web':64,'apnic':44,'datacite':31}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked_parents(prior,transfer,seed):
    assert digest(prior/'DECISION.safe.json') == ONLINE and digest(transfer/'DECISION.safe.json') == TRANSFER
    old_file = prior/f'RESULT_{seed}.json'
    held_file = transfer/f'TRANSFER_{seed}.json'
    old,held = read(old_file),read(held_file)
    assert old['seed'] == held['seed'] == seed
    assert digest(old_file) == read(prior/'DECISION.safe.json')['result_sha256'][str(seed)] == held['online']
    assert digest(held_file) == read(transfer/'DECISION.safe.json')['results'][str(seed)]
    assert digest(prior/'INPUT.sha256') == old['inputs']
    assert digest(transfer/'INPUT.sha256') == held['inputs']
    return old,held


def prior_panel(old,held,age,role):
    if role=='web':
        d=old['ages'][age]['scores']
        return d['all']['counts'],d['hit']['counts'],d['all']['loss'],d['miss']['loss']['native']
    d=held['ages'][age]['scores'][role]
    return d['counts']['all'],d['counts']['hit'],d['loss']['all'],d['loss']['miss']['native']
