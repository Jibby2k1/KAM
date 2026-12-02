"""Create two independent local blind views of the frozen 48 development groups."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from collect_e264 import collect, digest, require


STRUCTURAL_SHA = 'f0362cf8982b65e2c34664af5b88dc37d3064a7dc13482c983b4aad4d34a4ce0'


def write(path, rows):
    data = b''.join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode() + b'\n'
                    for row in rows)
    with path.open('xb') as handle:
        handle.write(data)
    path.chmod(0o600)
    return sha256(data).hexdigest()


def blinded(bundle, salt):
    order = [(owner, stem, choices, gold, tag, fact) for owner, stem, choices, gold, authentic, distractor in bundle
             for tag, fact in (('origin', authentic), ('distractor', distractor))]
    order.sort(key=lambda entry: digest(['kam-e264-independent-judgments', salt, entry[0], entry[4]]))
    packet, sealed = [], []
    for i, (owner, stem, choices, gold, tag, fact) in enumerate(order, 1):
        packet.append({'number': i, 'question': stem, 'choices': dict(choices), 'fact': fact})
        sealed.append({'number': i, 'pair': digest(['kam-e264-custody-key', owner]), 'condition': tag, 'gold': gold})
    return packet, sealed


def run(args):
    exact, review = collect(args)
    require(sha256(exact).hexdigest() == STRUCTURAL_SHA and len(review) == 48,
            'review materials differ from the exact qualified structure')
    args.out.mkdir(mode=0o700)
    grants = {}
    for reviewer in ('a', 'b'):
        packet, sign = blinded(review, reviewer)
        require(len(packet) == len(sign) == 96, 'unexpected presentation count')
        grants[reviewer] = {'packet_sha256': write(args.out/f'reviewer-{reviewer}.jsonl', packet),
                            'sealed_mapping_sha256': write(args.out/f'custody-map-{reviewer}.jsonl', sign)}
    require(grants['a']['packet_sha256'] != grants['b']['packet_sha256'], 'repeated review order')
    safe = {'status': 'blinded-development-packets-ready', 'groups': 48, 'views_per_review': 96,
            'held_roles_opened': False, 'original_structure_sha256': STRUCTURAL_SHA, 'reviewers': grants}
    print(write(args.out/'packet-receipt-safe.json', [safe]))


def main():
    parser = ArgumentParser(description=__doc__)
    for path in ('source-package', 'source-safe', 'archive', 'dev-reader', 'tokenizer', 'out'):
        parser.add_argument('--'+path, required=True, type=Path)
    run(parser.parse_args())


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError):
        raise SystemExit('E264 independent local review package stopped.') from None
