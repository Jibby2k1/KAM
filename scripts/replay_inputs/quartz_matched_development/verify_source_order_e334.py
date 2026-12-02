"""Independently bind owner-local native QuaRTz reading order and publisher groups."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from stat import S_IMODE


REVISION = '28c1dbb56caf81799296cb17892fa73402e23464'
MATERIALIZATION = 'd984fe814b59f2196af6caceeb06bf81c9119491dae8b799e4edb0d3ce4b02a7'
AUDIT = '6265712615fda8e1bb3dfc386016275f04606f3a899d27143d823e8e0395262c'
READER = '674ceb81a64e388d6d77d1c426e14c4fc7db608212de0420c1468f13fd3ddd23'
VAL_ANCESTRY = 'ad3cef07b0c87366ee1b1bd4632f7434bf269d9cb061da254c04b95726af864e'
TRAIN_ANCESTRY = '0f739e319ee25588c4191f55dc1435c9309e966a291d722f9fd8359cac2bf727'
STUDY = 'kam-e334-quartz-perfect-knowledge-v1'
SOURCE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def hexdigest(value):
    return sha256(encode(value)).hexdigest()


def checked(path, pin, cap, *, private=True):
    stat = path.stat()
    require(path.is_file() and not path.is_symlink() and 0 < stat.st_size <= cap, 'invalid custody file')
    require(not private or S_IMODE(stat.st_mode) == 0o600, 'private input has unexpected permissions')
    raw = path.read_bytes()
    require(len(raw) == stat.st_size and sha256(raw).hexdigest() == pin, 'source hash mismatch')
    return raw


def rows(path, pin, n, cap):
    data = checked(path, pin, cap)
    values = [json.loads(row) for row in data.splitlines()]
    require(len(values) == n and all(type(row) is dict and type(row.get('ordinal')) is int and row['ordinal'] == i
                                    for i, row in enumerate(values)), 'native order or count differs')
    return values


def check_order(train, dev, reader, audit):
    require(len(train) == 2696 and len(dev) == len(reader) == 384, 'native order role cardinality differs')
    require(audit['revision'] == REVISION and audit['label_value_reads'] == 0 and
            audit['materialization_receipt_sha256'] == MATERIALIZATION and audit['independent_paths_exactly_agree'] is True
            and audit['decisions']['ordinary_development_label_blind_source_qualified'] is True,
            'ordinary source audit did not qualify')
    all_ids = set()
    for role in (train, dev):
        for row in role:
            require(set(row) == {'ordinal', 'id', 'para_id', 'para', 'question'} and
                    isinstance(row['id'], str) and SOURCE_ID.fullmatch(row['id']) and row['id'] not in all_ids and
                    isinstance(row['para_id'], str) and SOURCE_ID.fullmatch(row['para_id']),
                    'projection identity differs')
            all_ids.add(row['id'])
    parent_members = defaultdict(list)
    prior = {row['para_id'] for row in train}
    for i, (ancestry, row) in enumerate(zip(dev, reader, strict=True)):
        require(set(row) == {'ordinal', 'evidence', 'question', 'choices'} and row['ordinal'] == ancestry['ordinal'] == i
                and row['evidence'] == ancestry['para'] and row['question'] == ancestry['question'] and
                type(row['choices']) is list and len(row['choices']) == 2 and
                all(type(option) is str and option.strip() for option in row['choices']),
                'reader/ancestry parity differs')
        parent_members[ancestry['para_id']].append(i)
    partitions = sorted(({'dev_ordinals': ids, 'train_join': parent in prior, 'prior_scopes': []}
                         for parent, ids in parent_members.items()), key=lambda entry: entry['dev_ordinals'][0])
    parent_sha = hexdigest(partitions)
    require(len(partitions) == 41 and max(len(entry['dev_ordinals']) for entry in partitions) == 10 and
            all(not entry['train_join'] for entry in partitions) and
            all(audit['census']['scopes'][scheme]['component_partition_digest'] == parent_sha
                for scheme in ('full_exact', 'stemless_exact')), 'publisher grouping audit differs')
    order_sha = hexdigest([row['id'] for row in dev])
    return {'study': STUDY, 'revision': REVISION, 'validation_rows': len(dev), 'validation_reader_sha256': READER,
            'validation_ancestry_sha256': VAL_ANCESTRY, 'train_ancestry_sha256': TRAIN_ANCESTRY,
            'native_author_order_sha256': order_sha, 'publisher_groups': len(partitions), 'publisher_groups_max_size': 10,
            'full_exact_parent_digest': parent_sha, 'independent_paths_exactly_agree': True, 'labels_read': 0}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--views', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    os.umask(0o077)
    views = options.views
    material = json.loads(checked(views / 'materialization-safe.json', MATERIALIZATION, 8000))
    require(material['official_answer_key_column_value_reads'] == 0 and
            material['publisher_test_objects_opened'] == 0, 'materialized label-free source scope differs')
    report = check_order(rows(views / 'train-ancestry.private.jsonl', TRAIN_ANCESTRY, 2696, 2_000_000),
                         rows(views / 'validation-ancestry.private.jsonl', VAL_ANCESTRY, 384, 500_000),
                         rows(views / 'validation-reader.private.jsonl', READER, 384, 500_000),
                         json.loads(checked(options.audit, AUDIT, 15_000)))
    wire = encode(report) + b'\n'
    with options.output.open('xb') as handle:
        handle.write(wire)
    print(sha256(wire).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
