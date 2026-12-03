#!/usr/bin/env python3
"""Reconstruct the declared Git tree from publisher metadata, by Git's byte format."""

from collections import defaultdict
import hashlib
from pathlib import Path

from census_e672 import LOCK_SHA256, blob_sha, exact_object, lineage, require, sha

ROOT = Path(__file__).resolve().parent


def main():
    lock = exact_object((ROOT / 'SOURCE_LOCK_E672.json').read_bytes(), LOCK_SHA256)
    metadata = (ROOT / 'upstream/publisher-tree.metadata.json').read_bytes()
    tree = exact_object(metadata, lock['publisher_tree_metadata_sha256'])
    require(len(metadata) == lock['publisher_tree_metadata_bytes'] and tree['truncated'] is False
            and tree['sha'] == lock['tree_sha1'], 'publisher-metadata')
    by_directory = defaultdict(list)
    by_path = {}
    for value in tree['tree']:
        path = value['path']
        directory, _, basename = path.rpartition('/')
        require(path not in by_path and value['type'] in {'blob', 'tree'}, 'publisher-tree-type')
        by_directory[directory].append((basename, value))
        by_path[path] = value
    for directory, items in by_directory.items():
        items.sort(key=lambda item: item[0].encode() + (b'/' if item[1]['type'] == 'tree' else b''))
        body = bytearray()
        for basename, value in items:
            body.extend(f"{int(value['mode'], 8):o} {basename}".encode() + b'\0')
            body.extend(bytes.fromhex(value['sha']))
        tree_sha = hashlib.sha1(f'tree {len(body)}\0'.encode() + body).hexdigest()
        require(tree_sha == (by_path[directory]['sha'] if directory else lock['tree_sha1']), 'git-tree-hash')
    require(set(by_directory) - {''} == {k for k, v in by_path.items() if v['type'] == 'tree'},
            'git-tree-completeness')
    objects = {path: {'bytes': value['size'], 'git_blob_sha1': value['sha']}
               for path, value in by_path.items() if value['type'] == 'blob'}
    require(objects == lock['objects'] and len(objects) == lock['archive_files']
            and sum(x['bytes'] for x in objects.values()) == lock['archive_blob_bytes'], 'git-blob-census')
    require(by_path['dataset']['sha'] == lock['dataset_tree_sha1']
            and by_path['dataset/tables']['sha'] == lock['tables_tree_sha1'], 'git-dataset-subtrees')
    government, bank = lineage(lock)
    for kind, roster in [('government', government), ('bank', bank)]:
        require(sum(objects['dataset/tables/' + name]['bytes'] for name in roster) == lock[kind + '_table_bytes'],
                'table-byte-census')
    source = (ROOT / 'upstream/TableInitServiceImpl.java').read_bytes()
    require(sha(source) == lock['parser_source_sha256']
            and blob_sha(source) == objects[lock['parser_source']]['git_blob_sha1'], 'exact-author-parser-source')
    print('Publisher metadata replay passed for 443 files, 32 subtrees, 59 GENESIS families and the author parser.')


if __name__ == '__main__':
    main()
