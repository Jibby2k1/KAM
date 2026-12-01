"""Replay reference GTR encoding with a pinned-shape prior embedding cache."""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter
import runpy
from types import SimpleNamespace

import numpy as np

BATCH = 128
DIMS = 768


def hash_file(path):
    with path.open('rb') as file:
        return __import__('hashlib').file_digest(file, 'sha256').hexdigest()


def write_json(path, data):
    with path.open('x', encoding='utf-8') as file:
        json.dump(data, file, indent=2, sort_keys=True)
        file.write('\n')


def load_json(path, expected_hash):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == expected_hash
    return json.loads(gzip.decompress(data))


def layout(codec, texts):
    keys = sorted(texts, key=lambda key: (len(texts[key].split()), key))
    tokens = {}
    for start in range(0, len(keys), 1024):
        subset = keys[start:start + 1024]
        values = codec([texts[key] for key in subset], padding=False, truncation=False)
        assert set(values) == {'input_ids', 'attention_mask'}
        for key, ids, mask in zip(subset, values['input_ids'], values['attention_mask'], strict=True):
            assert 0 < len(ids) <= 512 and mask == [1] * len(ids)
            tokens[key] = ids
    shapes = {}
    for start in range(0, len(keys), BATCH):
        batch = keys[start:start + BATCH]
        shape = (len(batch), max(len(tokens[key]) for key in batch))
        shapes.update(dict.fromkeys(batch, shape))
    return keys, tokens, shapes


def sealed_cache(directory, fingerprint, gtr, texts, reference, encoder_assets_hash):
    directory.mkdir(mode=0o700)
    tensor, indices = reference
    keys, _, shapes = layout(gtr.codec, texts)
    assert indices == {key: index for index, key in enumerate(keys)}
    path = directory / 'vectors.npy'
    with path.open('xb') as file:
        np.save(file, tensor.cpu().numpy(), allow_pickle=False)
    contract = {'platform': platform.platform(), 'processor': platform.machine(),
                'torch_version': str(gtr.torch.__version__),
                'transformers_version': __import__('transformers').__version__, 'numeric_device': gtr.device,
                'asset_manifest_sha256': encoder_assets_hash, 'candidate_source_sha256': fingerprint,
                'storage_format': 'float32 NumPy C-contiguous little-endian with ordered shape rows',
                'vector_sha256': hash_file(path), 'rows': [[key, *shapes[key]] for key in keys]}
    manifest = directory / 'manifest.json'
    write_json(manifest, contract)
    return hash_file(manifest)


def incremental(gtr, directory, expected_metadata_hash, texts, fingerprint, encoder_assets_hash):
    manifest_path = directory / 'manifest.json'
    raw_manifest = manifest_path.read_bytes()
    assert sha256(raw_manifest).hexdigest() == expected_metadata_hash
    manifest = json.loads(raw_manifest)
    assert manifest['platform'] == platform.platform() and manifest['processor'] == platform.machine()
    assert manifest['torch_version'] == str(gtr.torch.__version__)
    assert manifest['transformers_version'] == __import__('transformers').__version__
    assert manifest['numeric_device'] == gtr.device and manifest['asset_manifest_sha256'] == encoder_assets_hash
    assert manifest['candidate_source_sha256'] == fingerprint
    cached_vectors = directory / 'vectors.npy'
    assert hash_file(cached_vectors) == manifest['vector_sha256']
    memory = np.load(cached_vectors, allow_pickle=False)
    assert memory.dtype == np.dtype('<f4') and memory.shape == (len(manifest['rows']), DIMS)
    assert memory.flags.c_contiguous
    indexed = {(key, size, width): position for position, (key, size, width) in enumerate(manifest['rows'])}
    assert len(indexed) == len(memory)
    keys, tokens, shapes = layout(gtr.codec, texts)
    misses = defaultdict(list)
    found_input, found_output = [], []
    for position, key in enumerate(keys):
        lookup = (key, *shapes[key])
        if (source := indexed.get(lookup)) is not None:
            found_input.append(source)
            found_output.append(position)
        else:
            misses[shapes[key]].append((position, tokens[key]))
    torch = gtr.torch
    output = torch.empty((len(keys), DIMS), dtype=torch.float32, device=gtr.device)
    found_rows = torch.from_numpy(memory[np.asarray(found_input, dtype=np.int64)]).to(gtr.device)
    output[torch.tensor(found_output, dtype=torch.long, device=gtr.device)] = found_rows
    scheduled, calls = 0, 0
    with torch.inference_mode():
        assert gtr.codec.pad_token_id == 0 and gtr.codec.eos_token_id == 1
        for (size, width), rows in sorted(misses.items()):
            for start in range(0, len(rows), size):
                batch = rows[start:start + size]
                tokens_array = np.zeros((size, width), dtype=np.int64)
                active = np.zeros_like(tokens_array)
                for i, (_, token_row) in enumerate(batch):
                    tokens_array[i, :len(token_row)] = token_row
                    active[i, :len(token_row)] = 1
                tokens_array[len(batch):, 0] = 1
                active[len(batch):, 0] = 1
                inputs = torch.from_numpy(tokens_array).to(gtr.device)
                valid = torch.from_numpy(active).to(gtr.device)
                hidden = gtr.net(input_ids=inputs, attention_mask=valid).last_hidden_state
                pooled = (hidden * valid.unsqueeze(-1)).sum(1)
                vectors = torch.nn.functional.normalize(pooled, dim=-1)
                positions = torch.tensor([row[0] for row in batch], dtype=torch.long, device=gtr.device)
                output[positions] = vectors[:len(batch)]
                scheduled += size * width
                calls += 1
    assert bool(torch.isfinite(output).all().cpu())
    state = {'prior_rows_reused': len(found_input), 'rows_reevaluated': len(keys) - len(found_input),
             'padded_positions': scheduled, 'reference_padded_positions': sum(width for _, width in shapes.values()),
             'network_calls': calls, 'cached_vector_file_bytes': cached_vectors.stat().st_size}
    return output, {key: index for index, key in enumerate(keys)}, state


def ranks(dense, lexical, gtr, banks, mappings, queries, cache):
    tensor, lookup = cache[:2]
    result = {'dense': [], 'hybrid': []}
    for i, ((ids, keys), bank) in enumerate(zip(mappings, banks, strict=True)):
        index = lexical.Index(bank['profiles'])
        perm = gtr.torch.tensor([lookup[key] for key in keys], device=gtr.device)
        search = dense['Search'](gtr, ids, tensor[perm], index, dense['full_ranker'](lexical))
        requests = [words for ordinal, words in queries.values() if ordinal == i]
        for offset in range(0, len(requests), 64):
            response = search.search(requests[offset:offset + 64], tuple(result))
            for arm in result:
                result[arm].extend(response[arm])
    assert all(len(value) == len(queries) for value in result.values())
    return result


def compare(gtr, a, b):
    assert a[1] == b[1]
    x, y = [value[0].cpu().numpy() for value in (a, b)]
    differences = x.view(np.uint32) != y.view(np.uint32)
    return {'changed_vectors': int(differences.any(axis=1).sum()), 'changed_elements': int(differences.sum()),
            'max_embedding_drift': float(np.max(np.abs(x - y))), 'candidate_vectors_checked': len(x)}


def run(repo, previous, later, assets, output):
    if not __debug__:
        raise RuntimeError('the protocol requires active verification')
    scope = Path(__file__).resolve().parent
    lock = json.loads((scope / 'lock.json').read_bytes())
    source = repo / 'scripts/replay_inputs/debian_gtr_dense_scout/dense_scout.py'
    lexical_source = repo / 'scripts/replay_inputs/debian_development_lexical_scout/scout-source.py'
    for path in (source, lexical_source, scope / 'protocol.json', Path(__file__), scope / 'fixture-receipt.json',
                 scope / 'shape-estimate.json'):
        assert hash_file(path) == lock['source_sha256'][path.name]
    dense, lexical = runpy.run_path(str(source)), SimpleNamespace(**runpy.run_path(str(lexical_source)))
    assets_hash = hash_file(assets / 'assets.json')
    assert assets_hash == lock['assets_manifest_sha256']
    dense['verify_assets'](lexical, assets)
    a_hash, b_hash, queries_hash = lock['development_inputs_sha256']
    a_banks = load_json(previous / 'restricted/augmented-banks.json.gz', a_hash)
    b_banks = load_json(later / 'restricted/augmented-banks.json.gz', b_hash)
    queries = load_json(later / 'restricted/blind-queries.json.gz', queries_hash)
    a_texts, a_mappings = dense['content_map'](a_banks)
    b_texts, b_mappings = dense['content_map'](b_banks)
    assert (len(a_texts), len(b_texts), len(queries)) == (37256, 37443, 760)
    gtr = dense['GTR'](assets / 'model', 'mps')
    assert gtr.codec.padding_side == 'right'
    gtr.encode(['generated warmup'] * BATCH)
    gtr.sync()
    work = output.parent / 'prior-cache'
    build = dense['candidate_cache']
    prior, seed_ms = dense['measured'](gtr, lambda: build(gtr, a_texts, a_mappings, BATCH))
    started = perf_counter()
    manifest_hash = sealed_cache(work, a_hash, gtr, a_texts, prior, assets_hash)
    write_ms = (perf_counter() - started) * 1000
    del prior
    print(json.dumps({'phase': 'prior-cache-sealed', 'seed_build_ms': seed_ms, 'seed_validation_and_write_ms': write_ms}),
          flush=True)
    builders = {'reference': lambda: build(gtr, b_texts, b_mappings, BATCH),
                'reuse': lambda: incremental(gtr, work, manifest_hash, b_texts, a_hash, assets_hash)}
    pairs = []
    for order in (('reference', 'reuse'), ('reuse', 'reference')):
        times, values = {}, {}
        for method in order:
            values[method], times[method] = dense['measured'](gtr, builders[method])
            print(json.dumps({'phase': 'later-candidate-build', 'method': method, 'elapsed_ms': times[method]}), flush=True)
        fidelity = compare(gtr, values['reference'], values['reuse'])
        row = {'order': order, 'candidate_build_ms': times, 'work': values['reuse'][2], 'bitwise': fidelity,
               'fractional_wall_savings': (times['reference'] - times['reuse']) / times['reference']}
        if fidelity['changed_vectors'] == 0:
            first = ranks(dense, lexical, gtr, b_banks, b_mappings, queries, values['reference'])
            second = ranks(dense, lexical, gtr, b_banks, b_mappings, queries, values['reuse'])
            row['ordered_rank_rows_checked'] = len(queries)
            row['ordered_rank_differences'] = {arm: sum(a != b for a, b in zip(first[arm], second[arm], strict=True))
                                               for arm in first}
        pairs.append(row)
        del values
        print(json.dumps({'phase': 'later-fidelity', **row}), flush=True)
        if fidelity['changed_vectors'] or any(row['ordered_rank_differences'].values()):
            break
    passed = len(pairs) == 2 and all(
        row['bitwise']['changed_vectors'] == 0 and not any(row['ordered_rank_differences'].values())
        and row['fractional_wall_savings'] >= .20 for row in pairs)
    receipt = {'protocol': lock['protocol'], 'registered_lock_sha256': hash_file(scope / 'lock.json'),
               'seed_build_ms': seed_ms, 'seed_validation_and_write_ms': write_ms, 'compared_pairs': pairs,
               'passes_exact_fidelity_and_speed': passed, 'target_answers_labels_or_evaluation_data_read': False}
    write_json(output, receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('repo', 'previous', 'later', 'assets', 'output'):
        parser.add_argument(arg, type=Path)
    opts = parser.parse_args()
    run(opts.repo, opts.previous, opts.later, opts.assets, opts.output)
