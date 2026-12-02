"""Verify the frozen UF Llama 3 bundle without reserving a GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
import stat

MODEL = Path('/data/ai/models/nlp/llama/models_llama3/Meta-Llama-3-8B-Instruct-hf')
MODEL_ID = 'meta-llama/Meta-Llama-3-8B-Instruct'
REVISION = 'uf-hpg-2024-04-19'
PINS = {
    'config.json': '2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441',
    'tokenizer.json': 'c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78',
    'tokenizer_config.json': 'f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94',
    'model.safetensors.index.json': '146776fce3f6db1103aa6f249e65ee5544c5923ce6f971b092eee79aa6e5d37b',
    'model-00001-of-00004.safetensors': 'd8cf9c4d0dd972e1a2131bfe656235ee98221679711a3beef6d46dadf0f20b5c',
    'model-00002-of-00004.safetensors': '8d4782b4a69ef03845159ce1a15e272aadaaf134dc138d68f616098e8531729c',
    'model-00003-of-00004.safetensors': '3acdd690e65c24f42a24581b8467af98bd3ca357444580f8012aacd2bd607921',
    'model-00004-of-00004.safetensors': '67e9ad31c8c32abf3a55ee7fc7217b3ecb35fd3c74d98a5bd233e0e4d6964f46',
}


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def need(predicate, code):
    if not predicate:
        raise SystemExit(code)


def metadata(path):
    current = path.stat(follow_symlinks=False)
    need(stat.S_ISREG(current.st_mode), 'e436-model-file-not-regular')
    return {'bytes': current.st_size, 'mtime_ns': current.st_mtime_ns}


def verified_component(name):
    path = MODEL / name
    before = metadata(path)
    with path.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    need(digest == PINS[name] and before == metadata(path), 'e436-model-file-changed-or-digest-mismatch')
    return name, {'sha256': digest, **before}


def verify_receipt(path, expected):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == expected, 'e436-model-receipt-digest')
    receipt = json.loads(raw)
    need(set(receipt) == {'model', 'revision', 'files', 'generated_from_full_file_hashes'}
         and receipt['model'] == MODEL_ID and receipt['revision'] == REVISION
         and receipt['generated_from_full_file_hashes'] is True and set(receipt['files']) == set(PINS),
         'e436-model-receipt-roster')
    for name, digest in PINS.items():
        installed = MODEL / name
        need(receipt['files'][name] == {'sha256': digest, **metadata(installed)}, 'e436-model-file-metadata-mismatch')
        if not name.endswith('.safetensors'):
            verified_component(name)
    return receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(verified_component, PINS))
    raw = encode({'model': MODEL_ID, 'revision': REVISION, 'files': files, 'generated_from_full_file_hashes': True})
    with args.output.open('xb') as stream:
        stream.write(raw)
    print(sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
