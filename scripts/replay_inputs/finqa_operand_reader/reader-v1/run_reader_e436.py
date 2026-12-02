"""Generate frozen reader continuations from opaque, pinned numeric inputs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import stat
from time import perf_counter

from fingerprint_model_e436 import MODEL, MODEL_ID, REVISION, encode, need, verify_receipt

STUDY = 'kam-finqa-operand-reader-e436-v1'
PROTOCOL = '7dcc84f33cc29698dc0e9fb0b4570c91c4af9b0599dc25fc313d57f519f1cab8'
QUALIFICATION = '620b6576763533e9997b6f8b14ad67259dd7802384627596ad1327b71883b56b'
INPUT = '7bb94831d6d21f146edef62f4eb095b3d8b3f0005ce157acd5dba0ee9a29e14e'
GPU = 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
HEX = re.compile(r'[0-9a-f]{64}\Z')
BATCH_SIZE = 16
VIEWS = 690
MAX_TOKENS = 96
EOS = (128001, 128009)
BUCKETS = (256, 384, 512, 768)
DATA_FILE = 'predictions.private.jsonl'
RECEIPT = 'predictions.safe.json'


def pin(raw):
    return sha256(raw).hexdigest()


def load_inputs(path, expected=INPUT, count=VIEWS):
    info = path.stat(follow_symlinks=False)
    need(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
         and info.st_size < 4_000_000, 'e436-private-input-custody')
    raw = path.read_bytes()
    need(pin(raw) == expected, 'e436-input-digest')
    records = [json.loads(line) for line in raw.splitlines()]
    need(len(records) == count and raw == b''.join(map(encode, records)), 'e436-input-count-or-canonical-wire')
    previous = ''
    for row in records:
        need(type(row) is dict and set(row) == {'id', 'input_ids'}, 'e436-input-record-fields')
        opaque, ids = row['id'], row['input_ids']
        need(type(opaque) is str and HEX.fullmatch(opaque) is not None and opaque > previous,
             'e436-opaque-input-order')
        previous = opaque
        need(type(ids) is list and 2 <= len(ids) <= BUCKETS[-1] and ids[0] == 128000
             and all(type(tok) is int and 0 <= tok < 128256 for tok in ids), 'e436-token-carrier-domain')
    return records


def plan_batches(records):
    panels = {width: [] for width in BUCKETS}
    for row in sorted(records, key=lambda row: (len(row['input_ids']), row['id'])):
        width = next(width for width in BUCKETS if len(row['input_ids']) <= width)
        panels[width].append(row)
    for width, panel in panels.items():
        for first in range(0, len(panel), BATCH_SIZE):
            yield width, panel[first:first + BATCH_SIZE]


def carrier(rows, width):
    ids, masks = [], []
    for row in rows:
        suffix = row['input_ids']
        left = width - len(suffix)
        need(left >= 0, 'e436-bucket-overflow')
        ids.append([EOS[0]] * left + suffix)
        masks.append([0] * left + [1] * len(suffix))
    return ids, masks


def trim_completion(ids):
    need(1 <= len(ids) <= MAX_TOKENS and all(type(tok) is int and tok >= 0 for tok in ids),
         'e436-generation-width')
    for at, tok in enumerate(ids):
        if tok in EOS:
            need(all(value == EOS[0] for value in ids[at + 1:]), 'e436-output-after-eos')
            return ids[:at], at + 1, 'eos'
    need(len(ids) == MAX_TOKENS, 'e436-missing-termination')
    return ids, len(ids), 'length'


def run(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    need(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'e436-one-cuda')
    gpu = torch.cuda.get_device_properties(0)
    need(gpu.name == GPU and str(torch.__version__) == '2.8.0+cu128', 'e436-exact-runtime')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(436013)
    torch.set_num_threads(1)
    records = load_inputs(args.input)
    expected_model = args.model_receipt_sha256
    verify_receipt(args.model_receipt, expected_model)
    stage = Path(__file__).resolve().parent
    need(pin((stage / 'E436_STAGE.sha256').read_bytes()) == args.stage_sha256
         and pin((stage / 'PROSPECTIVE_E436.md').read_bytes()) == PROTOCOL, 'e436-protocol-ancestry')

    model_t0 = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    need(tokenizer.bos_token_id == 128000 and tokenizer.eos_token_id in EOS,
         'e436-tokenizer-special-id')
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                local_files_only=True, attn_implementation='sdpa').cuda().eval()
    model.requires_grad_(False)
    need(model.config.model_type == 'llama' and model.config.vocab_size == 128256,
         'e436-bf16-frozen-llama')
    decode = GenerationConfig(max_new_tokens=MAX_TOKENS, do_sample=False, num_beams=1, pad_token_id=EOS[0],
                              eos_token_id=list(EOS), bos_token_id=128000, use_cache=True,
                              return_dict_in_generate=False)
    torch.cuda.synchronize()
    model_load = perf_counter() - model_t0
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    predictions, widths, stops = [], Counter(), Counter()
    with torch.inference_mode():
        for width, rows in plan_batches(records):
            ids, masks = carrier(rows, width)
            output = model.generate(input_ids=torch.tensor(ids, device='cuda', dtype=torch.long),
                                    attention_mask=torch.tensor(masks, device='cuda', dtype=torch.long),
                                    generation_config=decode)
            width_output = output[:, width:].cpu().tolist()
            for row, generated in zip(rows, width_output, strict=True):
                content, count, reason = trim_completion(generated)
                text = tokenizer.decode(content, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                need(type(text) is str and len(text.encode()) <= 8192, 'e436-completion-text-size')
                predictions.append({'id': row['id'], 'completion': text, 'generated_tokens': count,
                                    'stop_reason': reason})
                stops[reason] += 1
            widths[str(width)] += 1
    torch.cuda.synchronize()
    wall = perf_counter() - start
    predictions.sort(key=lambda item: item['id'])
    need([x['id'] for x in predictions] == [x['id'] for x in records], 'e436-result-exact-roster')
    receipt = {
        'study': STUDY, 'protocol_sha256': PROTOCOL, 'stage_sha256': args.stage_sha256,
        'qualification_sha256': QUALIFICATION, 'input_sha256': INPUT, 'views': VIEWS,
        'batch_size': BATCH_SIZE, 'max_new_tokens': MAX_TOKENS, 'no_owner_key_opened': True,
        'runtime': {'torch': str(torch.__version__), 'transformers': transformers.__version__, 'accelerator': gpu.name,
                    'cuda_runtime': torch.version.cuda, 'device_bytes': gpu.total_memory, 'dtype': 'bfloat16',
                    'tf32_allowed': False, 'backbone': MODEL_ID, 'revision': REVISION,
                    'backbone_receipt_sha256': expected_model, 'attention_backend': 'sdpa'},
        'generation': {'batches_by_width': dict(widths), 'stop_counts': dict(stops), 'eos_token_ids': list(EOS),
                       'do_sample': False, 'model_load_s': model_load, 'timed_generation_wall_s': wall,
                       'generated_tokens': sum(item['generated_tokens'] for item in predictions),
                       'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                       'peak_reserved_bytes': torch.cuda.max_memory_reserved()}}
    raw = b''.join(map(encode, predictions))
    receipt['predictions_sha256'] = pin(raw)
    args.output.mkdir(mode=0o700)
    with (args.output / DATA_FILE).open('xb') as stream:
        stream.write(raw)
    safe = encode(receipt)
    with (args.output / RECEIPT).open('xb') as stream:
        stream.write(safe)
    print(pin(safe))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage-sha256', required=True)
    cli.add_argument('--model-receipt-sha256', required=True)
    for name in ('input', 'model-receipt', 'output'):
        cli.add_argument('--' + name, required=True, type=Path)
    run(cli.parse_args())


if __name__ == '__main__':
    main()
