"""Run and grade blind two-record factual lookup on one frozen model."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from time import monotonic

import numpy as np

from canary_e535 import E500, VOCAB, digest, emit, read, require, stage


STUDY = 'kam-e558-two-record-factual-competence-v1'
PACK = '8b7730ec06019d26702712f039ff86a89ce5f33e7ffb2430a53014d6b525bbf3'
PROMPTS = '70be2b726e2093f13d13a233ae785b794813f780ec09e7667315981f59fc79e3'
KEYS = 'f21edab50e7fb038aabd25b8d77c800c15e546eb0ac2c8f9f19247a5d5967282'
GEOMETRY = {'width': 58, 'record_code_indices': [12, 22], 'record_drawer_indices': [16, 26],
            'query_drawer_index': 39, 'menu_code_indices': [45, 47], 'readout_index': 57}


def packets(file, pin, size):
    data = read(file, pin, size)
    require(len(data) == size, 'e558-exact-packet-bytes')
    rows = [json.loads(line) for line in data.splitlines()]
    require(len(rows) == 128 and len({row['family'] for row in rows}) == 64, 'e558-exact-factual-roster')
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    for a, b in pairs:
        require(a['panel'] == b['panel'] == 'factual' and a['family'] == b['family'] and
                (a['world'], b['world']) == (0, 1), 'e558-exact-factual-worlds')
    return pairs


def verified_source(args):
    stage(Path(__file__).resolve().parent, 'E558_STAGE.sha256', args.stage_sha256)
    pack = json.loads(read(args.pack, PACK, 8192))
    require(pack['geometry'] == GEOMETRY and pack['generated_only'] is True and pack['held_generated'] is False and
            pack['model_executed'] is False and pack['synthetic_families'] == 64 and
            pack['families_per_balance_cell'] == 8 and pack['label_shuffle_families_reoriented'] == 32,
            'e558-independent-source-qualification')
    factual = pack['panels']['factual']
    require(factual['prompts.owner.jsonl'] == {'bytes': 116462, 'rows': 128, 'sha256': PROMPTS} and
            factual['keys.owner.jsonl'] == {'bytes': 30156, 'rows': 128, 'sha256': KEYS}, 'e558-exact-factual-custody')
    pairs = packets(args.prompts, PROMPTS, 116462)
    sources = GEOMETRY['record_code_indices']
    menu = GEOMETRY['menu_code_indices']
    tokens, families = [], []
    for first, second in pairs:
        a, b = first['tokens'], second['tokens']
        for row, ids in zip((first, second), (a, b), strict=True):
            require(all(row[key] == value for key, value in GEOMETRY.items()) and len(ids) == GEOMETRY['width'] and
                    ids[0] == 128000 and all(type(i) is int and 0 <= i < VOCAB for i in ids), 'e558-original-token-shape')
        require([i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y] == sources and
                [a[i] for i in sources] == [b[i] for i in reversed(sources)] and
                {a[i] for i in sources} == {a[i] for i in menu} and Counter(a) == Counter(b), 'e558-exact-code-assignment-swap')
        tokens.append((a, b))
        families.append(first['family'])
    return families, np.asarray(tokens, dtype=np.int64)


def scoring(args, token_rows):
    import torch
    import custody_e500 as old

    started = monotonic()
    old.local_stage(E500)
    ancestor = old.ancestor(args.parent)
    runtime = ancestor['legacy_runner'].runtime(torch, args.model, ancestor['cfg'], ancestor['base'])
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    model, _ = load_registered_model(args.model)
    identity = model_identity(args.model)
    require(model.dtype == torch.bfloat16 and not model.training and model.config._attn_implementation == 'sdpa' and
            model.config.vocab_size == VOCAB and not any(p.requires_grad for p in model.parameters()) and
            not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()), 'e558-stock-unedited-checkpoint')
    width = GEOMETRY['width']
    logits = np.empty((64, 2, VOCAB), dtype=np.float32)
    mask = torch.ones((8, width), dtype=torch.long, device='cuda')
    position = torch.arange(width, device='cuda').broadcast_to((8, width)).contiguous()
    with torch.inference_mode(), mixed_precision():
        for start in range(0, 64, 8):
            for world in range(2):
                ids = torch.as_tensor(token_rows[start:start + 8, world].copy(), device='cuda')
                state = model.model(input_ids=ids, attention_mask=mask, position_ids=position, use_cache=False).last_hidden_state
                last = model.lm_head(state[:, -1, :].contiguous())
                require(last.dtype == torch.bfloat16 and tuple(last.shape) == (8, VOCAB), 'e558-exact-stock-logit-abi')
                logits[start:start + 8, world] = last.cpu().float().numpy()
    require(np.isfinite(logits).all() and monotonic() - started < 650, 'e558-bounded-finite-logits')
    args.output.mkdir(mode=0o700)
    raw = args.output / 'factual-logits.private.npy'
    with raw.open('xb') as fp:
        np.save(fp, logits, allow_pickle=False)
    receipt = {'study': STUDY, 'stage_sha256': args.stage_sha256, 'pack_sha256': PACK, 'prompts_sha256': PROMPTS,
               'status': 'complete', 'model_identifier': identity[0], 'model_revision': identity[1], 'runtime': runtime,
               'dtype': 'float32 storage of BF16', 'shape': [64, 2, VOCAB], 'batches': 16, 'batch_size': 8,
               'logits_sha256': digest(raw), 'logits_bytes': raw.stat().st_size, 'width': width,
               'unedited_no_hooks': True, 'keys_wrong_drawer_held_or_native_opened': False}
    print(emit(args.output / 'score-seal.safe.json', receipt))


def values(v, true, other):
    row = v.astype(np.float64)
    require(np.isfinite(row).all(), 'e558-finite-vocabulary')
    margin = float(row[true] - row[other])
    maximum = float(row.max())
    total = maximum + float(np.log(np.exp(row - maximum).sum()))
    code_sum = float(np.logaddexp(row[true], row[other]))
    return margin, int(np.argmax(row)) == true, total - row[true], code_sum - row[true], float(np.exp(code_sum - total))


def decision(scores, keys):
    families = []
    cells = Counter()
    flipped = Counter()
    for idx, (a, b) in enumerate(keys):
        cell = tuple(a['cell'])
        require(len(cell) == 3 and set(cell) <= {0, 1} and cell == tuple(b['cell']), 'e558-matched-balance-cell')
        true = (a['true_token_id'], b['true_token_id'])
        require(all(type(token) is int and 0 <= token < scores.shape[-1] for token in true) and true[0] != true[1] and
                [a['other_token_id'], b['other_token_id']] == list(reversed(true)) and
                a['candidate_ids_ascending'] == b['candidate_ids_ascending'] == sorted(true), 'e558-exact-complementary-labels')
        shuffled = (a['shuffled_true_token_id'], b['shuffled_true_token_id'])
        require(shuffled in (true, true[::-1]), 'e558-exact-shuffled-orientation')
        cells[cell] += 1
        flipped[cell] += shuffled != true
        outcomes = [values(scores[idx, w], true[w], true[1 - w]) for w in range(2)]
        families.append((cell, shuffled != true, outcomes))
    require(len(keys) == 64 and len(cells) == 8 and all(cells[c] == 8 and flipped[c] == 4 for c in cells),
            'e558-complete-orthogonal-source-audit')
    correct = sum(all(x[0] > 0 for x in sides) for _, _, sides in families)
    shuffle = sum(all((-1 if flip else 1) * x[0] > 0 for x in sides) for _, flip, sides in families)
    reports = []
    for world in range(2):
        rows = [sides[world] for _, _, sides in families]
        reports.append({'strict_two_code_count': sum(v[0] > 0 for v in rows), 'two_code_ties': sum(v[0] == 0 for v in rows),
                        'mean_margin_logits': mean(v[0] for v in rows), 'unrestricted_exact': sum(v[1] for v in rows),
                        'mean_full_nll': mean(v[2] for v in rows), 'mean_conditional_two_code_nll': mean(v[3] for v in rows),
                        'mean_two_code_roster_mass': mean(v[4] for v in rows)})
    by_cell = {''.join(map(str, cell)): sum(c == cell and all(x[0] > 0 for x in sides) for c, _, sides in families)
               for cell in sorted(cells)}
    return {'families': 64, 'primary_two_world_strict': correct, 'competence_floor': 48, 'pass': correct >= 48,
            'factual_cell_correct_of_eight': by_cell, 'shuffled_truth_both': shuffle, 'worlds': reports,
            'minimum_paired_margin_mean': mean(min(x[0] for x in sides) for _, _, sides in families),
            'unrestricted_both_exact': sum(all(x[1] for x in sides) for _, _, sides in families)}


def grade(args, families, tokens):
    seal = json.loads(read(args.scores / 'score-seal.safe.json', args.score_seal_sha256, 8192))
    require(seal['study'] == STUDY and seal['stage_sha256'] == args.stage_sha256 and seal['status'] == 'complete' and
            seal['shape'] == [64, 2, VOCAB] and seal['prompts_sha256'] == PROMPTS and seal['pack_sha256'] == PACK and
            seal['unedited_no_hooks'] is True and seal['keys_wrong_drawer_held_or_native_opened'] is False, 'e558-blind-score-seal')
    raw = args.scores / 'factual-logits.private.npy'
    require(raw.resolve() == raw and raw.stat().st_size == seal['logits_bytes'] and
            raw.stat().st_size <= 64 * 2 * VOCAB * 4 + 4096 and digest(raw) == seal['logits_sha256'], 'e558-exact-protected-logits')
    scores = np.load(raw, mmap_mode='r', allow_pickle=False)
    require(scores.shape == (64, 2, VOCAB) and scores.dtype == np.float32, 'e558-exact-score-storage')
    keys = packets(args.keys, KEYS, 30156)
    require([pair[0]['family'] for pair in keys] == families, 'e558-exact-factual-join')
    for family_rows, key_rows in zip(tokens, keys, strict=True):
        for row, key in zip(family_rows, key_rows, strict=True):
            drawable = row[GEOMETRY['record_drawer_indices']]
            chosen = np.flatnonzero(drawable == row[GEOMETRY['query_drawer_index']])
            require(len(chosen) == 1 and sorted(map(int, row[GEOMETRY['menu_code_indices']])) == key['candidate_ids_ascending'] and
                    row[GEOMETRY['record_code_indices'][int(chosen[0])]] == key['true_token_id'], 'e558-exact-drawer-key-check')
    receipt = {'study': STUDY, 'stage_sha256': args.stage_sha256, 'score_seal_sha256': args.score_seal_sha256,
               'activation_donor_wrong_drawer_held_or_native_ran': False, 'decision': decision(scores, keys)}
    print(emit(args.output, receipt))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('score', 'grade'))
    for name in ('pack', 'prompts', 'output', 'model', 'parent', 'keys', 'scores'):
        parser.add_argument('--' + name, type=Path, required=name in ('pack', 'prompts', 'output'))
    parser.add_argument('--stage-sha256', required=True)
    parser.add_argument('--score-seal-sha256')
    args = parser.parse_args()
    families, tokens = verified_source(args)
    if args.phase == 'score':
        require(args.parent is not None and args.model is not None and all(v is None for v in
                (args.keys, args.scores, args.score_seal_sha256)), 'e558-inference-isolation')
        scoring(args, tokens)
    else:
        require(args.parent is args.model is None and all(v is not None for v in
                (args.keys, args.scores, args.score_seal_sha256)), 'e558-grade-isolation')
        grade(args, families, tokens)


if __name__ == '__main__':
    main()
