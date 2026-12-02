"""Compare the same finite rounding diagnostic on two authenticated development corpora."""

from argparse import ArgumentParser
from gc import collect
from hashlib import sha256
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import os

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import fit_common as tiny
from held_release import fit_release, precheck
from run_generated_timing import import_history
from custody_e249 import read_json, readiness, release_gate
from fisher_core import need
from probe_e257 import load
from probe_e262 import fixed_geometry
from probe_e269 import design, fixed_seed_means, generated_probe, signed_decisions
from rounding_e269 import factorial_panel
from run_e249 import batch_move, hash_path, import_model, param_pin, peak, runtime, score, write


STUDY = 'kam-e277-downstream-rounding-cross-corpus-v1'
E269_LOCK = 'e662fe53f8be724c27b8225c989f2538c165ad9460baea500dcd5b197e8c4f9c'
E269_RESULT = '25182bf5d8d12f9e6e915021476f843b9d16050b382480cd7925a156486d6b28'
WIKI_SEEDS = (243071, 243079, 243093)
TINY_SEEDS = (229071, 229079, 229093)
TINY_SOURCE = '0eab1c6e8bfc966b6fd4c8c48f8c7a2844793e7137571395c56510d67986aa18'
TINY_TIMING = '85d91e296966ab2355f18875d3fc1818beb2d95bdd715ad35e0a0cacbac4c3ce'
TINY_FIT_LOCK = '5ee6ad90121cfa3628c598cfd69a916fedc361078abfb3819375db4301b3ae7a'
TINY_RELEASE = '2c6cf921fb555c91c99513d24b6f4e6848bdb69603fd719123a50bc892525bb9'
MAX_ALLOCATOR = 8 << 30


def choose_indices(length, corpus):
    return sorted(range(length), key=lambda i: sha256(f'{STUDY}/{corpus}/{i}'.encode()).hexdigest())[:16]


def eligible_wiki(args, source, cfg, pins):
    release = release_gate(args.fit_release, args.fit_release_sha256, source, cfg, pins)
    records = []
    for rec in release['ordered_arms']:
        if rec['arm'] != 'key-all':
            continue
        age = rec['equal_data_final']
        path = args.fit_root/f"seed-{rec['seed']}"/'key-all'/f"checkpoint-data-{age['steps']}.pt"
        need(age['steps'] == 4883 and hash_path(path) == age['checkpoint']['sha256'], 'wrong WikiText fixed-age checkpoint')
        records.append((rec, age, path))
    need(tuple(r[0]['seed'] for r in records) == WIKI_SEEDS, 'wrong WikiText replica order')
    return records


def eligible_tiny(args):
    base = args.tiny_base
    fit, cfg, source, pins = precheck(SimpleNamespace(
        source_receipt=base/'qualified-source/source-qualification.json', source_sha=TINY_SOURCE,
        timing_receipt=base/'generated-timing/generated-timing-admission.json', timing_sha=TINY_TIMING,
        fit_lock=TINY_FIT_LOCK,
    ))
    release = fit_release(base/'native-fit-v1/fit-release.json', TINY_RELEASE, pins, source, cfg, fit)
    rows = []
    for rec in release['ordered_cells']:
        if rec['cell'] != 'key':
            continue
        path = base/'native-fit-v1/fits'/f"seed-{rec['seed']}"/'key'/f"checkpoint-{cfg['fit_steps']}.pt"
        need(hash_path(path) == rec['final_checkpoint_sha256'], 'wrong TinyStories key-only checkpoint')
        rows.append((rec,path))
    need(cfg['fit_steps'] == 4883 and cfg['batch'] == 16 and cfg['story_window_bytes'] == 129
         and cfg['stories_per_panel'] == 256 and tuple(r[0]['seed'] for r in rows) == TINY_SEEDS, 'wrong TinyStories fixed shape')
    return cfg, source, rows


def key_scope(net):
    return len(net.blocks) == 3 and all(b.attn.shape_key and not b.attn.shape_query for b in net.blocks)


def full_wiki_replay(net, rows, cfg, rec):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        actual = score(net, rows, cfg['batch'])
    known = rec['equal_data_final']['development']
    need(actual == known, 'full original WikiText development aggregate changed')


def full_tiny_replay(net, rows, cfg, rec):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        actual = tiny.metric(*tiny.score(net, rows, 'cuda', cfg['batch']), cfg['story_window_bytes'] - 1)
    known = rec['development_curve'][-1]
    need(all(known[k] == v for k,v in actual.items()), 'full original TinyStories development aggregate changed')


def measured(net, panels, inherited, original, protocol):
    need(key_scope(net), 'all three key maps and all identity query maps required')
    net.eval()
    before = param_pin(net)
    x, y, pos, noise = panels
    out = factorial_panel(net, x, y, pos, noise, original, inherited, protocol)
    allocator = peak()
    need(before == param_pin(net) and max(allocator.values()) <= MAX_ALLOCATOR, 'checkpoint or resource scope changed')
    return out, allocator


def panel(rows, cfg, original, inherited, corpus):
    selected = rows[choose_indices(len(rows), corpus)]
    x,y = batch_move(selected)
    p,g = fixed_geometry(x,cfg,original,inherited)
    return x,y,p,g


def summarize(rows, template, seeds):
    protocol = {**template,'seeds':list(seeds)}
    return {'by_seed':rows,'central_recovery_decisions':signed_decisions(rows,protocol),
            'fixed_seed_means':fixed_seed_means(rows,protocol)}


def main(args):
    start = monotonic()
    protocol, inherited, original, _ = design(E269_LOCK)
    earlier = read_json(args.e269_aggregate, E269_RESULT)
    need(earlier['status'] == 'completed-development-only'
         and earlier['central_recovery_decisions']['final_logits']['by_direction']['shape']['at_least_two_same_signed_seeds_passed'],
         'E269 directional release missing')
    cfg, _, source, pins = readiness(args)
    rt = runtime(cfg)
    need(rt == earlier['runtime'] and cfg['batch'] == 16 and cfg['development_windows'] == 256, 'wrong arithmetic runtime')
    tiny_cfg, tiny_source, tiny_roster = eligible_tiny(args)
    wiki_roster = eligible_wiki(args, source, cfg, pins)
    wiki_legacy = import_model(args.history, args.history_manifest, cfg)
    tiny_legacy = import_history(args.history, args.history_manifest.parent, tiny_cfg)
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    first, load_time = load(wiki_legacy, cfg, *wiki_roster[0])
    need(key_scope(first), 'wrong generated all-layer condition')
    generated = generated_probe(first, cfg, protocol, original, inherited)
    estimate = 2 * 6 * (2 * max(generated['generated_panel_wall_seconds']) + load_time) + (monotonic()-start) + 55
    passed = estimate < 500 and max(peak().values()) <= MAX_ALLOCATOR
    reader_gate = write(args.out/'generated-admission.json',{'study':STUDY,'passed':passed,
                   'checks':generated,'projected_seconds':estimate,'development_opened':False})
    need(passed, 'generated arithmetic or physical budget failed')
    del first
    collect()
    torch.cuda.empty_cache()

    need(args.development_file.name == 'development-windows.u8' and not args.development_file.is_symlink(),
         'wrong WikiText development location')
    raw = args.development_file.read_bytes()
    need(len(raw) == 256*129 and sha256(raw).hexdigest() == source['development_window_bytes_sha256'], 'WikiText development bytes changed')
    wiki_dev = np.frombuffer(raw,dtype=np.uint8).reshape(256,129)
    tiny_dev = tiny_source['fresh_role_counts_and_commits']['development']
    tiny_rows = tiny.panel(args.tiny_base/'qualified-source/fit-only-private/development.npy',
                          tiny_dev['private_numpy_file_sha256'],tiny_dev['ordered_uint8_rows_sha256'],256)
    wk_panel = panel(wiki_dev,cfg,original,inherited,'wikitext')
    ts_panel = panel(tiny_rows,cfg,original,inherited,'tinystories')
    wk, ts = [], []
    for rec,age,path in wiki_roster:
        need(monotonic()-start < 540, 'application wall cap crossed')
        torch.cuda.reset_peak_memory_stats()
        model,_ = load(wiki_legacy,cfg,rec,age,path)
        full_wiki_replay(model,wiki_dev,cfg,rec)
        result,memory = measured(model,wk_panel,inherited,original,protocol)
        wk.append({'seed':rec['seed'],'checkpoint_sha256':hash_path(path),'diagnostic':result,'peak':memory,
                   'full_baseline_exact':True,'parameters_unchanged':True})
        del model
        collect()
        torch.cuda.empty_cache()
    for rec,path in tiny_roster:
        need(monotonic()-start < 540, 'application wall cap crossed')
        seed = rec['seed']
        torch.cuda.reset_peak_memory_stats()
        model,opt,init = tiny.make_model(tiny_legacy,tiny_cfg,'key',seed)
        need(init == rec['initial_tensor_sha256'], 'TinyStories initialization changed')
        tiny.load_snapshot(path,model,opt,seed,'key',4883,rec['pins'],rec['final_prefix_sha256'],rec['final_checkpoint_sha256'],'cuda')
        del opt
        full_tiny_replay(model,tiny_rows,tiny_cfg,rec)
        result,memory = measured(model,ts_panel,inherited,original,protocol)
        ts.append({'seed':seed,'checkpoint_sha256':hash_path(path),'diagnostic':result,'peak':memory,
                   'full_baseline_exact':True,'parameters_unchanged':True})
        del model
        collect()
        torch.cuda.empty_cache()
    compared = {'wikitext':summarize(wk,protocol,WIKI_SEEDS),'tinystories':summarize(ts,protocol,TINY_SEEDS)}
    replicated = all(row['central_recovery_decisions']['final_logits']['by_direction']['shape']['at_least_two_same_signed_seeds_passed']
                     for row in compared.values())
    need(monotonic()-start <= 540, 'application wall cap crossed')
    write(args.out/'aggregate.json',{'study':STUDY,'status':'completed-development-only','runtime':rt,
          'both_corpora_all_layer_key_shapes':True,'e269_reference_sha256':E269_RESULT,
          'wiki_source_sha256':args.source_sha256,'tiny_source_sha256':TINY_SOURCE,'tiny_fit_release_sha256':TINY_RELEASE,
          'wiki_fit_release_sha256':args.fit_release_sha256,'generated_admission_sha256':reader_gate,
          'development_windows_per_corpus':16,'query_sites':16,'fits_by_corpus':compared,
          'final_logits_shape_direction_transfers_passed':replicated,'held_training_payload_opened':False,
          'content_logits_tangents_or_per_example_result_exported':False,'application_seconds':monotonic()-start})


if __name__ == '__main__':
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for k in ('fit-release','fit-root','generated-receipt','source-receipt','history','history-manifest','development-file',
              'out','tiny-base','e269-aggregate'):
        parser.add_argument('--'+k,type=Path,required=True)
    for k in ('config-sha256','source-sha256','generated-sha256','fit-release-sha256'):
        parser.add_argument('--'+k,required=True)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700)
    try:
        main(args)
    except (RuntimeError,ValueError,KeyError,TypeError,OSError,NotImplementedError) as failure:
        write(args.out/'stop.json',{'study':STUDY,'status':'stopped','type':type(failure).__name__,
              'reason':str(failure)[:400],'private_values_written':False})
        raise
