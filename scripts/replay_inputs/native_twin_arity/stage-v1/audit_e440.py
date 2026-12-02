"""Owner-only post-hoc comparison of fixed strict rankings at matched arity."""
from argparse import ArgumentParser
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys

import numpy as np

from metrics_e440 import Twin, arithmetic, bootstrap, common_weights, statistic, summarize

PROTOCOL = '090d2989c67d2641c419c7085a0ba25a4ffde67e85471af42b5e7f8066309990'
FIN_PIN = '7b095459c6317fd18cda30ecc625caddffe5ce9ef478bace9bbde0f9c2fae92c'
CONTRACT_PIN = '1be49aeb4c2ce42b7d092956bea32b1cddaadccd1c7386ced668f11013906848'
ENCODING_PIN = '515f12d1dfa209e0ae816f7e657edc17ab30e8a3f7740be27565d64bfe9539d1'
FIN_STAGE = 'ae9c677a34b24933210585d82c6f40fc80e9f83450dc7998a22cad1e9c386d82'
CONTRACT_RANK = 'a0cf03dee226445a61e19202be6d93bd37dc7c821f3dbe3f7a0d2fc279cb3e61'
CONTRACT_SELECTION = 'c555ba9cc00fd6cd1c7ae06ef5f38cc98e63aa1ab12049dad4612cf8442b8247'
CONTRACT_STAGE = '5f9222b6fc1d9b78e104a9a6bef89e82ba24663247e6d4f945b84822f72284f7'


def digest_bytes(raw):
    return sha256(raw).hexdigest()


def need(condition, message):
    if not condition:
        raise SystemExit(message)


def bound_file(path, digest):
    file_bytes = path.read_bytes()
    need(digest_bytes(file_bytes) == digest, 'e440-bound-aggregate-digest')
    return json.loads(file_bytes)


def import_grader(path, name):
    sys.path.insert(0, str(path.resolve(strict=True)))
    return importlib.import_module(name)


def load_fin(args):
    grade = import_grader(args.finqa_code, 'grade_e431')
    parent = bound_file(args.finqa_grade, FIN_PIN)
    grade.verify_stage(FIN_STAGE)
    (scores, _, offsets), _ = grade.load_rank(args.finqa_ranks, parent['rank_receipt_sha256'], ENCODING_PIN, FIN_STAGE)
    source = grade.open_e429_safe(args.finqa_owner)
    gold, components, _, pairs, _ = grade.load_targets(args.finqa_owner, source, offsets)
    twins = [Twin(a, b, tuple(gold[a]), tuple(gold[b]), str(components[a]), str(components[a])) for a, b in pairs]
    all_scores = grade.arm_view(scores)
    axes = {'rank16': 'e424_true', 'hybrid': 'supervised_blend', 'cosine': 'frozen_cosine', 'bm25': 'bm25'}
    converted = {k: arithmetic(all_scores[source_name], offsets, twins) for k, source_name in axes.items()}
    prior = parent['cohorts']['full']['twins']['scores']['twin_strict_exclusive']
    for arm, native in axes.items():
        need(converted[arm][:, :, 0].sum(axis=1).tolist() == prior[native]['sums_by_seed'],
             'e440-FinQA-strict-count-replay')
    return twins, converted


def load_contract(args):
    grade = import_grader(args.contract_code, 'grade_e430')
    parent = bound_file(args.contract_ranks / 'owner-e430-test-grade.safe.json', CONTRACT_PIN)
    spec = grade.SOURCE['test']
    owner = args.contract_source / 'test-qualification-v1'
    source = grade.read_doc(owner / 'aggregate.safe.json', spec['aggregate'], 128_000)
    verify = grade.read_doc(args.contract_source / 'test-projection-verifier-v1.safe.json', spec['verifier'], 32_000)
    candidate_count = grade.verify_source(spec, 'test', source, verify)
    rank_root = args.contract_ranks / 'official-test' / 'blind-rank-v1'
    rank = grade.read_doc(rank_root / 'rank.safe.json', CONTRACT_RANK, private=True)
    locked = grade.read_doc(args.contract_ranks / 'selection-v1' / 'selection.safe.json', CONTRACT_SELECTION, private=True)
    grade.verify_release(rank, locked, CONTRACT_STAGE, CONTRACT_SELECTION, spec, source, candidate_count)
    raw_rank = grade.read(rank_root / 'ranking.private.npz', rank['ranking_sha256'], grade.MAX_BINARY, private=True)
    scores, offsets, _ = grade.load_ranks(raw_rank, rank['rows'], rank['candidates'])
    token = grade.read_doc(args.contract_wire / 'token-receipt.safe.json',
                           rank['blind_artifacts']['token_receipt_sha256'], private=True)
    grade.verify_token_receipt(token, spec, source, rank)
    grade.verify_references(grade.read(args.contract_wire / 'tokens.private.npz', token['tokens_sha256'],
                          grade.MAX_BINARY, private=True), token, offsets)
    meta = grade.read_doc(args.contract_wire / 'offsets.owner-private.json', token['owner_offset_geometry_sha256'],
                          48_000_000, private=True)
    row_ids = grade.verify_row_coordinates(meta, spec, source, offsets)
    key = grade.read_doc(owner / 'owner-key.private.json', source['owner_key_sha256'], 8_000_000, private=True)
    verified = grade.verify_key(key, spec, source, row_ids, offsets)
    twins = []
    for i, (record, support) in enumerate(zip(key['rows'], verified, strict=True)):
        template = '|'.join(sorted(str(x['hypothesis_id']) for x in record['gold']))
        twins.append(Twin(2 * i, 2 * i + 1, tuple(support.support_a), tuple(support.support_b), template, record['family']))
    axes = {'rank16': 'true', 'hybrid': 'hybrid', 'cosine': 'frozen_cosine', 'bm25': 'bm25', 'query_blind': 'query_blind'}
    converted = {k: arithmetic(scores[[i for i, arm in enumerate(rank['arms']) if arm['arm'] == native]], offsets, twins)
                 for k, native in axes.items()}
    prior = parent['metrics']['twin']['strict_exclusive_reversal']
    for arm, native in axes.items():
        need(converted[arm][:, :, 0].sum(axis=1).tolist() == prior[native]['row_sums_by_seed'],
             'e440-ContractNLI-strict-count-replay')
    return twins, converted


def run(args):
    here = Path(__file__).resolve().parent
    need(digest_bytes((here / 'PROSPECTIVE_E440.md').read_bytes()) == PROTOCOL, 'e440-preregistration-changed')
    fin_t, fin_scores = load_fin(args)
    con_t, con_scores = load_contract(args)
    common = common_weights(fin_t, con_t)
    need(bool(common), 'e440-common-support-missing')
    fin_delta = fin_scores['rank16'] - fin_scores['hybrid']
    con_delta = con_scores['rank16'] - con_scores['hybrid']
    random = np.random.SeedSequence(440013)
    seeds = iter(np.random.default_rng(seed) for seed in random.spawn(5))
    fin_match = bootstrap(fin_delta, fin_t, common, next(seeds))
    con_match = bootstrap(con_delta, con_t, common, next(seeds))
    fin_main = bootstrap(fin_delta, fin_t, {None: 1}, next(seeds))
    con_main = bootstrap(con_delta, con_t, {None: 1}, next(seeds))
    con_doc = bootstrap(con_delta, con_t, common, next(seeds), cluster_name='document_cluster')
    stratified = {}
    for name, delta, roster in (('FinQA', fin_delta, fin_t), ('ContractNLI', con_delta, con_t)):
        stratified[name] = {}
        for shape in common:
            ids = [i for i, row in enumerate(roster) if row.shape == shape]
            means = (delta[:, ids].mean(axis=(0, 1)) * 100).tolist()
            stratified[name]['x'.join(map(str, shape))] = {'twins': len(ids), 'strict_pp': means[0],
                                                        'mean_directed_pair_pp': means[1]}
    result = {'study': 'kam-native-contrast-arity-e440-v1', 'protocol_sha256': PROTOCOL,
              'original_safe_aggregate_sha256': {'FinQA': FIN_PIN, 'ContractNLI': CONTRACT_PIN},
              'post_hoc_no_refitting_or_cutoff_tuning': True, 'safe_aggregate_only': True,
              'only_original_ranking_support_and_grouping_inputs_opened': True,
              'full': {'FinQA': {**summarize(fin_t, fin_scores), 'rank16_minus_hybrid': statistic(*fin_main[:3])},
                       'ContractNLI': {**summarize(con_t, con_scores), 'rank16_minus_hybrid': statistic(*con_main[:3])}},
              'matched_shape_weights_unscaled': {'x'.join(map(str, shape)): n for shape, n in common.items()},
              'matched_constituent_scores': stratified,
              'matched_rank16_minus_hybrid': {'FinQA': statistic(*fin_match[:3]),
                                                'ContractNLI': statistic(*con_match[:3]),
                                                'ContractNLI_document_sensitivity': statistic(*con_doc[:3])},
              'standardized_ContractNLI_effect_minus_FinQA': statistic(con_match[0] - fin_match[0],
                   con_match[1] - fin_match[1], con_match[2] & fin_match[2])}
    packed = (json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    with args.output.open('xb') as stream:
        stream.write(packed)
    print(digest_bytes(packed))


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('finqa-code', 'finqa-owner', 'finqa-ranks', 'finqa-grade', 'contract-code', 'contract-source',
                 'contract-ranks', 'contract-wire', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())


if __name__ == '__main__':
    main()
