"""Compile validated PIQA prompts into answer-key-free native inference views."""
from argparse import ArgumentParser
from hashlib import sha256
import importlib
from importlib.metadata import version
from pathlib import Path
import sys

from common_e346 import (CONTINUATION, MODES, PROTOCOL, ROWS, SOURCE_RECEIPT, STUDY,
                         auth_blind, auth_receipt, census, decode, digest, encode, require, source_root)
from source_e346 import panel, seal


INSTRUCTION = 'Choose the more practical solution. Reply with the single letter A or B.'
AUTHORIZATION = 'owner-local-render-author-validation-only'


def tokenizer_encoding(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    require(type(ids) is list and 0 < len(ids) < 4096 and
            tokenizer.decode(ids, clean_up_tokenization_spaces=False, skip_special_tokens=False) == text and
            not set(ids).intersection(tokenizer.all_special_ids), 'original_tokenizer_roundtrip_or_special_token_failed')
    return ids


def letter_prompt(goal, options):
    first, second = options
    return f'{INSTRUCTION}\n\nGoal:\n{goal}\n\nA. {first}\nB. {second}\n\nAnswer:'


def render(rows, tokenizer):
    output, letter_ids = [], None
    exact_render = sha256()
    for source in rows:
        i = source['ordinal']
        goal = source['goal']
        options = (source['sol1'], source['sol2'])
        for mode in MODES:
            if mode in CONTINUATION:
                prefix = f'Question: {goal}\nAnswer:' if mode == 'full' else 'Answer:'
                p = tokenizer_encoding(tokenizer, prefix)
                for choice, solution in enumerate(options):
                    rendered = prefix + ' ' + solution
                    ids = tokenizer_encoding(tokenizer, rendered)
                    require(ids[:len(p)] == p and len(ids) > len(p), 'candidate_prefix_tokenization_changed')
                    exact_render.update(encode([i, mode, choice, rendered]))
                    output.append({'ordinal': i, 'mode': mode, 'solution': choice, 'tokens': ids,
                                   'prefix': len(p), 'chars': len(solution)})
            else:
                displayed = options if mode == 'letter-native' else options[::-1]
                rendered = letter_prompt(goal, displayed)
                # Independent block join checks the authored delimiters before tokenization.
                joined = '\n\n'.join((INSTRUCTION, '\n'.join(('Goal:', goal)),
                                      '\n'.join(('A. ' + displayed[0], 'B. ' + displayed[1])), 'Answer:'))
                require(rendered == joined, 'letter_role_rendering_changed')
                ids = tokenizer_encoding(tokenizer, rendered)
                pair = []
                for continuation in (' A', ' B'):
                    longer = tokenizer_encoding(tokenizer, rendered + continuation)
                    require(longer[:-1] == ids and len(longer) == len(ids) + 1 and
                            tokenizer.decode([longer[-1]], clean_up_tokenization_spaces=False) == continuation,
                            'letter_is_not_a_stable_single_token_continuation')
                    pair.append(longer[-1])
                require(pair[0] != pair[1] and (letter_ids is None or pair == letter_ids), 'established_letter_ids_drift')
                letter_ids = pair
                exact_render.update(encode([i, mode, -1, rendered]))
                output.append({'ordinal': i, 'mode': mode, 'solution': -1, 'tokens': ids,
                               'prefix': None, 'chars': None})
    return output, letter_ids, exact_render.hexdigest()


def run(source, token_root, e334, output):
    base = source_root(e334)
    sys.path.insert(0, str(base))
    model = importlib.import_module('common_e334')
    require(Path(model.__file__).resolve().parent == base, 'E334_support_module_shadowed')
    model.verify_tokenizer(token_root)
    require(version('tokenizers') == '0.22.2' and version('transformers') == '5.14.0',
            'unexpected_registered_tokenizer_versions')
    from transformers import AutoTokenizer

    public = model.private_read(source / 'source.safe.json', 8000, SOURCE_RECEIPT)
    qualified = decode(public)
    require(qualified['status'] == 'author_validation_prompts_qualified' and qualified['validation_rows'] == ROWS and
            qualified['validation_key_reads'] == qualified['training_objects'] == qualified['test_objects'] == 0,
            'source_qualification_or_custody_changed')
    raw = model.private_read(source / 'validation-prompts.owner.jsonl', 520000, qualified['prompt_blob_sha256'])
    rows = panel(raw, ROWS)
    require(digest(encode(rows)) == qualified['official_order_projection_sha256'], 'source_order_binding_changed')
    tok = AutoTokenizer.from_pretrained(token_root, local_files_only=True)
    wire, cand, render_pin = render(rows, tok)
    serialized = encode(wire)
    receipt = {'study': STUDY, 'protocol_sha256': PROTOCOL, 'source_receipt_sha256': SOURCE_RECEIPT,
               'native_rows': len(rows), 'scoring_rows': len(wire), 'physical_geometry': census(wire),
               'blind_wire_sha256': digest(serialized), 'tokenizer_files': model.TOKENIZER_FILES,
               'letter_token_ids': cand, 'render_check_sha256': render_pin}
    auth_blind(wire, auth_receipt(receipt, model), tok)
    output.mkdir(mode=0o700)
    require(seal(output / 'blind-wire.json', serialized) == receipt['blind_wire_sha256'], 'native_wire_seal_changed')
    return seal(output / 'reader-receipt.json', encode(receipt))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('source','tokenizer','e334','output'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--authorization', required=True)
    args = cli.parse_args()
    if args.authorization != AUTHORIZATION:
        raise SystemExit('This command requires approval for the exact label-free PIQA development view.')
    try:
        print(run(args.source, args.tokenizer, args.e334, args.output))
    except (ValueError, OSError, TypeError, KeyError, RuntimeError):
        raise SystemExit('PIQA reader provision stopped at a source, tokenizer or custody check.') from None
