"""Replace only the E447 initial trie to require a single arithmetic program."""
from copy import copy
from dataclasses import replace

import grammar_e447 as grammar


STUDY = "kam-finqa-forced-single-arithmetic-decoder-e452-v1"
METHOD = "e447_greedy_finite_visible_numeric_menu_without_empty_array_path"
E447_STAGE = "4bb84fe69cd8cc3e0b5597bccff32287159ad37cdfb4f7e6599f05f9ff9f2990"
E447_PROTOCOL = "3752c128c6146cb5d13fc6a82269792b0ec1fee1a630e4e7b3c2b97a2ec8bd0b"
E447_PREFLIGHT = "38bf2484a13a89b8798f0d6ade4a87f0a69e9c5d211e13dc1f146ff3aa9362b8"
E447_RECEIPT = "8c96217c1b178b70cb1dc80958a9a638937fd64fda5b0626e626686a81c21563"
E447_PREDICTIONS = "5c5c516cbd2cee5092eddd72f680b7b560093123927197f65f549d3e7acc367a"
MODEL_RECEIPT = "94da0b0d9549733d577ae5c32eaf89700cd6c22790233ebf45e2746280201843"


def force(original):
    changed = copy(original)
    changed.stages = (grammar.StageTrie(((b'[["', 1),)), *original.stages[1:])
    changed.cache = {}
    return changed


def force_entries(original):
    return [replace(entry,grammar=force(entry.grammar)) for entry in original]
