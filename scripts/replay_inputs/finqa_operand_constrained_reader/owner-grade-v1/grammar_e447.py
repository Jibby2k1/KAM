"""Finite byte grammar and label-blind visible numeric vocabulary on the exact E434 carrier."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import shape_e447 as source


STUDY = "kam-finqa-finite-arithmetic-decoder-e447-v1"
PARENT_RENDERER = "59c3ddead43ddec63f8f016819f4debafffa066fbb89b9b4a930f04fa6c9916f"
TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
CONFIG_PIN = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
INTRO = (
    'Use the three evidence slots to answer the question. Return only a JSON array of operations. '
    'An operation is ["name","left","right"]. Allowed names are add, subtract, multiply, divide, '
    'exp, greater, table_max, table_min, table_sum, table_average. Use copied numeric text, constants '
    'such as const_1 and const_100, or #0, #1 for earlier operation results. For a table operation, '
    'copy the exact visible row label as left and use none as right. Return [] if the evidence is '
    'insufficient. Example: [["subtract","30","20"],["divide","#0","20"],["multiply","#1","const_100"]].'
)
USER = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
ASSISTANT = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
OPS = ("add", "subtract", "multiply", "divide")
CONSTANTS = ("const_m1", "const_0", "const_1", "const_2", "const_10", "const_12", "const_100", "const_365",
             "const_1000", "const_1000000")
ASCII_DIGITS = frozenset("0123456789")
SIGN = frozenset("+-−")
CURRENCY = frozenset("$€£¥")
PRECEDING_FORBIDDEN = ".,%+-−–—﹣"
EOS = 128009
PAD = 128001
CAP = 128
STOCK_SPECIAL = [128000,128006,128007,128009,128006,128007]
NUMBER_TEXT = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
ATOM = re.compile(rf"(?<![\w{re.escape(PRECEDING_FORBIDDEN)}])(?:[+\-−]?(?:[$€£¥] ?)?|[$€£¥] ?[+\-−])"
                  rf"{NUMBER_TEXT}%?(?![\w%]|[.,][0-9])")
ATOM_CANONICAL = re.compile(r"-?[0-9]+(?:\.[0-9]+)?%?\Z")
ALPHABET = frozenset(b''.join(x.encode("ascii") for x in (*OPS, *CONSTANTS)) + b'0123456789-%.[]",')
END = (-1, 0)
START = (0, 0)
need = source.need


def byte_alphabet():
    # The frozen ByteLevel BPE represents visible bytes by matching code points and remaps the rest.
    kept = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = [i for i in range(256) if i not in kept]
    return {chr(i): i for i in kept} | {chr(256 + j): i for j,i in enumerate(extra)}


def pinned_bytes(path, expected, maximum):
    need(path.is_absolute() and path.resolve() == path and path.is_file() and not path.is_symlink()
         and path.stat().st_size <= maximum, "e447-grammar-tokenizer-custody")
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == expected, "e447-grammar-tokenizer-pin")
    return raw


class Vocabulary:
    def __init__(self, tokenizer, configuration):
        raw = pinned_bytes(tokenizer, TOKENIZER_PIN, 12 * 1024**2)
        pinned_bytes(configuration, CONFIG_PIN, 80_000)
        document = json.loads(raw)
        model = document["model"]
        need(document["normalizer"] is None and document["decoder"]["type"] == "ByteLevel"
             and document["pre_tokenizer"]["type"] == "Sequence"
             and document["pre_tokenizer"]["pretokenizers"][-1]["type"] == "ByteLevel"
             and model["type"] == "BPE" and len(model["vocab"]) == 128000
             and set(model["vocab"].values()) == set(range(128000)), "e447-exact-byte-bpe-abi")
        alphabet = byte_alphabet()
        self.old_bytes = [b""] * 128256
        for piece, index in model["vocab"].items():
            self.old_bytes[index] = bytes(alphabet[letter] for letter in piece)
        added = document["added_tokens"]
        need(len(added) == 256 and {x["id"] for x in added} == set(range(128000, 128256))
             and all(x["special"] is True for x in added), "e447-exact-special-token-roster")
        for row in added:
            self.old_bytes[row["id"]] = row["content"].encode("utf-8")
        need([self.old_bytes[x] for x in STOCK_SPECIAL] == [b"<|begin_of_text|>", b"<|start_header_id|>",
             b"<|end_header_id|>", b"<|eot_id|>", b"<|start_header_id|>", b"<|end_header_id|>"]
             and self.old_bytes[PAD] == b"<|end_of_text|>", "e447-exact-template-special-identity")
        self.tokens = TokenTrie({i: s for i,s in enumerate(self.old_bytes[:128000]) if set(s) <= ALPHABET})
        self.single = {self.old_bytes[i][0]: i for i in self.tokens.pieces if len(self.old_bytes[i]) == 1}
        need(set(self.single) == ALPHABET, "e447-grammar-all-ascii-single-byte-tokens")

    def decode(self, tokens):
        return b"".join(self.old_bytes[token] for token in tokens).decode("utf-8")


def quoted(text):
    serialized = json.dumps(text, ensure_ascii=False)
    return "".join(f"\\u{ord(c):04x}" if c in "\u0085\u2028\u2029" else c for c in serialized)


def render_payloads(payloads):
    fields = [f"Evidence slot {j}\n" for j in (1,2,3)] + ["Question\n"]
    items = [name + quoted(value) for name,value in zip(fields,payloads,strict=True)]
    return USER + INTRO + "\n\n" + "\n\n".join(items) + ASSISTANT


def payload_groups(raw):
    prefix = USER + INTRO + "\n\n"
    need(raw.startswith(prefix), "e447-exact-original-prompt-prefix")
    at, result = len(prefix), []
    for field in ["Evidence slot 1", "Evidence slot 2", "Evidence slot 3", "Question"]:
        marker = field + "\n"
        need(raw.startswith(marker, at), "e447-ordered-original-prompt-groups")
        value, at = json.JSONDecoder().raw_decode(raw, at + len(marker))
        need(type(value) is str and value.strip() and "<|" not in value and "|>" not in value,
             "e447-original-quoted-payload")
        result.append(value)
        suffix = ASSISTANT if field == "Question" else "\n\n"
        need(raw.startswith(suffix, at), "e447-original-prompt-separator")
        at += len(suffix)
    need(at == len(raw) and raw == render_payloads(result), "e447-byte-exact-renderer-roundtrip")
    return tuple(result)


def accounting(text, start, end):
    return (start > 0 and text[start-1] == "(" and end < len(text) and text[end] == ")")


def normalize(raw):
    value = raw.translate(str.maketrans({"−":"-", "+":None, ",":None, " ":None, **dict.fromkeys(CURRENCY)}))
    need(ATOM_CANONICAL.fullmatch(value) is not None and len(value) <= 48,
         "e447-bounded-canonical-visible-number")
    return value


def regex_atoms(text):
    return tuple((m.start(), m.end(), normalize(m.group())) for m in ATOM.finditer(text)
                 if not accounting(text, m.start(), m.end()))


def word_char(c):
    return c.isalnum() or c == "_"


def scanned_bounds(text, start):
    if start and (word_char(text[start-1]) or text[start-1] in PRECEDING_FORBIDDEN):
        return None
    n, at = len(text), start
    before = text[at] in SIGN
    if before:
        at += 1
    if at < n and text[at] in CURRENCY:
        at += 1
        if at < n and text[at] == " ":
            at += 1
        if at < n and text[at] in SIGN and not before:
            at += 1
    first = at
    while at < n and (text[at] in ASCII_DIGITS or
                      (text[at] == "," and at+1 < n and text[at+1] in ASCII_DIGITS)):
        at += 1
    integer = text[first:at]
    parts = integer.split(",")
    if not integer or not all(parts) or (len(parts) > 1 and (len(parts[0]) > 3 or any(len(p) != 3 for p in parts[1:]))):
        return None
    if at+1 < n and text[at] == "." and text[at+1] in ASCII_DIGITS:
        at += 2
        while at < n and text[at] in ASCII_DIGITS:
            at += 1
    if at < n and text[at] == "%":
        at += 1
    if at < n and (word_char(text[at]) or text[at] == "%" or
                   (text[at] in ".," and at+1 < n and text[at+1] in ASCII_DIGITS)):
        return None
    return at


def scan_atoms(text):
    result, i = [], 0
    starts = ASCII_DIGITS | SIGN | CURRENCY
    while i < len(text):
        end = scanned_bounds(text, i) if text[i] in starts else None
        if end is None:
            i += 1
            continue
        if not accounting(text, i, end):
            result.append((i, end, normalize(text[i:end])))
        i = end
    return tuple(result)


def prompt_atoms(raw):
    groups = payload_groups(raw)
    extracted = []
    for content in groups:
        primary = regex_atoms(content)
        independent = scan_atoms(content)
        need(primary == independent, "e447-independent-candidate-span-and-lexeme-audit")
        extracted.append(primary)
    words = tuple(sorted(set(CONSTANTS) | {value for group in extracted for _,_,value in group}))
    need(len(words) <= 256, "e447-finite-candidate-width")
    return words, tuple(len(g) for g in extracted)


class TokenTrie:
    def __init__(self, pieces):
        self.pieces = pieces
        self.edges = [{}]
        self.ends = [[]]
        for identifier, word in pieces.items():
            need(bool(word), "e447-no-empty-lexical-token")
            state = 0
            for byte in word:
                if byte not in self.edges[state]:
                    self.edges[state][byte] = len(self.edges)
                    self.edges.append({})
                    self.ends.append([])
                state = self.edges[state][byte]
            self.ends[state].append(identifier)


class StageTrie:
    def __init__(self, words):
        self.edges = [{}]
        self.exit = [None]
        for content, next_stage in words:
            at = 0
            for c in content:
                need(self.exit[at] is None, "e447-fragment-ambiguous-prefix")
                if c not in self.edges[at]:
                    self.edges[at][c] = len(self.edges)
                    self.edges.append({})
                    self.exit.append(None)
                at = self.edges[at][c]
            need(self.exit[at] is None and not self.edges[at], "e447-fragment-ambiguous-end")
            self.exit[at] = next_stage


class Grammar:
    def __init__(self, atoms, vocab):
        self.vocab = vocab
        self.stages = (
            StageTrie([(b"[]", -1), (b'[["', 1)]),
            StageTrie((f'{op}","'.encode("ascii"), 2) for op in OPS),
            StageTrie((f'{atom}","'.encode("ascii"), 3) for atom in atoms),
            StageTrie((f'{atom}"]]'.encode("ascii"), -1) for atom in atoms),
        )
        self.cache = {}
        self.populated = tuple(atoms)
        self.longest_path_bytes = 2 * max(map(len, atoms)) + max(map(len, OPS)) + len('[["","",""]]')
        need(self.longest_path_bytes + 1 <= CAP, "e447-cap-all-legal-surfaces-including-eos")

    def next_byte(self, state, byte):
        stage, node = state
        if stage < 0:
            return None
        trie = self.stages[stage]
        following = trie.edges[node].get(byte)
        if following is None:
            return None
        out = trie.exit[following]
        return (stage, following) if out is None else (out, 0)

    def transitions(self, state):
        if state == END:
            return {EOS: END}
        if state in self.cache:
            return self.cache[state]
        stack, allowed = [(0,state)], {}
        while stack:
            ix, grammar = stack.pop()
            for token in self.vocab.ends[ix]:
                allowed[token] = grammar
            for byte, edge in self.vocab.edges[ix].items():
                next_state = self.next_byte(grammar, byte)
                if next_state is not None:
                    stack.append((edge,next_state))
        need(bool(allowed), "e447-zero-continuations-for-live-grammar")
        self.cache[state] = dict(sorted(allowed.items()))
        return self.cache[state]

    def state(self, ids):
        current, stopped = START, False
        for token in ids:
            if stopped:
                need(token == PAD, "e447-unexpected-output-after-eos")
                continue
            legal = self.transitions(current)
            need(token in legal, "e447-token-outside-finite-grammar")
            stopped = token == EOS
            current = legal[token]
        return current

    def validate(self, ids):
        need(2 <= len(ids) <= CAP and ids[-1] == EOS and self.state(ids) == END and EOS not in ids[:-1],
             "e447-output-must-end-in-complete-program-and-eos")
        raw = b"".join(self.vocab.pieces[i] for i in ids[:-1]).decode("ascii")
        program = json.loads(raw)
        if program:
            need(type(program) is list and len(program) == 1 and type(program[0]) is list
                 and len(program[0]) == 3 and program[0][0] in OPS
                 and all(v in self.populated for v in program[0][1:]), "e447-independent-json-grammar-audit")
        else:
            need(type(program) is list and raw == "[]", "e447-only-canonical-abstention")
        need(json.dumps(program,separators=(",",":")) == raw, "e447-canonical-output-surface")
        return raw


@dataclass(frozen=True)
class Entry:
    opaque_id: str
    input_ids: tuple
    grammar: Grammar
    bytes_count: int


def census(raw, vocab, *, expected=source.COUNT, max_prompt=source.MAX_PROMPT):
    ids, buckets = source.source_roster(raw, expected, max_prompt)
    entries, all_widths, spans, populated = [], Counter(), Counter(), Counter()
    without_visible = 0
    for row, opaque in zip(source.wire(raw, expected), ids, strict=True):
        input_ids = tuple(row["input_ids"])
        need([token for token in input_ids if token >= 128000] == STOCK_SPECIAL,
             "e447-unchanged-special-token-geometry")
        decoded = vocab.decode(input_ids)
        atoms, groups = prompt_atoms(decoded)
        grammar = Grammar(atoms, vocab.tokens)
        all_widths[len(atoms)] += 1
        for i,count in enumerate(groups):
            spans[i] += count
            populated[i] += count > 0
        without_visible += not any(groups)
        entries.append(Entry(opaque, input_ids, grammar, len(decoded.encode("utf-8"))))
    report = {"views": len(entries), "batches_by_width": buckets, "max_prompt_tokens": max_prompt,
              "candidate_width_histogram_including_structural_constants": {str(v): c for v,c in sorted(all_widths.items())},
              "accepted_visible_spans_by_group": {str(j+1): spans[j] for j in range(4)},
              "views_with_at_least_one_accepted_visible_span_by_group": {str(j+1): populated[j] for j in range(4)},
              "views_without_any_visible_number": without_visible,
              "group4_is_question": True, "distinct_operators": len(OPS), "structural_constants": len(CONSTANTS),
              "all_payload_groups_agree_with_independent_scan": True, "input_modified": False,
              "owner_key_opened": False, "reference_operand_coverage_checked": False,
              "max_registered_tokens_including_eos": CAP}
    return entries, report
