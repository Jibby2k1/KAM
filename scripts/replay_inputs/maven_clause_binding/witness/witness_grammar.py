"""An exact compact JSON grammar for two ByteLevel tokenizers."""
from collections import defaultdict
from functools import lru_cache
import json

from witness_common import QUOTE_CAP, need, response

FRAGMENTS = {0: b'{"answer":"', 2: b',"trigger":"', 4: b',"entity":"', 6: b'}'}
ANSWERS = (b"A", b"B", b"ABSTAIN")
HEX = frozenset(b"0123456789abcdefABCDEF")
ESCAPES = frozenset(b'"\\/bfnrtu')
START = (0, 0, b"", 0, 0)


def allowed_first(state):
    phase, position, selected, size, escaped = state
    if phase in FRAGMENTS:
        return {FRAGMENTS[phase][position]}
    if phase == 1:
        return {answer[len(selected)] if len(answer) > len(selected) else ord('"')
                for answer in ANSWERS if answer.startswith(selected)}
    if phase in (3, 5):
        if escaped == -1:
            return ESCAPES
        if escaped:
            return HEX
        if selected == b"ABSTAIN" or size >= QUOTE_CAP:
            return {ord('"')}
        return None
    return set()


def advance(state, piece):
    phase, position, selected, size, escaped = state
    for byte in piece:
        if phase in FRAGMENTS:
            literal = FRAGMENTS[phase]
            if byte != literal[position]:
                return None
            position += 1
            if position == len(literal):
                phase, position, size, escaped = phase + 1, 0, 0, 0
        elif phase == 1:
            if byte == ord('"'):
                if selected not in ANSWERS:
                    return None
                phase = 2
            else:
                selected += bytes((byte,))
                if not any(answer.startswith(selected) for answer in ANSWERS):
                    return None
        elif phase in (3, 5):
            if byte == ord('"') and escaped == 0:
                phase, position, size = phase + 1, 0, 0
            elif selected == b"ABSTAIN" or size == QUOTE_CAP:
                return None
            elif escaped == -1:
                if byte not in ESCAPES:
                    return None
                escaped = 4 if byte == ord('u') else 0
                size += 1
            elif escaped:
                if byte not in HEX:
                    return None
                escaped -= 1
                size += 1
            elif byte < 32:
                return None
            else:
                escaped = -1 if byte == ord('\\') else 0
                # An escape must have room to finish before the quoted field closes.
                if escaped == -1 and size >= QUOTE_CAP - 2:
                    return None
                size += 1
            if (escaped == -1 and size >= QUOTE_CAP) or (escaped > 0 and size + escaped > QUOTE_CAP):
                return None
        else:
            return None
    return phase, position, selected, size, escaped


def byte_mapping():
    show = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    absent = [b for b in range(256) if b not in show]
    return {chr(c): byte for byte, c in zip(show + absent, show + list(range(256, 256 + len(absent))), strict=True)}


def tokenizer_bytes(document):
    native = json.loads(document)
    need(native["model"]["type"] == "BPE" and native["decoder"]["type"] == "ByteLevel", "expected-pinned-bytelevel-tokenizer")
    deny = {record["id"] for record in native["added_tokens"] if record["special"]}
    mapping = byte_mapping()
    vocab = {}
    for piece, index in native["model"]["vocab"].items():
        if index not in deny and piece and all(ch in mapping for ch in piece):
            vocab[index] = bytes(mapping[ch] for ch in piece)
    need(set(range(32, 127)) <= {p[0] for p in vocab.values() if len(p) == 1}, "byte-level-ascii-coverage")
    return vocab


class Grammar:
    def __init__(self, vocab, eos):
        need(eos not in vocab, "eos-must-be-special-token")
        self.tokens = vocab
        self.eos = eos
        self.by_lead = defaultdict(list)
        self.plain_by_length = defaultdict(list)
        self.exceptional = []
        for index, token in sorted(vocab.items()):
            self.by_lead[token[0]].append(index)
            if all(c >= 32 and c not in b'"\\' for c in token):
                self.plain_by_length[len(token)].append(index)
            else:
                self.exceptional.append(index)

    @lru_cache(maxsize=512)
    def transitions(self, state):
        phase, _, _, used, _ = state
        if phase == 7:
            return (self.eos,)
        heads = allowed_first(state)
        if heads is None:
            interior = [idx for length, words in self.plain_by_length.items() if length <= QUOTE_CAP - used for idx in words]
            structural = [idx for idx in self.exceptional if advance(state, self.tokens[idx]) is not None]
            return tuple(sorted(interior + structural))
        return tuple(sorted(idx for head in heads for idx in self.by_lead[head]
                            if advance(state, self.tokens[idx]) is not None))

    def state(self, previous):
        return advance(START, b"".join(self.tokens[index] for index in previous))

    def finish(self, previous):
        need(bool(previous) and previous[-1] == self.eos and self.eos not in previous[:-1], "invalid-json-stop-token")
        raw = b"".join(self.tokens[index] for index in previous[:-1])
        terminal = advance(START, raw)
        need(terminal is not None and terminal[0] == 7, "incomplete-json-grammar")
        text = raw.decode("utf-8")
        response(text)
        return text
