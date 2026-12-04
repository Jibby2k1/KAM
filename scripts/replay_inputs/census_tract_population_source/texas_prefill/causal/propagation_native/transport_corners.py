"""Native layer-8 sender and layer-16 four-corner replay.

This module takes a score-only ordinary B1 reader and does not accept labels,
open files, choose experimental cases, or build a non-native suffix.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

from span_exchange import dose_geometry, same_outside
from up_exchange import copy_layout, exact_layout, same_words


SITES = ("answer_prefix_colon", "last_menu_token")
EARLY_LAYER, LATE_LAYER = 8, 16
PREFIX_WORDS = (16533, 25)
NATIVE_WIDTH_CAP = 160


def require(test, reason):
    if not test:
        raise ValueError(reason)


def no_overlap(value):
    if value.layout != torch.strided:
        return False
    spread = 1
    strides = sorted((stride, size) for stride, size in zip(value.stride(), value.shape, strict=True) if size > 1)
    for stride, size in strides:
        if stride < spread:
            return False
        spread += (size-1)*stride
    return True


@dataclass(frozen=True, repr=False)
class Capture:
    """Exact represented source and state snapshots. Private and in-memory only."""

    tokens: tuple
    early_layout: tuple
    early_table: torch.Tensor = field(repr=False)
    late: torch.Tensor = field(repr=False)
    logits: torch.Tensor = field(repr=False)


@dataclass(frozen=True, repr=False)
class EarlyTrajectory:
    host: Capture
    donor: Capture
    early_slots: tuple
    late: torch.Tensor = field(repr=False)
    logits: torch.Tensor = field(repr=False)
    source_geometry: dict


@dataclass(frozen=True, repr=False)
class Corners:
    """Exact native results in site then complement order."""

    logits: dict = field(repr=False)
    late_geometry: dict
    native_copies_exact: bool


class Transport:
    def __init__(self, block8, block16, row_spans, late_sites, hidden):
        require(isinstance(block8, torch.nn.Module) and isinstance(block16, torch.nn.Module)
                and block8 is not block16 and not block8.training and not block16.training
                and type(hidden) is int and hidden > 0, "expected distinct frozen native cut modules")
        require(type(row_spans) is tuple and len(row_spans) == 4
                and all(type(lo) is int and type(hi) is int and 0 < lo < hi for lo, hi in row_spans)
                and all(left[1] == right[0] for left, right in zip(row_spans, row_spans[1:])),
                "expected four exact contiguous physical source row spans")
        require(type(late_sites) is dict and set(late_sites) == set(SITES)
                and all(type(value) is int for value in late_sites.values())
                and row_spans[-1][1] < late_sites["last_menu_token"] < late_sites["answer_prefix_colon"] < NATIVE_WIDTH_CAP,
                "expected the source-registered final menu token and assistant colon")
        self.blocks = {EARLY_LAYER: block8, LATE_LAYER: block16}
        self.rows, self.sites, self.hidden = row_spans, dict(late_sites), hidden
        self.lower, self.upper = row_spans[0][0], row_spans[-1][1]
        self.width = late_sites["answer_prefix_colon"]+1
        self._signatures, self._active = {}, False

    def _tokens(self, tokens):
        words = tuple(tokens)
        require(len(words) == self.width and all(type(word) is int and word >= 0 for word in words)
                and words[-2:] == PREFIX_WORDS, "native words differ from registered width or exact Answer colon")
        return words

    def _unwrap(self, value, layer):
        if isinstance(value, torch.Tensor):
            hidden, signature = value, ("tensor", ())
        else:
            require(type(value) is tuple and value and isinstance(value[0], torch.Tensor),
                    "unsupported native decoder output structure")
            hidden, signature = value[0], ("tuple", tuple(type(x) for x in value[1:]))
        require(signature == self._signatures.setdefault(layer, signature)
                and hidden.shape == (1, self.width, self.hidden)
                and hidden.dtype == torch.bfloat16 and no_overlap(hidden),
                "native decoder signature, layout or BF16 shape changed")
        return hidden, signature

    def _rewrap(self, value, signature, replacement):
        if signature[0] == "tensor":
            return replacement
        result = (replacement, *value[1:])
        require(all(old is new for old, new in zip(value[1:], result[1:], strict=True)), "decoder tuple tail changed")
        return result

    def _positions(self, slots):
        require(type(slots) is tuple and bool(slots)
                and all(type(slot) is int and 0 <= slot < len(self.rows) for slot in slots)
                and slots == tuple(sorted(set(slots))),
                "invalid early physical source slot set")
        return tuple(i for slot in slots for i in range(*self.rows[slot]))

    def _validate_people(self, host, donor):
        require(type(host) is Capture and type(donor) is Capture and host.tokens != donor.tokens
                and self._tokens(host.tokens) == host.tokens and self._tokens(donor.tokens) == donor.tokens
                and host.early_layout == donor.early_layout and exact_layout(host.late) == exact_layout(donor.late),
                "source bank donor must be the matching other isolated stock view")
        permitted = set(range(self.lower, self.upper))
        require(all(pos in permitted or a == b for pos, (a, b) in enumerate(zip(host.tokens, donor.tokens, strict=True))),
                "literal donor inputs differ outside the fixed source table")

    @contextmanager
    def _hooks(self, actions):
        require(not self._active and torch.is_inference_mode_enabled(), "native transport hooks require isolated inference")
        observed, handles = set(), []
        self._active = True
        try:
            for name, action in actions.items():
                def hook(_module, _inputs, value, name=name, action=action):
                    require(name not in observed and not _module.training, "decoder block hook ran twice")
                    observed.add(name)
                    hidden, signature = self._unwrap(value, name)
                    replacement = action(hidden)
                    if replacement is None:
                        return None
                    require(exact_layout(replacement) == exact_layout(hidden), "native edit changed represented tensor layout")
                    return self._rewrap(value, signature, replacement)

                handles.append(self.blocks[name].register_forward_hook(hook))
            yield
            require(observed == set(actions), "registered native hook did not observe its cut")
        finally:
            for handle in reversed(handles):
                handle.remove()
            self._active = False

    @staticmethod
    def _read(reader, words):
        native = reader(list(words))
        require(isinstance(native, torch.Tensor) and native.ndim == 1 and native.dtype == torch.float32 and native.numel() > 0
                and bool(torch.isfinite(native).all()) and same_words(native, native.bfloat16().float()),
                "expected complete exact finite BF16-promoted native vocabulary scores")
        return native.detach().clone()

    @torch.inference_mode()
    def stock(self, reader, tokens):
        """Observe both native sites in the ordinary stock forward."""
        words, state = self._tokens(tokens), {}

        def early(hidden):
            state["early_layout"] = exact_layout(hidden)
            state["early_table"] = hidden[:,self.lower:self.upper].clone()
            require(bool(torch.isfinite(state["early_table"]).all()), "nonfinite native table source")

        def late(hidden):
            state["late"] = copy_layout(hidden)
            require(bool(torch.isfinite(state["late"]).all()), "nonfinite native downstream state")

        with self._hooks({EARLY_LAYER: early, LATE_LAYER: late}):
            scores = self._read(reader, words)
        return Capture(words, state["early_layout"], state["early_table"], state["late"], scores)

    def _source_edit(self, hidden, host, donor, positions):
        require(exact_layout(hidden) == host.early_layout
                and same_words(hidden[:, self.lower:self.upper], host.early_table),
                "registered host table words did not replay")
        index = torch.tensor(positions, device=hidden.device)
        original = hidden.index_select(1, index)
        issued = donor.early_table.index_select(1, index - self.lower)
        patch = copy_layout(hidden)
        patch.index_copy_(1, index, issued)
        require(same_words(patch.index_select(1, index), issued) and same_outside(hidden, patch, positions),
                "early issue changed outside words or failed to copy exact donor rows")
        return patch, dose_geometry(original, issued) | {"outside_exact": True, "issued_exact": True}

    @torch.inference_mode()
    def early(self, reader, host, donor, source_slots):
        """Issue literal same-position donor rows at layer 8 and observe layer 16."""
        self._validate_people(host, donor)
        positions = self._positions(source_slots)
        require(all(any(host.tokens[i] != donor.tokens[i] for i in range(*self.rows[slot])) for slot in source_slots),
                "one nominated early source row lacks any paired input change")
        fetched = {}

        def early(hidden):
            patch, fetched["source"] = self._source_edit(hidden, host, donor, positions)
            return patch

        def late(hidden):
            require(exact_layout(hidden) == exact_layout(host.late) and bool(torch.isfinite(hidden).all()),
                    "early trajectory changed late layout or supplied nonfinite state")
            fetched["late"] = copy_layout(hidden)

        with self._hooks({EARLY_LAYER: early, LATE_LAYER: late}):
            scores = self._read(reader, host.tokens)
        return EarlyTrajectory(host, donor, source_slots, fetched["late"], scores, fetched["source"])

    @torch.inference_mode()
    def early_self_copy(self, reader, host, slots):
        """Reissue stock rows on the early cut and verify the full late state and logits."""
        require(type(host) is Capture and self._tokens(host.tokens) == host.tokens, "stock capture is required")
        positions = self._positions(slots)

        def sender(hidden):
            patch, geometry = self._source_edit(hidden, host, host, positions)
            require(not geometry["changed_rows"] and geometry["frobenius"] == 0., "early self-copy changed a represented word")
            return patch

        def later(hidden):
            require(same_words(hidden, host.late) and exact_layout(hidden) == exact_layout(host.late),
                    "early self-copy changed the complete late origin")

        with self._hooks({EARLY_LAYER: sender, LATE_LAYER: later}):
            require(same_words(self._read(reader, host.tokens), host.logits), "early self-copy changed vocabulary words")
        return True

    def _scope(self, host, edited, site):
        require(type(host) is Capture and type(edited) is EarlyTrajectory and edited.host is host
                and site in SITES and exact_layout(host.late) == exact_layout(edited.late),
                "late test must use the same recipient with one registered site and its genuine early trajectory")
        return self.sites[site]

    @staticmethod
    def _mix(stock, early, position, site_edited, complement_edited):
        own_site, rest = early if site_edited else stock, early if complement_edited else stock
        mixed = copy_layout(rest)
        mixed[:,position:position+1].copy_(own_site[:,position:position+1])
        require(exact_layout(mixed) == exact_layout(rest) == exact_layout(own_site)
                and same_words(mixed[:,position:position+1], own_site[:,position:position+1])
                and same_words(rest[:,:position], mixed[:,:position])
                and (position + 1 == rest.shape[1] or same_words(rest[:,position+1:], mixed[:,position+1:])),
                "late mixed corner changed an unregistered state word")
        return mixed

    def _late_read(self, reader, host, expected):
        def take(hidden):
            require(same_words(hidden, host.late) and exact_layout(hidden) == exact_layout(host.late),
                    "late stock prefix did not reproduce its exact complete represented state")
            issued = copy_layout(expected)
            require(same_words(issued, expected) and exact_layout(issued) == exact_layout(expected),
                    "late corner tensor did not preserve its exact represented words")
            return issued

        with self._hooks({LATE_LAYER: take}):
            return self._read(reader, host.tokens)

    @torch.inference_mode()
    def stock_copy(self, reader, host):
        """One distinct native whole-stock-state copy replay."""
        require(type(host) is Capture and self._tokens(host.tokens) == host.tokens, "stock capture is required")
        require(same_words(self._late_read(reader, host, host.late), host.logits),
                "full stock self-copy changed native vocabulary words")
        return True

    @torch.inference_mode()
    def early_copy(self, reader, host, edited):
        """One distinct full early-state replay into the identical recipient stock prefix."""
        self._scope(host, edited, SITES[0])
        require(same_words(self._late_read(reader, host, edited.late), edited.logits),
                "full early-state copy changed native vocabulary words")
        return True

    @torch.inference_mode()
    def late_site_self_copy(self, reader, host, site):
        """Single-position self-copy support on either registered late site."""
        require(type(host) is Capture and self._tokens(host.tokens) == host.tokens and site in SITES,
                "stock capture and a fixed late site are required")
        expected = self._mix(host.late, host.late, self.sites[site], True, False)
        require(same_words(self._late_read(reader, host, expected), host.logits),
                "late single-position self-copy changed native vocabulary words")
        return True

    @torch.inference_mode()
    def cross(self, reader, host, edited, site):
        """Run the two mixed corners with the stock prefix; reuse native endpoints."""
        position = self._scope(host, edited, site)
        stock, early = host.late, edited.late
        score = {"00": host.logits,
                 "10": self._late_read(reader, host, self._mix(stock, early, position, True, False)),
                 "01": self._late_read(reader, host, self._mix(stock, early, position, False, True)),
                 "11": edited.logits}
        if same_words(stock[:,position:position+1], early[:,position:position+1]):
            require(same_words(score["10"], score["00"]) and same_words(score["01"], score["11"]),
                    "word-identical late site failed its exact zero-displacement vocabulary replay")
        late_geometry = {
            "singleton": dose_geometry(stock[:,position:position+1], early[:,position:position+1]),
            "all_rows": dose_geometry(stock, early),
        }
        return Corners(score, late_geometry, True)

    @torch.inference_mode()
    def endpoint_canary(self, reader, host, edited):
        """Issue complete 00 and 11 into the same observed stock prefix."""
        self._scope(host, edited, SITES[0])
        unhooked = self._read(reader, host.tokens)
        require(same_words(unhooked, host.logits), "plain stock vocabulary replay was not exact")
        self.stock_copy(reader, host)
        self.early_copy(reader, host, edited)
        return {"plain_stock_exact": True, "full_stock_self_copy_exact": True,
                "full_early_state_copy_exact": True, "vocabulary_words_per_read": int(unhooked.numel())}
