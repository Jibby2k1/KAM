"""Locate a causal pre-option row on the frozen compact WikiSQL wire."""


NATIVE_VIEW = "native_short"
ALIGNED_VIEW = "aligned_short"
EDIT_SPANS = {"changed": "gold_span", "sham": "sham_span"}


def _view(row, key, name, ordered_roles):
    geometry = key["geometries"][name]
    presentations = row["views"][name]
    width, start = geometry["width"], geometry["question_start"]
    if (type(width) is not int or type(start) is not int or not 0 < start < width
            or len(presentations) != len(ordered_roles)
            or any(len(pair) != 2 or any(len(ids) != width for ids in pair) for pair in presentations)):
        raise ValueError("invalid frozen pre-option view geometry")
    pairs = dict(zip(ordered_roles, presentations))
    spans = {}
    for role, field in EDIT_SPANS.items():
        span = geometry[field]
        if (len(span) != 2 or any(type(index) is not int for index in span)
                or not 0 < span[0] < span[1] <= start):
            raise ValueError("a registered table edit crosses the question boundary")
        spans[role] = set(range(*span))
        for before, after in zip(pairs["factual"], pairs[role]):
            changed = {i for i, (a, b) in enumerate(zip(before, after)) if a != b}
            if changed != spans[role]:
                raise ValueError("worlds differ outside their exact registered table edit")
    if spans["changed"] & spans["sham"]:
        raise ValueError("registered factual and sham table edits overlap")
    return pairs, start


def _pristine_boundary(ids, question_start, tokenizer):
    """Use full-prompt offsets because one character may span multiple tokens."""
    if ids[0] != tokenizer.token_to_id("<|begin_of_text|>"):
        raise ValueError("missing registered WikiSQL beginning-of-text token")
    text = tokenizer.decode(ids[1:], skip_special_tokens=False)
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if encoded.ids != list(ids[1:]) or len(encoded.ids) != len(encoded.offsets):
        raise ValueError("the entire pristine prompt does not round-trip through the tokenizer")
    offsets = encoded.offsets
    if any(not 0 <= begin < end <= len(text) for begin, end in offsets):
        raise ValueError("the pristine tokenizer supplied an invalid character span")

    question_char = offsets[question_start - 1][0]
    lines = text[question_char:].split("\n")
    prefixes = ("Question: ", "A. ", "B. ")
    if (len(lines) != 4 or lines[3] != "Answer:"
            or any(not line.startswith(prefix) or not line[len(prefix):].strip()
                   for line, prefix in zip(lines, prefixes))):
        raise ValueError("the registered suffix is not a complete WikiSQL question and its two ordered choices")
    marker_char = question_char + len(lines[0])
    # Encoded offsets omit BOS. The index of the first excluded token in that
    # vector is also the index of the last included token in the original wire.
    first_excluded = next((i for i, (_, end) in enumerate(offsets) if end > marker_char), None)
    if (first_excluded is None or first_excluded < question_start
            or not offsets[first_excluded][0] <= marker_char < offsets[first_excluded][1]):
        raise ValueError("the tokenizer has no complete question token before the first option marker")
    return first_excluded, lines[0], (lines[1][3:], lines[2][3:])


def verify_preoption_row(wire_row, key_row, tokenizer):
    """Return the same zero-based, BOS-inclusive aligned row in all six views.

    Call with the authenticated owner-local compact row and its corresponding
    key, using the already pinned source tokenizer. The returned token is the
    last whole token before the first literal newline-A-dot marker. If the
    boundary crosses one token, that token is excluded. This verifies input
    IDs and geometry only. The runner must separately check positions, masks
    and both Flash and protected hidden-state equality across option orders.
    """
    roles = tuple(world["role"] for world in key_row["worlds"])
    if (wire_row["id"] != key_row["id"] or len(roles) != 3
            or set(roles) != {"factual", *EDIT_SPANS}):
        raise ValueError("pre-option verification requires the same complete owner row and world roster")
    native, native_start = _view(wire_row, key_row, NATIVE_VIEW, roles)
    aligned, aligned_start = _view(wire_row, key_row, ALIGNED_VIEW, roles)
    shift = aligned_start - native_start
    if shift < 0 or shift != key_row["geometries"][ALIGNED_VIEW]["inserted_tokens"]:
        raise ValueError("the aligned question does not follow the registered insertions")

    expected = None
    for role in roles:
        for order in range(2):
            source_ids, aligned_ids = native[role][order], aligned[role][order]
            if source_ids[native_start:] != aligned_ids[aligned_start:]:
                raise ValueError("the aligned question or choice tokens changed")
            row, question, options = _pristine_boundary(source_ids, native_start, tokenizer)
            if order == 1:
                options = options[::-1]
            observed = (row, question, options)
            if expected is None:
                expected = observed
            if observed != expected or options[0] == options[1]:
                raise ValueError("worlds lost the common question or exact mirrored option order")
        row = expected[0]
        if any(pair[0][:stop] != pair[1][:stop]
               for pair, stop in ((native[role], row + 1), (aligned[role], row + shift + 1))):
            raise ValueError("an option mirror changed the causal token prefix")
    return expected[0] + shift
