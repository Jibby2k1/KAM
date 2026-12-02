"""Generated-only candidate precheck preserving the sealed E264 equality predicate."""


def equal_geometry(tok, fact, prompt, labels, target):
    """Compare tuple fields before encoding continuations where the tuple can already differ."""
    text = f'Fact: {fact}\n{prompt}'
    start = len('Fact: ')
    stop = start + len(fact)
    encoded = tok.encode(text, add_special_tokens=False)
    if len(encoded.ids) != target[4]:
        return False
    impact = [i for i, (a, b) in enumerate(encoded.offsets) if a < stop and b > start]
    if not impact or impact != list(range(impact[0], impact[-1] + 1)):
        return False
    if (tuple(encoded.ids[:impact[0]]), len(impact), tuple(encoded.ids[impact[-1] + 1:])) != target[:3]:
        return False
    for label, expected in zip(labels, target[3], strict=True):
        completed = tok.encode(text + ' ' + label, add_special_tokens=False).ids
        if len(completed) != len(encoded.ids) + 1 or completed[:-1] != encoded.ids or completed[-1] != expected:
            return False
    return True
