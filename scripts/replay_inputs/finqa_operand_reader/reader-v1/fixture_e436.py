"""Exercise the blinded numeric contract and all greedy stopping paths."""
from pathlib import Path
import tempfile

from run_reader_e436 import EOS, MAX_TOKENS, carrier, encode, load_inputs, pin, plan_batches, trim_completion


def expect_error(action, expected):
    try:
        action()
    except SystemExit as exc:
        assert str(exc) == expected
    else:
        raise AssertionError(expected)


rows = [{'id': f'{i:064x}', 'input_ids': [128000] + [i + 11] * (i + 242)} for i in range(20)]
rows += [{'id': f'{i:064x}', 'input_ids': [128000] + [277] * length} for i, length in enumerate((384, 515), 21)]
with tempfile.TemporaryDirectory(prefix='kam-e436-generated-') as p:
    path = Path(p) / 'generated.jsonl'
    raw = b''.join(map(encode, rows))
    path.write_bytes(raw)
    path.chmod(0o600)
    loaded = load_inputs(path, pin(raw), len(rows))
    assert loaded == rows
    batches = list(plan_batches(loaded))
    assert [(w, len(r)) for w, r in batches] == [(256, 14), (384, 6), (512, 1), (768, 1)]
    ids, masks = carrier(batches[0][1], 256)
    assert len(ids[0]) == len(masks[0]) == 256 and sum(masks[0]) == 243
    assert ids[0][:13] == [EOS[0]] * 13 and ids[0][13:] == rows[0]['input_ids']
    expect_error(lambda: load_inputs(path, '0' * 64, len(rows)), 'e436-input-digest')
    extra = [dict(rows[0], role='original'), *rows[1:]]
    bad = b''.join(map(encode, extra))
    path.write_bytes(bad)
    expect_error(lambda: load_inputs(path, pin(bad), len(rows)), 'e436-input-record-fields')

assert trim_completion([1, 11, 128009, 128001]) == ([1, 11], 3, 'eos')
assert trim_completion([128001]) == ([], 1, 'eos')
assert trim_completion([42] * MAX_TOKENS) == ([42] * MAX_TOKENS, MAX_TOKENS, 'length')
expect_error(lambda: trim_completion([128009, 42]), 'e436-output-after-eos')
expect_error(lambda: trim_completion([42]), 'e436-missing-termination')
print('PASS generated E436 carrier, role rejection, exact bucket order, and EOS/cap trimming')
