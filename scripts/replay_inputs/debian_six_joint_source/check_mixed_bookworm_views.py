"""Generated-only regression for scoped queries and the five-view writer envelope."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import bookworm_codec as bookworm
import debian_revision_codec as base
from delete_adapter import Delete, DeleteEnabledStore, ObservationCodec, Put

SID, TRIXIE = base.CODENAMES
BOOKWORM = bookworm.BOOKWORM
CODENAMES = SID, TRIXIE, BOOKWORM
VIEW_NAMES = 'previous', 'current', 'sham', 'no_op', 'withheld'
OBSERVATION_BYTES = 256
CAPACITY = 131
FIXTURE_SEEDS = tuple(range(16))


def plan_fixture(seed, alternate):
    package = f'generated-focal-{seed:02d}'.encode('ascii')
    query = base.Address(package, SID)
    sham = base.Address(f'generated-sham-{seed:02d}'.encode('ascii'), SID)
    control = base.Address(package, alternate)
    other = base.Address(package, next(code for code in CODENAMES if code not in (SID, alternate)))
    prefill = [Put(query, b'4:2.0~rc1-1'), Put(sham, b'2.4-1')]
    prefill += [Put(control, b'1:2.0+deb1u1'), Put(other, b'1:2.0+deb2u1')]
    for i in range(95):
        address = base.Address(f'generated-prefix-{seed:02d}-{i:02d}'.encode('ascii'), CODENAMES[i % 3])
        prefill.append(Put(address, f'1.2-{i+1}'.encode('ascii')))
    suffix = []
    for i in range(32):
        address = base.Address(f'generated-suffix-{seed:02d}-{i:02d}'.encode('ascii'), CODENAMES[(i+seed) % 3])
        suffix.append(Put(address, f'5:1.2+suffix{i+1}'.encode('ascii')))
    intervention = {
        'previous': Put(query, b'4:2.0~rc1-1'),
        'current': Put(query, b'4:2.0-2'),
        'sham': Put(sham, b'2.4-2'),
        'no_op': Put(control, b'1:2.0+deb1u1'),
        'withheld': Delete(query),
    }
    assert tuple(intervention) == VIEW_NAMES
    assert len(prefill) == 99 and len(suffix) == 32
    assert len({event.address for event in prefill + suffix}) == CAPACITY
    return query, control, other, sham, prefill, suffix, intervention


def expected_rows(initial, suffix, query, sham, view):
    expected = initial.copy()
    if view == 'current':
        expected[query] = b'4:2.0-2'
    if view == 'sham':
        expected[sham] = b'2.4-2'
    if view == 'withheld':
        del expected[query]
    expected.update((event.address, event.version) for event in suffix)
    return expected


def padded_frame(codec, event):
    raw = codec.encode(event)
    padded = codec.encode(event, padded=True)
    assert len(padded) == OBSERVATION_BYTES
    assert codec.decode(raw) == codec.decode(padded, padded=True) == event
    return padded


def simulate(codec, seed, alternate, sequence_digest):
    query, control, other, sham, prefill, suffix, intervention = plan_fixture(seed, alternate)
    key = codec.codec.encode_key(query, padded=True)
    wire_query = (b'\x03'+key).ljust(OBSERVATION_BYTES, b'\x00')
    assert codec.codec.decode_key(wire_query[1:1+len(key)], padded=True) == query
    assert not any(wire_query[1+len(key):])
    prefix_frames = tuple(padded_frame(codec, event) for event in prefill)
    suffix_frames = tuple(padded_frame(codec, event) for event in suffix)
    initial = {event.address: event.version for event in prefill}
    store = DeleteEnabledStore(codec, CAPACITY)
    for frame in prefix_frames:
        store.write(frame, padded=True)
    baseline = bytes(store.state)
    view_changes = {}
    for view, event in intervention.items():
        restored = DeleteEnabledStore(codec, CAPACITY, baseline)
        encoded_edit = padded_frame(codec, event)
        edit = restored.write(encoded_edit, padded=True)
        view_changes[view] = edit.changed_bytes
        if view in ('previous', 'no_op'):
            assert bytes(restored.state) == baseline and not edit.changed_bytes
        else:
            assert edit.changed_bytes > 0
        for frame in suffix_frames:
            restored.write(frame, padded=True)
        full_frames = (*prefix_frames, encoded_edit, *suffix_frames)
        assert len(full_frames) == 132
        sequence_digest.update(b''.join((*full_frames, wire_query)))
        expected = expected_rows(initial, suffix, query, sham, view)
        confirmed = DeleteEnabledStore(codec, CAPACITY, bytes(restored.state))
        rows = [confirmed.record(offset) for offset in confirmed.offsets()]
        occupied = [(address, version) for address, version in rows if address is not None]
        assert len(occupied) == (130 if view == 'withheld' else 131)
        assert dict(occupied) == expected
        assert confirmed.read(query) == expected.get(query)
        assert confirmed.read(control) == b'1:2.0+deb1u1'
        assert confirmed.read(other) == b'1:2.0+deb2u1'
    return view_changes


def check(output):
    codec = ObservationCodec(bookworm.BookwormCodec())
    assert codec.codec.record_bytes == 227
    compared = Counter()
    changed = Counter()
    sequence_digest = sha256()
    for alternate in (TRIXIE, BOOKWORM):
        for seed in FIXTURE_SEEDS:
            for view, modifications in simulate(codec, seed, alternate, sequence_digest).items():
                compared[alternate.decode('ascii')] += 1
                changed[view] = max(changed[view], modifications)
    assert sum(compared.values()) == 2*len(FIXTURE_SEEDS)*len(VIEW_NAMES)
    summary = {
        'protocol': 'kam-generated-mixed-debian-bookworm-five-view-wire-v1',
        'scope': 'Generated fixtures only. No natural transcripts, source family choices, queries, or model scores.',
        'fixture_count': 2*len(FIXTURE_SEEDS),
        'views_compared_by_selected_alternate': dict(compared),
        'observation_events_per_view': 132,
        'bytes_per_padded_event': OBSERVATION_BYTES,
        'retained_bytes': CAPACITY*codec.codec.record_bytes,
        'all_views_have_fixed_identical_prefix_suffix_and_query_within_fixture': True,
        'exact_typed_map_restored_after_every_view': True,
        'both_same_name_alternate_values_preserved_in_every_view': True,
        'maximum_changed_bytes_by_view': dict(changed),
        'generated_writer_and_query_wire_commitment_sha256': sequence_digest.hexdigest(),
        'source_sha256': {name: sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
                          for name in ('bookworm_codec','debian_revision_codec','delete_adapter')},
        'fixture_code_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(summary, indent=2, sort_keys=True)+'\n')
    print(f'Verified {sum(compared.values())} generated fixed-envelope and mixed-codename views.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    check(cli.parse_args().output)
