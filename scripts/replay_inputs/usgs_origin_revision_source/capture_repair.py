"""Use the one prospectively widened byte ceiling for the same sentinel."""
from argparse import ArgumentParser
import json
from pathlib import Path
import os

import source_pilot as base

SLOT = 'sentinel-superseded'


def run(repair, plan, work):
    assert repair['public_as_of_publication_clock_precondition_unchanged']
    assert plan['requests']['maximum_total_response_bytes'] == repair['maximum_total_response_bytes_unchanged']
    previous = base.Reader.get

    def with_sentinel_ceiling(self, parameters, ceiling, slot):
        remaining = self.limits['maximum_total_response_bytes'] - self.bytes
        if slot == SLOT:
            assert ceiling == repair['old_sentinel_maximum_bytes']
            ceiling = repair['new_sentinel_maximum_bytes']
        assert remaining > 0
        return previous(self, parameters, min(ceiling, remaining), slot)

    base.Reader.get = with_sentinel_ceiling
    base.run(plan, work)


if __name__ == '__main__':
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    plan_bytes = (base.HERE / 'protocol.json').read_bytes()
    fix = json.loads((base.HERE / 'transport-repair.json').read_bytes())
    assert base.sha(plan_bytes) == fix['original_protocol_sha256'] == base.PIN
    assert base.sha(Path(base.__file__).read_bytes()) == fix['original_source_program_sha256']
    args.work.mkdir(mode=0o700)
    run(fix, json.loads(plan_bytes), args.work)
