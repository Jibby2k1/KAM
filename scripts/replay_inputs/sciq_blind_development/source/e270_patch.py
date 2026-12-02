"""Apply a checked optional selected-pair capture to the exact E270 source."""

from pathlib import Path
from hashlib import sha256

BASE_SHA = '8fa7908ff331f574ab98388554734e453f46340297004018da0d391a97d27c95'


def replay_selection(module_path):
    raw = module_path.read_bytes()
    if sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError('E270 evidence Python identity changed')
    original = raw.decode()
    source = original[original.index('def evaluate_role('):original.index('def main():')]
    changes = (
        ('    by_owner=defaultdict(dict)\n', '    by_owner=defaultdict(dict)\n    chosen_source={}\n'),
        ('                    row_choice[donor.component]=edge\n',
         '                    row_choice[donor.component]=edge\n'
         '                    chosen_source[owner,donor.component]=i,original,donor.text\n'),
        ("    return {'screen_counts':",
         "    selected={owner:(donor,chosen_source[owner,donor]) for owner,(donor,row) in found.items()\n"
         "              if str(chosen_source[owner,donor][0])==row}\n"
         "    need(len(selected)==len(found),'retained evidence identity diverged from exact E270 matching')\n"
         "    return selected, {'screen_counts':"),
    )
    for before, after in changes:
        if source.count(before) != 1:
            raise ValueError('unidentified E270 capture point')
        source = source.replace(before,after)
    return source
