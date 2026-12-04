"""Move replay rows into the persisted JSON key space before exact comparison."""

import json


def exact_replay_rows(encoder, fresh, issued):
    """Compare exact canonical bytes after making numeric keys JSON strings."""
    return encoder(json.loads(encoder(fresh))) == encoder(issued)
