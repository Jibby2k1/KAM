"""Test fixed-layout replay and separation with invented token streams."""

from collections import Counter

import numpy as np
import torch

from fit_probe_layout import AGES, BATCHES, ROLE_BATCHES, ROLES, WIDTH, layout, select_windows


def main():
    streams = tuple(np.arange(300_000, dtype=np.uint32) + domain * 1_000_000 for domain in range(3))
    generator = torch.Generator().manual_seed(731202)
    old = [torch.randint(0, len(tokens) - 512, (256, count), generator=generator).numpy()
           for tokens, count in zip(streams, (4, 2, 2), strict=True)]
    assert all(np.array_equal(a, b) for a, b in zip(old, layout(streams, 731201), strict=True))
    plan = tuple(np.arange(AGES[-1] * count).reshape(-1, count) * (WIDTH + 1) for count in BATCHES)
    streams = tuple(np.arange(600_000, dtype=np.uint32) + domain * 1_000_000 for domain in range(3))
    expected = select_windows(streams, plan, 731201)
    replay = select_windows(tuple(tokens.copy() for tokens in streams), plan, 731201)
    assert list(expected) == list(replay) == list(ROLES)
    for role in ROLES:
        result = expected[role]
        assert result.shape == (ROLE_BATCHES, sum(BATCHES), WIDTH + 1) and result.dtype == np.int64
        assert np.array_equal(result, replay[role])
        expected_domain = Counter(dict(zip(range(3), BATCHES, strict=True)))
        assert all(Counter(batch[:, 0] // 1_000_000) == expected_domain for batch in result)
    concatenated = np.concatenate(list(expected.values()))
    assert len(set(concatenated.flatten().tolist())) == concatenated.size
    # Duplicates across streams fail even when their source intervals differ.
    repeated = (streams[0], streams[0], streams[0])
    try:
        select_windows(repeated, plan, 731201)
    except ValueError as exc:
        assert "two disjoint" in str(exc)
    else:
        raise AssertionError("duplicated domains passed the exact window gate")
    print("Training RNG replay, intact batch balance, role separation and duplicate stop passed.")


if __name__ == "__main__":
    main()
