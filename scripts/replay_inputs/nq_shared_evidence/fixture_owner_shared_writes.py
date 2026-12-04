"""Invented stock rows and adapter parameters verify private extraction only."""
from itertools import product

import numpy as np
import torch

from fixture_feasibility import generated_captures
import owner_shared_writes as owner


def probe_extraction():
    torch.set_num_threads(1)
    rows = [{"id": f"{index:064x}", "prompt_width": 2050 if index < 26 else 4190,
             "receiver": 12, "target": [10]} for index in range(52)]
    assert owner.gate.STOCK_WORLDS == ("intact", "removed", "sham")
    records = generated_captures(rows)
    bands = tuple(owner.gate.ARMS)
    ages = tuple(owner.gate.AGES)
    for index, record in enumerate(records):
        distinct = {}
        for world_idx, (world, source) in enumerate(record["worlds"].items()):
            substitute = source["up"].clone()
            substitute[1] = world_idx + 1
            substitute[2] = index
            distinct[world] = {**source, "up": substitute, "outgoing": substitute}
        record["worlds"] = distinct

    native = {}
    for fit, arm, age in product(owner.gate.SEEDS, bands, ages):
        matrix = torch.zeros((owner.HIDDEN, owner.WIDTH), dtype=torch.float32)
        matrix[0, 0] = .23456
        matrix[1, 0] = fit / 1_000_000
        bank = native.setdefault(fit, {})
        bank[arm, age] = ({f"{owner.SITE_INDEX}.up.weight": matrix}, None)

    result = owner.build_capsule(rows, dict.fromkeys(owner.gate.SEEDS, records), native)
    assert result["up_writes"].shape == (3, 2, 2, 52, 3, 4096)
    assert result["up_effective"].shape == result["up_checkpoint"].shape == (3, 2, 2, 4096, 64)
    np.testing.assert_array_equal(result["up_writes"][1, 0, 1, 10, :, 1], [1, 2, 3])
    assert result["up_writes"][2, 1, 0, 0, 2, 2] == 104
    exact = native[731201][bands[0], ages[0]][0][f"{owner.SITE_INDEX}.up.weight"]
    rounded = exact.to(torch.bfloat16).float()
    np.testing.assert_array_equal(result["up_effective"][0, 0, 0], rounded.numpy())
    np.testing.assert_array_equal(result["up_checkpoint"][0, 0, 0], exact.numpy())
    assert not np.array_equal(result["up_effective"][0, 0, 0], result["up_checkpoint"][0, 0, 0])
    assert set(result) == {"up_writes", "up_effective", "up_checkpoint", "ids", "widths",
                           "fits", "arms", "ages", "worlds"}
    try:
        owner.checkpoint_matrices({f"{owner.SITE_INDEX}.up.weight": exact,
                                   f"{owner.SITE_INDEX}.up.bias": torch.zeros(owner.HIDDEN)})
    except ValueError as problem:
        assert "geometry" in str(problem)
    else:
        raise AssertionError("an invented up bias was accepted")


if __name__ == "__main__":
    probe_extraction()
    print("Invented authenticated-schema extraction preserved all role, axis, precision and fit identities.")
