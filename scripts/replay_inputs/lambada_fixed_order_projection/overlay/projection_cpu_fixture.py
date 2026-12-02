"""Independent integer matrix and placement canary for the E207 CUDA scope."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def tiles(x, w):
    """Independent fixed tile simulation with exact integers."""
    rows, inputs = x.shape
    outputs = len(w)
    result = np.zeros((rows, outputs), dtype=np.int64)
    for start in range(0, inputs, 32):
        stop = min(inputs, start + 32)
        result += x[:, start:stop] @ w[:, start:stop].T
    return result


def run():
    checks = 0
    for rows in (1, 16, 17, 33, 160, 256):
        for inputs in (32, 33, 64, 65):
            x = (np.arange(rows * inputs).reshape(rows, inputs) % 9) - 4
            w = (np.arange(65 * inputs).reshape(65, inputs) % 7) - 3
            expected = x @ w.T
            wide = np.pad(x, ((15, 1), (0, 0)))
            assert np.array_equal(tiles(x, w), expected)
            assert np.array_equal(tiles(wide, w)[15:15 + rows], expected)
            assert np.array_equal(tiles(x, np.concatenate([w[:13], w[13:43], w[43:]])), expected)
            checks += 3
    return {"passed": True, "exact_integer_checks": checks, "device": "CPU",
            "method": "independent-numpy-int64-fixed-order-geometry", "cuda_compilation_validated": False}


if __name__ == "__main__":
    text = json.dumps(run(), sort_keys=True, separators=(",", ":")) + "\n"
    with Path(sys.argv[1]).open("x") as out:
        out.write(text)
    print(sha256(text.encode()).hexdigest())
