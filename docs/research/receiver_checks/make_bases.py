"""Regenerate the fixed orthogonal coordinate controls from their input seed."""
import json
import numpy as np

SEED = 6161988
D = 6


def bases():
    rng = np.random.Generator(np.random.PCG64(SEED))
    rotations = []
    for _ in range(8):
        q, r = np.linalg.qr(rng.standard_normal((D, D)))
        q = q * np.sign(r.diagonal())
        if np.linalg.det(q) < 0:
            q[:, -1] *= -1
        rotations.append(q.tolist())
    signed = np.eye(D)[:, [3, 1, 5, 0, 2, 4]] * [-1, 1, -1, -1, 1, 1]
    return {'seed':SEED, 'rotations':rotations, 'signed':signed.tolist()}


if __name__ == '__main__':
    print(json.dumps(bases(),indent=2,allow_nan=False))
