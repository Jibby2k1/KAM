"""Build a read-only source-library overlay for one missing compiled Mathlib module."""
from pathlib import Path
import sys


def make_overlay(base, overlay, module_path):
    relative = Path(module_path)
    old, new = base, overlay
    for descent in relative.parts:
        new.mkdir(exist_ok=True)
        for sibling in old.iterdir():
            if sibling.name != descent:
                (new / sibling.name).symlink_to(sibling, target_is_directory=sibling.is_dir())
        old, new = old / descent, new / descent
    return new


if __name__ == "__main__":
    root, output = map(Path, sys.argv[1:3])
    make_overlay(root, output, "Mathlib/LinearAlgebra/Matrix/SchurComplement.olean")
