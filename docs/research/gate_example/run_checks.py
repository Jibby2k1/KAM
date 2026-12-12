"""Run the five deterministic, self-contained CPU checks together."""
import sys

import torch

import test_cross
import test_fisher
import test_fit
import test_optim
import test_schedule


def main():
    if not __debug__:
        sys.exit("Run without -O or PYTHONOPTIMIZE. Assertions are part of this suite.")
    torch.set_num_threads(1)
    for title, check in (
        ("Gate fit, calibration and grouped scores", test_fit.check),
        ("Memory and gate interventions", test_cross.test),
        ("Log normalizers and full-law information", test_fisher.test),
        ("Matched step sizes and independent Adam", test_optim.run),
        ("Movement schedule replay", test_schedule.check),
    ):
        print(f"\n{title}")
        check()
    print("\nAll five generated CPU checks passed.")


if __name__ == "__main__":
    main()
