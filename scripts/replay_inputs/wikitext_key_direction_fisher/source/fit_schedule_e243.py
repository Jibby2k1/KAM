"""Boundary logic for an independent fixed-data and synchronized equal-loop-time replay."""

from dataclasses import dataclass
from math import fsum, isfinite


def need(predicate, reason):
    if not predicate:
        raise ValueError(reason)


def boundaries(config):
    cap = config['maximum_steps']
    chunk = config['chunk_steps']
    ages = config['development_ages']
    need(ages == sorted(set(ages)) and ages[0] == 0 and ages[-1] == config['fixed_data_steps'] <= cap,
         'fixed development/checkpoint topology changed')
    return sorted(set(range(0, cap + 1, chunk)) | set(ages) | {cap})


@dataclass
class TimeMatch:
    chunk: int
    time_floor: float
    time_cap: float
    candidate: tuple = None
    right_bound: tuple = None
    last_step: int = 0
    last_elapsed: float = 0.

    def observe(self, step, elapsed):
        need(step > self.last_step and elapsed > self.last_elapsed and isfinite(elapsed), 'training clock regressed')
        self.last_step, self.last_elapsed = step, elapsed
        if step % self.chunk or self.right_bound is not None:
            return False
        if elapsed > self.time_cap:
            need(self.candidate is not None, 'no regular snapshot in the matched time range')
            self.right_bound = (step, elapsed)
            need(self.right_bound[0] == self.candidate[0] + self.chunk, 'time snapshots do not bracket neighboring chunks')
            return False
        if elapsed >= self.time_floor:
            self.candidate = (step, elapsed)
            return True
        return False

    def elapsed_registry(self, intervals, fit_data_step):
        need(self.right_bound is not None and self.candidate is not None, 'maximum steps failed to seal the right bound')
        need(any(row['through'] == fit_data_step for row in intervals), 'fixed-data checkpoint was not observed')
        need(fsum(row['optimizer_loop_s'] for row in intervals) == self.last_elapsed, 'optimizer-loop clock arithmetic differs')
        return {'last_complete_time_step': self.candidate[0], 'matched_optimizer_loop_s': self.candidate[1],
                'next_complete_time_step': self.right_bound[0], 'next_optimizer_loop_s': self.right_bound[1],
                'full_elapsed_optimizer_loop_s': self.last_elapsed}
