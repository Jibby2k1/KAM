"""Fixed-B8 E399 set decoding through the pinned E314 forward."""

from dataclasses import dataclass, field
from math import isfinite
from random import Random
from time import monotonic

from sets_e399 import ANSWER, BATCH, BOS, CAP, CLOSE, COMMA, EMPTY, IDS, OPEN, WIDTHS, State, path_for, require

VOCAB = 128256
MAX_FORWARDS = 65
CODEBOOK_FIELDS = {
    "answer_suffix", "bos_token_id", "close_token_id", "comma_token_id", "empty_token_id",
    "id_token_ids", "open_token_id",
}


def columns(codebook):
    if isinstance(codebook, dict):
        require(codebook.keys() == CODEBOOK_FIELDS and codebook["answer_suffix"] == ANSWER
                and codebook["bos_token_id"] == BOS, "TORQUE codebook metadata differs")
        codebook = (codebook["empty_token_id"], codebook["open_token_id"], codebook["close_token_id"],
                    codebook["comma_token_id"], *codebook["id_token_ids"])
    codebook = tuple(codebook)
    require(len(codebook) == IDS + 4 and codebook[:4] == (EMPTY, OPEN, CLOSE, COMMA)
            and all(type(t) is int and 0 <= t < VOCAB for t in codebook)
            and len(set(codebook)) == len(codebook), "TORQUE codebook order or token IDs differ")
    return codebook


def pack_b8(torch, rows, width, pad_token_id, device):
    require(width in WIDTHS and 1 <= len(rows) <= BATCH
            and type(pad_token_id) is int and 0 <= pad_token_id < VOCAB, "invalid TORQUE fixed batch")
    require(all(type(row) is dict and row.keys() == {"ordinal", "tokens", "positions"}
                and type(row["ordinal"]) is int and row["ordinal"] >= 0
                and type(row["positions"]) is int and 1 <= row["positions"] <= IDS
                and type(row["tokens"]) is list and 3 <= len(row["tokens"]) <= width
                and all(type(token) is int and 0 <= token < VOCAB for token in row["tokens"])
                and row["tokens"][0] == BOS and row["tokens"][-len(ANSWER):] == ANSWER for row in rows),
            "invalid TORQUE reader wire row")
    require(len({row["ordinal"] for row in rows}) == len(rows), "duplicate TORQUE input ordinal")
    physical = [*rows, *([rows[0]] * (BATCH-len(rows)))]
    valid = [[False] * (width-len(row["tokens"])) + [True] * len(row["tokens"]) for row in physical]
    ids = [[pad_token_id] * (width-len(row["tokens"])) + row["tokens"] for row in physical]
    return (torch.tensor(ids, dtype=torch.long, device=device),
            torch.tensor(valid, dtype=torch.bool, device=device))


def synchronize(torch, device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def normalized_scores(torch, logits, index):
    require(tuple(logits.shape) == (BATCH, VOCAB) and logits.dtype is torch.float32
            and logits.device == index.device, "unexpected E314 next-token score tensor")
    return logits.index_select(1, index)


def inspect_cache(stack, past, width):
    require(past is not None and past.get_seq_length() == width, "backbone cache length or step differs")
    for adapter in stack.modules:
        if adapter.arm == "dot":
            require(adapter.cache is not None and
                    all(item.size(0) == BATCH and item.size(-2) == width for item in adapter.cache),
                    "dot adapter cache width or B8 lane count differs")


def advance(torch, mask, values):
    token = torch.tensor(values, dtype=torch.long, device=mask.device).unsqueeze(1)
    return token, torch.cat((mask, torch.ones_like(token, dtype=torch.bool)), dim=1)


@dataclass
class Lane:
    state: State
    path: list = field(default_factory=list)
    selected: list = field(default_factory=list)
    recommendations: list = field(default_factory=list)

    def step(self, candidate_scores, force):
        optimal = self.state.choice(candidate_scores)
        self.recommendations.append(optimal)
        chosen = optimal if force is None else force[len(self.path)]
        self.state.append(chosen)
        self.path.append(chosen)
        self.selected.append(chosen)
        if self.state.phase == "separator" and self.state.legal() == (2,):
            self.state.append(2)
            self.path.append(2)
        return chosen


def _decode(torch, model, stack, next_logits, rows, width, pad_token_id, codebook, *,
            use_cache, device, forced_sets=None, audit=False):
    index = torch.tensor(codebook, dtype=torch.long, device=device)
    prompt, mask = pack_b8(torch, rows, width, pad_token_id, device)
    lanes = [Lane(State(row["positions"])) for row in rows]
    if forced_sets is not None:
        require(len(forced_sets) == len(rows)
                and all(len(values) <= CAP and tuple(sorted(set(values))) == tuple(values)
                        and all(type(x) is int and 1 <= x <= row["positions"] for x in values)
                        for row, values in zip(rows, forced_sets, strict=True)), "invalid generated forced set")
        expected_paths = [path_for(values) for values in forced_sets]
    else:
        expected_paths = [None] * len(rows)
    tokens = prompt
    past = None
    retained_bits = []
    stack.reset()
    try:
        for forward in range(1, MAX_FORWARDS+1):
            logits, carry = next_logits(model, stack, tokens, mask, cached=past, use_cache=use_cache)
            if use_cache:
                inspect_cache(stack, carry, mask.size(1))
                past = carry
            else:
                require(carry is None, "uncached reference returned past KV")
            candidate = normalized_scores(torch, logits, index)
            if audit:
                retained_bits.append(candidate.view(torch.int32).tolist())
            scores = candidate.tolist()
            emitted = [CLOSE] * BATCH
            for i, (lane, expected) in enumerate(zip(lanes, expected_paths, strict=True)):
                if lane.state.phase != "done":
                    column = lane.step(scores[i], expected)
                    emitted[i] = codebook[column]
            if all(lane.state.phase == "done" for lane in lanes):
                break
            token, mask = advance(torch, mask, emitted)
            tokens = token if use_cache else torch.cat((tokens, token), dim=1)
        require(all(lane.state.phase == "done" for lane in lanes), "TORQUE set exceeds forward cap")
    finally:
        stack.reset()
    output = []
    for row, lane, expected in zip(rows, lanes, expected_paths, strict=True):
        require(tuple(lane.path) == path_for(lane.state.positions)
                and (expected is None or tuple(lane.path) == expected), "TORQUE path is not canonical")
        output.append({"ordinal": row["ordinal"], "positions": list(lane.state.positions),
                       "token_path": [codebook[c] for c in lane.path],
                       "saturated": len(lane.state.positions) == CAP})
    summary = {"rows": output, "first_actions": [codebook[lane.selected[0]] for lane in lanes], "forwards": forward}
    return summary, retained_bits, [lane.recommendations for lane in lanes]


def decode_batch(torch, model, stack, next_logits, rows, width, pad_token_id, codebook, *,
                 use_cache=True, device="cuda"):
    """Decode original ordinals in order; keep physical B8 even when rows finish."""
    summary, _, _ = _decode(torch, model, stack, next_logits, rows, width, pad_token_id, columns(codebook),
                             use_cache=use_cache, device=device)
    return summary


def generated_rows(width):
    require(width in WIDTHS, "invalid generated width")
    rng = Random(399241 + width)
    sizes = (width, width-1, width-4, width-9, width//2, width//2+3, width//3, width//3+2)
    maxima = (1, 2, 6, 31, 32, 64, 128, 256)
    return [{"ordinal": i, "tokens": [BOS, *(rng.randrange(1000, 10000) for _ in range(size-3)), *ANSWER],
             "positions": maximum}
            for i, (size, maximum) in enumerate(zip(sizes, maxima, strict=True))]


def _forced_clock(torch, model, stack, next_logits, rows, width, pad_token_id, codebook, device):
    """Force 65 forwards including one unscored closing state at the cap."""
    require(len(rows) == BATCH, "force timing requires physical B8 inputs")
    expected = path_for(tuple(range(1, CAP + 1)))
    require(len(expected) == MAX_FORWARDS, "forced canonical long set length changed")
    synchronize(torch, device)
    start = monotonic()
    stack.reset()
    past = None
    try:
        index = torch.tensor(codebook, dtype=torch.long, device=device)
        tokens, mask = pack_b8(torch, rows, width, pad_token_id, device)
        states = [State(IDS) for _ in rows]
        for counter, fixed in enumerate(expected, 1):
            logits, past = next_logits(model, stack, tokens, mask, cached=past, use_cache=True)
            inspect_cache(stack, past, mask.size(1))
            candidates = normalized_scores(torch, logits, index).tolist()
            for state, scores in zip(states, candidates, strict=True):
                legal = state.legal()
                require(fixed in legal and all(isfinite(scores[c]) for c in legal),
                        "invalid forced set score or successor")
                state.append(fixed)
            if counter < MAX_FORWARDS:
                tokens, mask = advance(torch, mask, [codebook[fixed]] * BATCH)
        require(all(state.phase == "done" and state.positions == tuple(range(1, CAP+1)) for state in states),
                "forced long path or final close differs")
        synchronize(torch, device)
        elapsed = monotonic()-start
    finally:
        stack.reset()
    require(isfinite(elapsed) and elapsed > 0, "invalid synchronized forced batch duration")
    return {"seconds": elapsed, "forwards": counter, "physical_batch": BATCH}


def time_forced_batch(torch, model, stack, next_logits, width, pad_token_id, codebook, *, device="cuda"):
    """Worst-length cached timing using independent full-width generated carriers."""
    rows = generated_rows(width)
    for row in rows:
        row["tokens"] = [row["tokens"][0], *([row["tokens"][1]] * (width-3)), *ANSWER]
        row["positions"] = IDS
    return _forced_clock(torch, model, stack, next_logits, rows, width, pad_token_id, columns(codebook), device)


def qualify_generated(torch, model, stack, next_logits, widths, pad_token_id, codebook, *, device="cuda"):
    """Check all admitted widths on ragged, true-greedy and deterministic paths."""
    book = columns(codebook)
    widths = tuple(widths)
    require(bool(widths) and widths == tuple(w for w in WIDTHS if w in widths), "bad generated width roster")
    receipts = []
    preset = ((), (1,), (2,6), (1,3,30), (2,32), (1,63), (3,7), (1,128,256))
    for width in widths:
        rows = generated_rows(width)

        def trial(cache, forced=None):
            return _decode(torch, model, stack, next_logits, rows, width, pad_token_id, book,
                           use_cache=cache, device=device, forced_sets=forced, audit=True)

        cached, cached_bits, _ = trial(True)
        repeated, repeat_bits, _ = trial(True)
        full, full_bits, _ = trial(False)
        scripted_cache, _, proposed_cache = trial(True, preset)
        scripted_full, _, proposed_full = trial(False, preset)
        wanted = [[book[c] for c in path_for(row)] for row in preset]
        timing = [time_forced_batch(torch, model, stack, next_logits, width, pad_token_id, book, device=device)
                  for _ in range(3)]
        receipt = {
            "width": width, "generated_prompt_lengths": [len(row["tokens"]) for row in rows],
            "first_action_exact": cached["first_actions"] == full["first_actions"],
            "complete_path_exact": cached == full,
            "cached_repeat_exact": cached == repeated and cached_bits == repeat_bits,
            "first_prefill_candidates_bitwise_equal": cached_bits[0] == full_bits[0],
            "forced_path_exact": scripted_cache == scripted_full
                                 and [row["token_path"] for row in scripted_cache["rows"]] == wanted,
            "forced_shared_history_greedy_actions_exact": proposed_cache == proposed_full,
            "budget_calibration": timing[1:],
        }
        receipts.append(receipt)
    gates = ("first_action_exact", "complete_path_exact", "cached_repeat_exact", "forced_path_exact")
    return {"widths": receipts, "passed": all(row[key] for row in receipts for key in gates)}
