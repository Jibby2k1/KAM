"""Score one native NQ matched-dose case in memory at the audited block-16 cut."""

from itertools import product
import math

import torch

from capture_native_endpoints import CROSS_FOR_HOST, GROUPS
from cube_hooks import HOST_CORNERS
from matched_source_dose_fp64 import DENOMINATOR, match_dose
from run_component_case import _check_case, _plan
from run_upstream_stock import HIDDEN, SITE_INDEX, NativeLikelihood, answer_likelihood
from source_components import SourceComponentExchange, matching_words
from span_exchange import Bank, HOSTS, SpanExchange, require, same_words, select_rows
from summarize_feasibility import MIN_COSINE, RELATIVE_LIMIT, ray_failures


DIRECTIONS = ("x", "u")
DOSES = ("low", "high")
EDIT_ORDER = tuple(product(GROUPS, HOSTS, DIRECTIONS, DOSES))
BASE_FORWARDS = 2 + 2 + len(EDIT_ORDER)
EXTRA_CANARY_FORWARDS = 2


def _exact(values, keys):
    return type(values) is dict and set(values) == set(keys)


def _check_targets(targets):
    require(_exact(targets, DOSES)
            and all(type(value) is float and math.isfinite(value) and value > 0 for value in targets.values())
            and targets["high"] == 2. * targets["low"], "expected the two precommitted common RMS doses")


def _check_banks(banks, positions, hidden):
    require(_exact(banks, GROUPS), "preflight CPU BF16 bank groups changed")
    for group in GROUPS:
        group_positions, _ = positions.within(group)
        require(_exact(banks[group], HOSTS), "preflight CPU BF16 bank hosts changed")
        for cells in banks[group].values():
            require(_exact(cells, ("stock", *DIRECTIONS)), "preflight CPU BF16 endpoint lanes changed")
            require(all(isinstance(tensor, torch.Tensor) and tensor.layout == torch.strided
                        and tensor.device.type == "cpu" and tensor.dtype == torch.bfloat16
                        and tensor.shape == (len(group_positions), hidden)
                        and bool(torch.isfinite(tensor).all()) for tensor in cells.values()),
                    "preflight CPU BF16 words lost native source-bank shape or dtype")


def _solve(banks, targets):
    result = {}
    for group in GROUPS:
        for host in HOSTS:
            cells = banks[group][host]
            rows = cells["stock"].shape[0]
            factor = math.sqrt(rows)
            pairs = {dose: match_dose(cells["stock"], cells["x"], cells["u"], targets[dose] * factor,
                                     min_cosine=MIN_COSINE, atol=0., rtol=RELATIVE_LIMIT)
                     for dose in DOSES}
            for direction in DIRECTIONS:
                rays = {dose: getattr(pairs[dose], direction) for dose in DOSES}
                for dose, ray in rays.items():
                    require(not ray_failures(ray, targets[dose]) and ray.words.shape == cells["stock"].shape
                            and ray.words.device == cells["stock"].device and ray.selected is not None
                            and 0 < ray.selected.numerator <= DENOMINATOR and ray.full_frobenius is not None,
                            "a fixed common-dose source ray failed its registered physical screen")
                    result[group, host, direction, dose] = ray
                require(not same_words(rays["low"].words, rays["high"].words),
                        "the low and high source doses issued the same BF16 words")
    return result


def _endpoints(banks, positions):
    planned, _ = _plan(banks, positions)
    replay = {}
    for group in GROUPS:
        _, local = positions.within(group)
        replay[group] = {}
        for host in HOSTS:
            stock = select_rows(banks[host].outgoing, local).cpu()
            require(same_words(stock, planned[group][HOST_CORNERS[host]]),
                    "stock source rows differ from their BF16 same-host diagonal")
            replay[group][host] = {"stock": stock.squeeze(0), **{
                component: planned[group][corner].squeeze(0) for component, corner in CROSS_FOR_HOST[host].items()
            }}
    return replay


def _verify_replay(got, expected):
    require(all(same_words(got[group][host][source], expected[group][host][source])
                for group, host, source in product(GROUPS, HOSTS, ("stock", *DIRECTIONS))),
            "fresh full-score prefill did not exactly replay all sealed CPU BF16 endpoints")


def _group_bank(base, source_positions, group, words):
    _, local = source_positions.within(group)
    expected_shape = (len(local), base.rows.shape[-1])
    require(words.dtype == torch.bfloat16 and words.shape == expected_shape and words.device.type == "cpu",
            "planned dose does not match its nominated source group")
    patched_rows = base.rows.clone()
    indices = torch.tensor(local, dtype=torch.long, device=patched_rows.device)
    patched_rows.index_copy_(1, indices, words.unsqueeze(0).to(device=patched_rows.device))
    require(same_words(select_rows(patched_rows, local).squeeze(0).cpu(), words),
            "copying the planned dose to native storage changed a BF16 word")
    return Bank(base.layout, patched_rows, None)


@torch.inference_mode()
def run_case(case, ordinal, targets_rms, *, embedding, adapter, hidden, score, expected_banks=None, canary=False):
    """Use the original dense attention path and edit one outgoing source group per run."""
    _check_case(case, ordinal, None, True, canary)
    _check_targets(targets_rms)
    if expected_banks is not None:
        _check_banks(expected_banks, case.positions, hidden)
        planned_doses = _solve(expected_banks, targets_rms)
    spans = SpanExchange(embedding, adapter, case.positions, hidden)
    exchange = SourceComponentExchange(adapter, case.positions, hidden)
    width = case.width
    target = case.row["target"]
    forwards = 0

    def observe(host):
        nonlocal forwards
        result = score(case.row["views"][host].copy(), target.copy())
        forwards += 1
        require(isinstance(result, NativeLikelihood) and result.words.shape == (len(target),)
                and result.words.dtype == torch.float32 and bool(torch.isfinite(result.words).all())
                and bool((result.words <= 0).all()), "the original target score is not an aligned finite FP32 likelihood")
        return result

    stock_scores, stock_components, stock_banks = {}, {}, {}
    for host in HOSTS:
        with spans.installed(width), exchange.installed(width):
            stock_scores[host] = observe(host)
        component = exchange.last
        bank = spans.banks["post_block16"]
        require(same_words(bank.rows, component.outgoing), "the two passive block-16 observations differ")
        stock_components[host], stock_banks[host] = component, bank

    replay = _endpoints(stock_components, case.positions)
    if expected_banks is None:
        planned_doses = _solve(replay, targets_rms)
    else:
        _verify_replay(replay, expected_banks)

    if canary:
        for host in HOSTS:
            plain = observe(host)
            require(same_words(plain.words, stock_scores[host].words), "unhooked and passive stock likelihood words differ")

    def edit(host, group, donor):
        # Register the checked true-host Q/K/V → add observer first.
        # The later span hook sees that original output and splices only specified post-add rows.
        with exchange.installed(width, reference=stock_components[host]), spans.installed(
                width, cut="post_block16", group=group, host=stock_banks[host], donor=donor):
            value = observe(host)
        require(matching_words(exchange.last, stock_components[host]) and spans.audit is not None
                and exchange.issued_rows is None and exchange.audit is None,
                "the true-host pipeline or final source splice was not uniquely observed")
        return value, spans.audit

    for host in HOSTS:
        self_copy, audit = edit(host, "union", stock_banks[host])
        require(audit["changed_rows"] == 0 and same_words(self_copy.words, stock_scores[host].words),
                "actual outgoing union self-copy did not preserve stock answer words")

    matched = {group: {host: {direction: {} for direction in DIRECTIONS} for host in HOSTS} for group in GROUPS}
    start = ordinal % len(EDIT_ORDER)
    for group, host, direction, dose in EDIT_ORDER[start:] + EDIT_ORDER[:start]:
        ray = planned_doses[group, host, direction, dose]
        donor = _group_bank(stock_banks[host], case.positions, group, ray.words)
        score_value, audit = edit(host, group, donor)
        original = replay[group][host]["stock"]
        row_changed = (ray.words.contiguous().view(torch.int16) != original.contiguous().view(torch.int16)).any(dim=1)
        rows, changed = original.shape[0], int(row_changed.sum())
        require(audit["row_count"] == rows and audit["changed_rows"] == changed and changed > 0,
                "the issued source displacement did not reproduce its planned row support")
        matched[group][host][direction][dose] = {
            "score": score_value.summaries(),
            "physical": {
                "target_rms": targets_rms[dose],
                "rms_row_l2": ray.rms_row_l2,
                "relative_error": ray.relative_error,
                "cosine_to_full_ray": ray.cosine_to_full_ray,
                "full_rms_row_l2": ray.full_frobenius / math.sqrt(rows),
                "numerator": ray.selected.numerator,
                "denominator": DENOMINATOR,
                "changed_rows": changed,
                "rows": rows,
                "unchanged_rows_exact": True,
                "host_pipeline_exact": True,
            },
        }

    expected = BASE_FORWARDS + EXTRA_CANARY_FORWARDS * canary
    require(forwards == expected and all(set(matched[g][h][d]) == set(DOSES) for g, h, d in
                                         product(GROUPS, HOSTS, DIRECTIONS)),
            "the complete native per-case fixed-dose schedule did not execute")
    return {
        "id": case.row["id"],
        "stock": {host: score.summaries() for host, score in stock_scores.items()},
        "matched": matched,
        "controls": {
            "native_forwards": forwards,
            "passive_stock_forwards": len(HOSTS),
            "edited_source_forwards": len(EDIT_ORDER),
            "unhooked_stock_exact_checks": EXTRA_CANARY_FORWARDS * canary,
            "post_block_union_self_word_checks": len(HOSTS),
            "cpu_native_crossed_words_exact": True,
            "dose_preflight_replayed_exact": expected_banks is not None,
        },
    }


def native_case(model, stack, mixed, case, ordinal, targets_rms, *, expected_banks, canary=False,
                device="cuda", hidden=HIDDEN):
    """Bind the admitted state to the existing unpadded multi-token score stack."""
    require(expected_banks is not None, "a native score requires exact prior endpoint-bank replay")
    return run_case(case, ordinal, targets_rms, embedding=model.model.embed_tokens,
                    adapter=stack.modules[SITE_INDEX], hidden=hidden,
                    score=lambda prompt, target: answer_likelihood(model, stack, prompt, target, mixed, device=device),
                    expected_banks=expected_banks, canary=canary)
