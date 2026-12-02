"""Train-only CPU lexical diagnostics for the SciTail author development roles."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import stat
import sys
import warnings

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

import e283_source as source

E283_CODE_SHA = "5fca05109225722cee78cc072d8f069a5b5902c6c2839fe4c33e9dfa9a017553"
BOOTSTRAP_REPLICATES = 4000
ROLES = ("train", "dev")
MEASURES = ("balanced_accuracy", "entailment_recall", "neutral_recall",
            "accuracy", "nll", "brier", "ece_5_equal_width")


class DiagnosticError(Exception):
    pass


def check(condition, code):
    if not condition:
        raise DiagnosticError(code)


@lru_cache(maxsize=60000)
def tokens(text):
    return tuple(source.WORDS.findall(text))


def negated(token):
    return token in {"no", "not", "never", "neither", "nor", "none", "without"} or token.endswith(("n't", "n’t"))


@lru_cache(maxsize=60000)
def surface(text):
    word_tokens = tokens(text)
    length = len(word_tokens)
    denominator = max(1, length)
    punctuation = sum(1 for char in text if not (char.isalnum() or char.isspace()))
    return (
        math.log1p(length), math.log1p(len(text)), len(set(word_tokens)) / denominator,
        sum(token.isnumeric() for token in word_tokens) / denominator,
        sum(map(negated, word_tokens)) / denominator, punctuation / max(1, len(text)),
    )


def share(left, right):
    return len(left & right) / max(1, len(right))


def overlap(premise, hypothesis):
    premise_words, hypothesis_words = tokens(premise), tokens(hypothesis)
    p, h = set(premise_words), set(hypothesis_words)
    pgrams = set(zip(premise_words, premise_words[1:]))
    hgrams = set(zip(hypothesis_words, hypothesis_words[1:]))
    lengths = (len(premise_words), len(hypothesis_words))
    return (
        share(p & h, p | h), share(p, h), share(h, p),
        share(pgrams & hgrams, pgrams | hgrams),
        float(any(map(negated, p)) == any(map(negated, h))),
        min(20.0, max(lengths) / max(1, min(lengths))),
        share(pgrams, hgrams),
    )


def features(row):
    return (*overlap(row.premise, row.hypothesis), *surface(row.premise))


def lineage_label(origins):
    key = source.lineage(origins)
    return key if key in {"sciq_only", "non_sciq_only"} else "mixed_or_unresolved"


@dataclass(frozen=True)
class Attached:
    row: source.Row
    component: int
    lineage: str
    clean_component: bool


@dataclass(frozen=True)
class Pair:
    ent: Attached
    neu: Attached

    @property
    def component(self):
        return self.ent.component

    @property
    def lineage(self):
        return lineage_label(self.ent.row.origin | self.neu.row.origin)

    @property
    def clean_component(self):
        return self.ent.clean_component


def obtain_inputs(path):
    check(hashlib.sha256(Path(source.__file__).read_bytes()).hexdigest() == E283_CODE_SHA,
          "e283_source_implementation_changed")
    archive_stat = path.stat()
    check(archive_stat.st_uid == os.getuid() and stat.S_IMODE(archive_stat.st_mode) == 0o600,
          "source_archive_must_be_owner_only")
    blob = path.read_bytes()
    check(hashlib.sha256(blob).hexdigest() == source.SHA, "wrong_source_archive")
    native, _, _, _ = source.read_role_rows(blob)
    groups = source.memberships(native, full=True)
    check(len(groups) == 1478 and max(map(len, groups)) == 193, "e283_exact_graph_shape_changed")
    scopes = {role: [] for role in ROLES}
    for number, group in enumerate(groups):
        role_set = {native[index].role for index in group}
        if len(role_set) != 1:
            continue
        role = next(iter(role_set))
        if role not in scopes:
            continue
        clean = all(source.lineage(native[index].origin) == "non_sciq_only" for index in group)
        for index in sorted(group):
            row = native[index]
            scopes[role].append(Attached(row, number, lineage_label(row.origin), clean))
    check(sum(row.role == "train" for row in native) == 23596, "native_train_size_changed")
    check(sum(row.role == "dev" for row in native) == 1304, "native_development_size_changed")
    check(tuple(len(scopes[role]) for role in ROLES) == (21166, 760), "exclusive_counts_changed")
    check(tuple(len({entry.component for entry in scopes[role]}) for role in ROLES) == (1201, 84),
          "exclusive_graph_role_counts_changed")
    by_scope = {
        role: {
            name for item in scopes[role]
            for name in {item.row.premise, item.row.hypothesis} | item.row.questions if name
        }
        for role in ROLES
    }
    check(not (by_scope["train"] & by_scope["dev"]), "exact_text_between_role_exclusive_scopes")
    check(not ({entry.component for entry in scopes["train"]}
               & {entry.component for entry in scopes["dev"]}), "component_between_exclusive_roles")
    return scopes


def exact_sha(text):
    return hashlib.sha256(text.encode()).digest(), text


def pairs_for_scope(rows):
    by_identity = defaultdict(list)
    for item in rows:
        by_identity[item.row.hypothesis, item.row.premise].append(item)
    by_bin = defaultdict(lambda: defaultdict(list))
    for (h, p), duplicates in by_identity.items():
        labels = {item.row.label for item in duplicates}
        if len(labels) != 1 or p == h:
            continue
        count, p_set = source.words(p)
        _, h_set = source.words(h)
        if not p_set or not h_set:
            continue
        check(len({item.component for item in duplicates}) == 1, "duplicate_pair_rows_span_components")
        first = duplicates[0]
        entry = Attached(
            source.Row(first.row.role, p, h, first.row.label,
                       frozenset().union(*(item.row.retrieval for item in duplicates)),
                       frozenset().union(*(item.row.origin for item in duplicates))),
            first.component, first.lineage, first.clean_component,
        )
        check(overlap(p, h)[0] == len(p_set.intersection(h_set)) / len(p_set.union(h_set)),
              "matched_pair_jaccard_disagrees_with_e283_token_sets")
        by_bin[h, count, source.lexical_bucket(p_set, h_set)][entry.row.label].append(entry)
    pairs = []
    for bin_key in sorted(by_bin):
        by_label = by_bin[bin_key]
        ordered = [sorted(by_label[label], key=lambda entry: exact_sha(entry.row.premise))
                   for label in source.LABELS]
        for ent, neu in zip(*ordered):
            check(ent.component == neu.component and ent.row.hypothesis == neu.row.hypothesis
                  and ent.row.premise != neu.row.premise and ent.row.role == neu.row.role
                  and (ent.row.label, neu.row.label) == source.LABELS, "invalid_natural_pair")
            pairs.append(Pair(ent, neu))
    return pairs


def vocab(texts):
    frequencies = Counter()
    for text in texts:
        frequencies.update(set(tokens(text)))
    ordered = sorted(frequencies, key=lambda token: (-frequencies[token], token))
    return {token: index for index, token in enumerate(token for token in ordered[:256]
                                                       if frequencies[token] >= 25)}


def indicators(texts, vocabulary):
    ix, jx = [], []
    for index, text in enumerate(texts):
        matches = sorted(vocabulary[token] for token in set(tokens(text)) if token in vocabulary)
        ix.extend([index] * len(matches))
        jx.extend(matches)
    return csr_matrix((np.ones(len(jx)), (ix, jx)), shape=(len(texts), len(vocabulary)))


def logistic(matrix, target, intercept=True, weights=None):
    check(len(set(target)) == 2, "fitting_labels_missing_a_class")
    model = LogisticRegression(C=0.5, solver="liblinear", max_iter=2000, tol=1e-9,
                               fit_intercept=intercept, random_state=19)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        model.fit(matrix, target, sample_weight=weights)
    check(model.classes_.tolist() == [0, 1] and np.all(np.isfinite(model.coef_)), "invalid_logistic_fit")
    return model


def fit_monotone(jaccard, labels):
    def objective(params):
        margins = params[0] + params[1] * jaccard
        residual = expit(margins) - labels
        loss = np.mean(np.logaddexp(0.0, margins) - labels * margins) + .0001 * params[1] ** 2
        grad = [np.mean(residual), np.mean(residual * jaccard) + .0002 * params[1]]
        return loss, grad
    result = minimize(objective, (0.0, 1.0), jac=True, method="L-BFGS-B",
                      bounds=((-50.0, 50.0), (0.0, 50.0)),
                      options={"gtol": 1e-10, "ftol": 1e-14})
    check(result.success and np.all(np.isfinite(result.x)) and result.x[1] >= 0.0,
          "invalid_monotone_training_fit")
    return result.x


def centered_fit(values):
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    return mean, np.where(scale > 1e-9, scale, 1)


@dataclass
class Ordinary:
    prevalence: float
    lexical: np.ndarray
    hypothesis: tuple
    premise: tuple
    joint: tuple


def y_for(rows):
    return np.asarray([entry.row.label == "entails" for entry in rows], dtype=int)


def jaccards(rows):
    return np.asarray([overlap(item.row.premise, item.row.hypothesis)[0] for item in rows])


def joint_matrix(rows):
    return np.asarray([
        (*overlap(item.row.premise, item.row.hypothesis),
         *surface(item.row.premise), *surface(item.row.hypothesis)) for item in rows
    ])


def single_arm_matrix(rows, side):
    texts = [getattr(entry.row, side) for entry in rows]
    return texts, np.asarray(list(map(surface, texts)))


def arm_predict(bundle, rows, side):
    words_used, center, scale, learner = bundle
    texts, numeric = single_arm_matrix(rows, side)
    matrix = hstack((csr_matrix((numeric - center) / scale), indicators(texts, words_used)), format="csr")
    return learner.decision_function(matrix)


def fit_ordinary(rows):
    check({entry.row.role for entry in rows} == {"train"}, "nontraining_ordinary_fit_input")
    ys = y_for(rows)
    arms = {}
    for side in ("hypothesis", "premise"):
        texts, numeric = single_arm_matrix(rows, side)
        dictionary = vocab(texts)
        center, scale = centered_fit(numeric)
        matrix = hstack((csr_matrix((numeric - center) / scale), indicators(texts, dictionary)), format="csr")
        arms[side] = dictionary, center, scale, logistic(matrix, ys)
    joint = joint_matrix(rows)
    center, scale = centered_fit(joint)
    return Ordinary(
        (int(ys.sum()) + .5) / (len(rows) + 1.0),
        fit_monotone(jaccards(rows), ys),
        arms["hypothesis"], arms["premise"],
        (center, scale, logistic((joint - center) / scale, ys)),
    )


def ordinary_predict(model, rows):
    check({entry.row.role for entry in rows} == {"dev"}, "nondevelopment_ordinary_score_input")
    jaccard = jaccards(rows)
    center, scale, learner = model.joint
    named = {
        "intercept_class_majority": np.full(len(rows), model.prevalence),
        "deterministic_jaccard": np.clip(jaccard, .01, .99),
        "train_calibrated_jaccard": expit(model.lexical[0] + model.lexical[1] * jaccard),
        "hypothesis_only": expit(arm_predict(model.hypothesis, rows, "hypothesis")),
        "premise_only": expit(arm_predict(model.premise, rows, "premise")),
        "joint_surface_only": expit(learner.decision_function((joint_matrix(rows) - center) / scale)),
    }
    return {name: (p, (jaccard >= .2) if name == "deterministic_jaccard" else p >= .5)
            for name, p in named.items()}


def pair_features(pairs, swap=False):
    first = [pair.neu if swap else pair.ent for pair in pairs]
    second = [pair.ent if swap else pair.neu for pair in pairs]
    return np.asarray([features(item.row) for item in first]) - np.asarray([features(item.row) for item in second])


def fit_paired(pairs):
    check({pair.ent.row.role for pair in pairs} == {"train"}, "nontraining_pair_fit_input")
    values = pair_features(pairs)
    check(np.array_equal(pair_features(pairs, swap=True), -values), "training_features_not_antisymmetric")
    rms = np.sqrt(np.mean(values ** 2, axis=0))
    scale = np.where(rms > 1e-9, rms, 1)
    fit = logistic(np.vstack([values, -values]) / scale,
                   np.repeat((1, 0), len(pairs)), intercept=False,
                   weights=np.full(2 * len(pairs), .5))
    check(np.array_equal(np.ravel(fit.intercept_), np.zeros(1)), "paired_intercept_not_zero")
    return scale, fit


def pair_predict(ordinary, paired, pairs):
    check({pair.ent.row.role for pair in pairs} == {"dev"}, "nondevelopment_pair_score_input")
    length = len(pairs)
    ent, neu = ([getattr(pair, field) for pair in pairs] for field in ("ent", "neu"))
    inputs = ent + neu
    hypo = arm_predict(ordinary.hypothesis, inputs, "hypothesis")
    premise = arm_predict(ordinary.premise, inputs, "premise")
    check(np.array_equal(hypo[:length], hypo[length:]), "hypothesis_only_pair_tie_failed")
    diffs = pair_features(pairs)
    rev_diffs = pair_features(pairs, swap=True)
    check(np.array_equal(diffs, -rev_diffs), "development_features_not_antisymmetric")
    scaled, fit = paired
    pair_margin = fit.decision_function(diffs / scaled)
    reverse_margin = fit.decision_function(rev_diffs / scaled)
    check(np.array_equal(reverse_margin, -pair_margin), "development_logits_not_antisymmetric")
    raw_lex = diffs[:, 0]
    margins = {
        "constant_order_null": np.zeros(length),
        "deterministic_jaccard_difference": 4.0 * raw_lex,
        "train_calibrated_jaccard_difference": ordinary.lexical[1] * raw_lex,
        "hypothesis_only_difference": hypo[:length] - hypo[length:],
        "premise_only_difference": premise[:length] - premise[length:],
        "train_fitted_paired_contrast": pair_margin,
    }
    for values in margins.values():
        check(np.all(np.isfinite(values)), "nonfinite_development_pair_logits")
    return margins


def count_matrix(labels, probability, decision):
    # The 22 statistics are additive over whole clusters and preserve ordinary denominators.
    check(np.all(np.isfinite(probability)) and np.all((probability >= 0) & (probability <= 1)),
          "invalid_development_probabilities")
    safe = np.clip(probability, 1.0e-12, 1.0 - 1.0e-12)
    loss = -np.where(labels == 1, np.log(safe), np.log1p(-safe))
    values = [np.ones(len(labels)), labels, 1 - labels,
              labels * decision, (1 - labels) * (1 - decision),
              loss, (probability - labels) ** 2]
    for bucket in range(5):
        members = np.minimum((probability * 5).astype(int), 4) == bucket
        values.extend([members, members * probability, members * labels])
    return np.column_stack(values).astype(float)


def metric_values(stats):
    total, pos, neg, true_pos, true_neg, loss, brier = np.moveaxis(stats[..., :7], -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        positive_rate = true_pos / pos
        negative_rate = true_neg / neg
        calibration_error = np.abs(stats[..., 8::3] - stats[..., 9::3]).sum(axis=-1) / total
        return np.stack(((positive_rate + negative_rate) / 2, positive_rate, negative_rate,
                         (true_pos + true_neg) / total, loss / total, brier / total,
                         calibration_error), axis=-1)


def sanitize(number):
    return float(number) if np.isfinite(number) else None


def summarize_matrix(values):
    summary = dict(zip(MEASURES, map(sanitize, metric_values(values.sum(axis=0)))))
    summary.update(native_probability_rows=len(values), entailment_rows=int(values[:, 1].sum()),
                   neutral_rows=int(values[:, 2].sum()))
    return summary


def paired_matrix(margin):
    # Both permutations enter calibration once and decision ties receive half credit.
    ent_first_p = expit(margin)
    probability = np.concatenate([ent_first_p, 1.0 - ent_first_p])
    label = np.repeat((1, 0), len(margin))
    decision = np.where(margin > 0, 1., np.where(margin < 0, 0., .5))
    check(np.array_equal(probability[:len(margin)] + probability[len(margin):], np.ones(len(margin))),
          "paired_probabilities_not_reciprocal")
    return count_matrix(label, probability, np.concatenate([decision, 1.0 - decision]))


def grouped_replicates(by_arm, groups, seed):
    ordered = {group: index for index, group in enumerate(sorted(set(groups)))}
    mapping = np.asarray([ordered[group] for group in groups])
    mode_weights = np.random.default_rng(seed).multinomial(len(ordered), np.full(len(ordered), 1 / len(ordered)),
                                                          size=BOOTSTRAP_REPLICATES)
    result = {}
    for name, matrices in by_arm.items():
        additive = np.zeros((len(ordered), matrices.shape[1]))
        np.add.at(additive, mapping, matrices)
        result[name] = metric_values(mode_weights @ additive)
    return result


def confidence(vector):
    valid = vector[np.isfinite(vector)]
    interval = [float(x) for x in np.percentile(valid, [2.5, 97.5])] if len(valid) else None
    return {"percentile_95_interval": interval, "undefined_replicates": len(vector) - len(valid)}


def uncertainty(by_arm, groups, comparisons, seed):
    boot = grouped_replicates(by_arm, groups, seed)
    selected = {"balanced_accuracy": 0, "nll": 4}
    return {
        "bootstrap_unit_count": len(set(groups)),
        "replicates": BOOTSTRAP_REPLICATES,
        "arm_intervals": {
            arm: {metric: confidence(values[:, column]) for metric, column in selected.items()}
            for arm, values in boot.items()
        },
        "pointwise_contrast_intervals": {
            f"{arm}_minus_{baseline}": {
                metric: confidence(boot[arm][:, column] - boot[baseline][:, column])
                for metric, column in selected.items()
            }
            for arm, baseline in comparisons
        },
    }


def slice_masks(items):
    return {
        "all": np.ones(len(items), dtype=bool),
        "sciq_only": np.asarray([entry.lineage == "sciq_only" for entry in items]),
        "non_sciq_only": np.asarray([entry.lineage == "non_sciq_only" for entry in items]),
        "mixed_or_unresolved": np.asarray([entry.lineage == "mixed_or_unresolved" for entry in items]),
        "non_sciq_whole_component_clean": np.asarray([entry.clean_component for entry in items]),
    }


def ordinary_report(predictions, entries):
    labels = y_for(entries)
    by_arm = {name: count_matrix(labels, p, decision) for name, (p, decision) in predictions.items()}
    strata = {}
    for name, mask in slice_masks(entries).items():
        if mask.any():
            strata[name] = {
                "rows": int(mask.sum()),
                "groups": len({entry.component for entry, flag in zip(entries, mask) if flag}),
                "arms": {arm: summarize_matrix(value[mask]) for arm, value in by_arm.items()}
            }
        else:
            strata[name] = {"rows": 0, "groups": 0, "arms": {}}
    comparisons = [(arm, "intercept_class_majority") for arm in ("hypothesis_only", "premise_only")]
    return {
        "strata": strata,
        "component_bootstrap": uncertainty(by_arm, [entry.component for entry in entries], comparisons, 289704),
    }


def pair_report(margins, pairs):
    by_arm = {name: paired_matrix(value) for name, value in margins.items()}
    strata = {}
    for name, mask in slice_masks(pairs).items():
        data = {"pairs": int(mask.sum()),
                "groups": len({pair.component for pair, flag in zip(pairs, mask) if flag}),
                "arms": {}}
        if mask.any():
            reciprocal = np.tile(mask, 2)
            for arm, matrix in by_arm.items():
                observed = margins[arm][mask]
                data["arms"][arm] = {
                    **summarize_matrix(matrix[reciprocal]),
                    "pair_wins": int(np.sum(observed > 0)), "pair_ties": int(np.sum(observed == 0)),
                    "pair_losses": int(np.sum(observed < 0)),
                }
        strata[name] = data
    comparisons = [("train_fitted_paired_contrast", arm)
                   for arm in ("deterministic_jaccard_difference", "constant_order_null")]
    return {
        "strata": strata,
        "component_bootstrap": uncertainty(by_arm, [pair.component for pair in pairs] * 2, comparisons, 289705),
    }


def counts(scopes, pair_scopes):
    summary = {}
    for role in ROLES:
        rows, pairs = scopes[role], pair_scopes[role]
        clean = [pair for pair in pairs if pair.clean_component]
        row_y = y_for(rows)
        lineage = {name: int(mask.sum()) for name, mask in slice_masks(rows).items()}
        pairs_lineage = {name: int(mask.sum()) for name, mask in slice_masks(pairs).items()}
        summary[role] = {
            "original_role_rows": source.EXPECTED[role],
            "source_exclusive_rows": len(rows),
            "source_exclusive_entailment_rows": int(row_y.sum()),
            "source_exclusive_neutral_rows": len(rows) - int(row_y.sum()),
            "source_exclusive_components": len({entry.component for entry in rows}),
            "strict_pairs": len(pairs),
            "strict_components": len({pair.component for pair in pairs}),
            "strict_non_sciq_clean_pairs": len(clean),
            "strict_non_sciq_clean_components": len({pair.component for pair in clean}),
            "pairs_same_single_original_question_and_answer": sum(
                len(pair.ent.row.retrieval) == 1 and pair.ent.row.retrieval == pair.neu.row.retrieval
                for pair in pairs
            ),
            "exclusive_rows_by_lineage_stratum": lineage,
            "strict_pairs_by_lineage_stratum": pairs_lineage,
        }
    return summary


def audit(path):
    scopes = obtain_inputs(path)
    pair_scopes = {role: pairs_for_scope(scopes[role]) for role in ROLES}
    coverage = counts(scopes, pair_scopes)
    checks = {
        "train": (522, 350, 54, 33),
        "dev": (13, 10, 8, 6),
    }
    keys = ("strict_pairs", "strict_components", "strict_non_sciq_clean_pairs", "strict_non_sciq_clean_components")
    for role, expected in checks.items():
        check(tuple(coverage[role][key] for key in keys) == expected, "e283_pair_denominators_changed")
        check(coverage[role]["pairs_same_single_original_question_and_answer"] == expected[0],
              "strict_pair_original_retrieval_scope_changed")
    ordinary = fit_ordinary(scopes["train"])
    paired = fit_paired(pair_scopes["train"])
    predictions = ordinary_predict(ordinary, scopes["dev"])
    margins = pair_predict(ordinary, paired, pair_scopes["dev"])
    return {
        "schema": "scitail_lexical_diagnostic_e289_v1",
        "scope": "author_development_only_exact_e283_source_components",
        "archive_sha256": source.SHA,
        "e283_graph_code_sha256": E283_CODE_SHA,
        "coverage": coverage,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "learned_model_feature_sizes": {"hypothesis_only_unigrams": len(ordinary.hypothesis[0]),
                                        "premise_only_unigrams": len(ordinary.premise[0]),
                                        "each_single_view_surface_features": 6,
                                        "joint_numeric_only": 19, "separate_paired_contrast": 13},
        "validity": {"native_test_feature_rows": 0, "native_test_probability_rows": 0,
                     "role_exact_key_overlap_count": 0, "role_component_overlap_count": 0,
                     "hypothesis_only_pair_tie": "exact_all_dev_pairs",
                     "candidate_jaccard_against_e283_token_sets": "exact",
                     "paired_train_feature_oddness": "exact",
                     "pair_dev_feature_and_logit_oddness": "exact",
                     "paired_probabilities": "exact_reciprocal_order",
                     "model_calibration_source": "training_only",
                     "development_threshold_selection": "none_fixed_rules"},
        "ordinary_development": ordinary_report(predictions, scopes["dev"]),
        "paired_development": pair_report(margins, pair_scopes["dev"]),
        "cross_source_freshness": "unassessed_exact_prior_projections_unavailable",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.archive)
        with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600),
                       "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    except DiagnosticError as error:
        sys.exit(f"Diagnostic stopped with code {error}")
    except (source.AuditError, ValueError, TypeError, KeyError, OSError, ConvergenceWarning):
        sys.exit("Diagnostic stopped with code invalid_input_fit_or_io")


if __name__ == "__main__":
    main()
