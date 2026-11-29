"""Paired evidence metrics with no model-runtime dependencies."""
from collections import Counter
import re
import string

import numpy as np



def continuous_interval(delta, family):
    groups, index = np.unique(family, return_inverse=True)
    count = np.bincount(index)
    values = np.bincount(index, weights=delta.mean(axis=0))
    draw = np.random.default_rng(821590).multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=20000)
    bootstrap = (draw @ values) / (draw @ count)
    return {"mean_delta": float(delta.mean()), "by_seed": delta.mean(axis=1).tolist(),
            "paired_family_bootstrap95_given_seeds": np.quantile(bootstrap, (.025, .975)).tolist()}


def answerability(margins):
    # Both stored columns are signed toward their respective correct decisions.
    present, missing = margins.transpose(2, 0, 1)
    correct_present, correct_missing = present > 0, missing > 0
    same_question = present + missing
    all_questions = present[:, :, None] + missing[:, None, :]
    return {"accuracy_present": float(correct_present.mean()), "accuracy_missing": float(correct_missing.mean()),
            "balanced_accuracy": float((correct_present.mean()+correct_missing.mean())/2),
            "both_versions_correct": float((correct_present & correct_missing).mean()),
            "matched_question_ranking": float(((same_question > 0)+.5*(same_question == 0)).mean()),
            "answerability_auroc_by_seed": ((all_questions > 0)+.5*(all_questions == 0)).mean(axis=(1,2)).tolist()}


def answer_metrics(prediction, answers):
    def tokens(text):
        text = text.lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", text).split()

    predicted = tokens(prediction)
    em = 0
    f1 = 0.0
    for answer in answers:
        expected = tokens(answer)
        match = int(predicted == expected)
        em = max(em, match)
        common = sum((Counter(predicted) & Counter(expected)).values())
        ratio = 2 * common / (len(predicted) + len(expected)) if predicted or expected else 1.0
        f1 = max(f1, ratio)
    return em, f1


def family_components(rows):
    members = {}
    for row in rows:
        for family in row["families"]:
            members.setdefault(family, set()).update(row["families"])
    group, unseen = {}, set(members)
    while unseen:
        root = min(unseen)
        queue = [root]
        while queue:
            node = queue.pop()
            if node in unseen:
                unseen.remove(node)
                group[node] = root
                queue.extend(members[node] & unseen)
    return np.array([group[row["families"][0]] for row in rows])
