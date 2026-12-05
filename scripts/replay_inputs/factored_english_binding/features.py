"""Visible-token correspondences for the controlled English note parser."""

from itertools import combinations
import math
import re
import unicodedata

import numpy as np

from prepare import CHOICE


TOKEN = re.compile(r"\w+|[^\w\s]")
SEPARATORS = {".", ";", ":", "\n", ",", "?", "!"}
FEATURE_NAMES = (
    "offset", "average_name_distance", "worst_name_distance", "distance_mismatch",
    "relative_offsets_agree", "previous_tokens_equal", "next_tokens_equal", "contexts_match",
    "context_jaccard", "same_clause_fraction", "same_side_opening", "gap_has_both_names",
    "at_sentence_end", "paired_delimiter_after", "request_context_overlap",
    "roles_nearer_own_name", "selected_nearer_own_name", "after_name_fraction",
)


def tokens(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [word for line in normalized.split("\n") for word in (*TOKEN.findall(line), "\n")][:-1]


def name_spans(note, names):
    matches = []
    for slot, value in enumerate(names):
        name = tokens(value)
        starts = [i for i in range(len(note)-len(name)+1) if note[i:i+len(name)] == name]
        if not name or len(starts) != 1:
            return None
        first = starts[0]
        matches.append((first, first+len(name), slot))
    matches.sort()
    if matches[0][1] > matches[1][0]:
        return None
    return matches


def proximity(position, block):
    a,b,_ = block
    return position - (a if position < a else b-1)


def crosses(note, position, block):
    a,b,_ = block
    lo, hi = (position,a) if position<a else (b-1,position)
    return any(word in SEPARATORS for word in note[lo+1:hi])


def hypotheses(note_text, request_text, names):
    note, request = tokens(note_text), set(tokens(request_text))
    blocks = name_spans(note,names)
    if blocks is None:
        return []
    used = set(i for start,stop,_ in blocks for i in range(start,stop))
    counts = {word:note.count(word) for word in set(note)}
    eligible = [i for i,word in enumerate(note) if i not in used and word.isalnum() and counts[word] == 1]
    result = []
    for i,j in combinations(eligible,2):
        a,b = note[i],note[j]
        selected = (a in request,b in request)
        if selected[0] == selected[1]:
            continue
        di,dj = proximity(i,blocks[0]),proximity(j,blocks[1])
        own = (abs(di)<=abs(proximity(i,blocks[1])),abs(dj)<=abs(proximity(j,blocks[0])))
        ci = set(note[max(0,i-2):i]+note[i+1:i+3])
        cj = set(note[max(0,j-2):j]+note[j+1:j+3])
        left = note[i-1] == note[j-1] if i and j else False
        right = note[i+1] == note[j+1] if i+1<len(note) and j+1<len(note) else False
        paired = (i+1<len(note) and note[i+1] in SEPARATORS,j+1<len(note) and note[j+1] in SEPARATORS)
        nearest_start = float((di<0)==(dj<0))
        x = (1.,
             -math.log1p((abs(di)+abs(dj))/2), -math.log1p(max(abs(di),abs(dj))),
             -math.log1p(abs(di-dj)), nearest_start, float(left),float(right),float(left and right),
             len(ci&cj)/max(1,len(ci|cj)),
             .5*(2-crosses(note,i,blocks[0])-crosses(note,j,blocks[1])),
             float(di>0 and dj>0),float(i<blocks[0][0] and j>=blocks[1][1]),
             .5*sum(paired),float(all(paired) and right),
             .5*(len(ci&request)/(max(1,len(ci)))+len(cj&request)/(max(1,len(cj)))),
             .5*sum(own),float(own[0] if selected[0] else own[1]), .5*((di>0)+(dj>0)))
        if len(x)!=len(FEATURE_NAMES):
            raise ValueError("Feature columns changed")
        result.append(((a,b),blocks[0 if selected[0] else 1][2],x))
    return result


def rules():
    strings = [set(tokens(text)) for text in CHOICE]
    terms = sorted(set.union(*strings))
    x = np.array([[float(term in words) for term in terms] for words in strings])
    design = np.column_stack((np.ones(len(x)),x))
    weight = np.linalg.solve(design.T@design+np.eye(design.shape[1])*.25,design.T@np.asarray([1.,-1.]))
    return terms,weight


def rule_sign(terms,weights,text):
    present=set(tokens(text))
    return float(np.r_[1.,[float(term in present) for term in terms]]@weights)
