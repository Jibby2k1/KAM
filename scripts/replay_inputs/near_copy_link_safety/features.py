"""Copy propensity from text alone, with fixed geometric coordinates."""
from dataclasses import dataclass
from hashlib import sha256
from functools import lru_cache
import re
import unicodedata

from rapidfuzz.distance import Levenshtein
import numpy as np

FEATURES=("char4_dice","char4_containment","word2_dice","edit_similarity","length_ratio",
          "lead_overlap","tail_overlap","word_dice","digit_dice","shared_number",
          "unique_char_ratio","flank_balance")


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC",value or "").casefold().split())


def content_hash(value):
    return sha256(normalized(value).encode()).hexdigest()


@dataclass
class Doc:
    text: str
    chars: frozenset
    words: frozenset
    pairs: frozenset
    head: frozenset
    tail: frozenset
    digits: frozenset


@lru_cache(maxsize=36_000)
def document(value):
    text=normalized(value)[:3000]
    words=re.findall(r"[^\W_]+",text)
    n=len(text)
    chars=frozenset(text[i:i+4] for i in range(max(0,n-3)))
    return Doc(text,chars,frozenset(words),frozenset(zip(words,words[1:])),
               frozenset(words[:48]),frozenset(words[-48:]),
               frozenset(re.findall(r"\d+(?:[.,]\d+)*",text)))


def dice(a,b):
    return 2*len(a & b)/max(1,len(a)+len(b))


def pair_features(a,b):
    shared=len(a.chars & b.chars)
    head=dice(a.head,b.head)
    tail=dice(a.tail,b.tail)
    return [
        2*shared/max(1,len(a.chars)+len(b.chars)),
        shared/max(1,min(len(a.chars),len(b.chars))),
        dice(a.pairs,b.pairs),
        Levenshtein.normalized_similarity(a.text,b.text),
        min(len(a.text),len(b.text))/max(1,len(a.text),len(b.text)),
        head,tail,dice(a.words,b.words),dice(a.digits,b.digits),
        bool(a.digits & b.digits),
        min(len(a.chars),len(b.chars))/max(1,len(a.chars),len(b.chars)),
        abs(head-tail),
    ]


def features(docs,pairs):
    return np.asarray([pair_features(docs[i],docs[j]) for i,j in pairs],dtype=np.float32)
