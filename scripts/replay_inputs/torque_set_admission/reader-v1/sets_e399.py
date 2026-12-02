"""Exact fixed grammar for TORQUE token-index answer sets."""
from dataclasses import dataclass
from itertools import chain
from math import isfinite


BATCH=8
IDS=256
CAP=32
WIDTHS=(128,256,512,1024)
OPEN=314
EMPTY=4792
CLOSE=92
COMMA=11
BOS=128000
ANSWER=[16533,25]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tokenizer_codebook(tokenizer):
    enc=lambda text:tokenizer.encode(text,add_special_tokens=False)
    require(enc("Answer:")==ANSWER and enc("Answer: {")==ANSWER+[OPEN]
            and enc("Answer: {}")==ANSWER+[EMPTY] and enc("}")==[CLOSE] and enc(",")==[COMMA],
            "TORQUE canonical brace tokenization changed")
    numbers=[]
    for n in range(1,IDS+1):
        text=f"{n:03d}"
        iso=enc(text)
        require(len(iso)==1 and enc("Answer: {"+text+"}")==ANSWER+[OPEN,iso[0],CLOSE]
                and tokenizer.decode(iso,skip_special_tokens=False)==text,"TORQUE numeric codebook differs")
        numbers.append(iso[0])
    require(len({OPEN,EMPTY,CLOSE,COMMA,*numbers})==IDS+4 and not any(
        v in tokenizer.all_special_ids for v in (OPEN,EMPTY,CLOSE,COMMA,*numbers)), "codebook collision")
    for first in (1,9,10,99,100,128,200,254,255):
        for last in range(first+1,IDS+1):
            text=f"Answer: {{{first:03d},{last:03d}}}"
            require(enc(text)==ANSWER+[OPEN,numbers[first-1],COMMA,numbers[last-1],CLOSE],
                    "comma boundary is not canonical")
    return tuple(chain((EMPTY,OPEN,CLOSE,COMMA),numbers))


@dataclass
class State:
    maximum:int
    phase:str="start"
    positions:tuple=()

    def __post_init__(self):
        require(type(self.maximum) is int and 0<self.maximum<=IDS,"invalid positional domain")

    def legal(self):
        if self.phase=="start":
            return (0,1)
        if self.phase=="id":
            begin=self.positions[-1]+1 if self.positions else 1
            return range(3+begin,4+self.maximum)
        if self.phase=="separator":
            forced=len(self.positions)==CAP or self.positions[-1]==self.maximum
            return (2,) if forced else (2,3)
        return ()

    def append(self, column):
        require(column in self.legal(),"illegal successor in TORQUE set grammar")
        if self.phase=="start":
            self.phase="done" if column==0 else "id"
        elif self.phase=="id":
            self.positions=(*self.positions,column-3)
            self.phase="separator"
        elif self.phase=="separator":
            self.phase="done" if column==2 else "id"

    def choice(self, row):
        legal=self.legal()
        require(bool(legal) and all(isfinite(row[idx]) for idx in legal), "nonfinite legal score")
        return max(legal,key=row.__getitem__)


def path_for(positions):
    if not positions:
        return (0,)
    digits=tuple(chain.from_iterable((p+3,3) for p in positions))
    return (1, *digits[:-1],2)


def width(tokens):
    require(type(tokens) is list and 0<len(tokens)<=WIDTHS[-1]
            and all(type(t) is int and 0<=t<128256 for t in tokens),"invalid prefill wire width or tokens")
    return next(w for w in WIDTHS if w>=len(tokens))
