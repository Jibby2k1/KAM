"""A bounded, independent JSON parser for replaying publisher annotation bytes."""
from decimal import Decimal
import re


class Invalid(ValueError):
    pass


NUM = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
HEXS = frozenset("0123456789abcdefABCDEF")
ESCAPES = {'"':'"', '\\':'\\', '/':'/', 'b':'\b', 'f':'\f', 'n':'\n', 'r':'\r', 't':'\t'}
SPACE = " \t\n\r"


class Reader:
    def __init__(self,text):
        self.text=text
        self.at=0

    def skip(self):
        while self.at<len(self.text) and self.text[self.at] in SPACE:
            self.at+=1

    def eat(self,wanted):
        if self.text.startswith(wanted,self.at):
            self.at+=len(wanted)
            return True
        return False

    def expect(self,wanted):
        if not self.eat(wanted):
            raise Invalid("syntax")

    def unicode(self):
        raw=self.text[self.at:self.at+4]
        if len(raw)!=4 or any(c not in HEXS for c in raw):
            raise Invalid("unicode")
        self.at+=4
        return int(raw,16)

    def string(self):
        self.expect('"')
        result=[]
        while self.at<len(self.text):
            c=self.text[self.at]
            self.at+=1
            if c=='"':
                return "".join(result)
            if ord(c)<32 or 0xd800<=ord(c)<=0xdfff:
                raise Invalid("control")
            if c!='\\':
                result.append(c)
                continue
            if self.at>=len(self.text):
                raise Invalid("escape")
            key=self.text[self.at]
            self.at+=1
            if key!='u':
                if key not in ESCAPES:
                    raise Invalid("escape")
                result.append(ESCAPES[key])
                continue
            point=self.unicode()
            if 0xd800<=point<=0xdbff:
                self.expect('\\u')
                lower=self.unicode()
                if not 0xdc00<=lower<=0xdfff:
                    raise Invalid("surrogate")
                point=0x10000+((point-0xd800)<<10)+(lower-0xdc00)
            if 0xdc00<=point<=0xdfff:
                raise Invalid("surrogate")
            result.append(chr(point))
        raise Invalid("unterminated")

    def obj(self,depth):
        result={}
        self.skip()
        if self.eat("}"):
            return result
        while True:
            self.skip()
            key=self.string()
            if key in result:
                raise Invalid("duplicate")
            self.skip()
            self.expect(":")
            result[key]=self.value(depth)
            self.skip()
            if self.eat("}"):
                return result
            self.expect(",")

    def array(self,depth):
        values=[]
        self.skip()
        if self.eat("]"):
            return values
        while True:
            values.append(self.value(depth))
            self.skip()
            if self.eat("]"):
                return values
            self.expect(",")

    def value(self,depth):
        if depth>16:
            raise Invalid("depth")
        self.skip()
        if self.eat("{"):
            return self.obj(depth+1)
        if self.eat("["):
            return self.array(depth+1)
        if self.text.startswith('"',self.at):
            return self.string()
        for label,val in (("true",True),("false",False),("null",None)):
            if self.eat(label):
                return val
        matched=NUM.match(self.text,self.at)
        if matched is None or len(matched.group())>96:
            raise Invalid("number-or-syntax")
        self.at=matched.end()
        raw=matched.group()
        return Decimal(raw) if any(c in raw for c in ".eE") else int(raw)


def parse(value):
    reader=Reader(value)
    parsed=reader.value(0)
    reader.skip()
    if reader.at!=len(value):
        raise Invalid("trailing")
    return parsed
