"""E425 grammar with exact single-binary FinQA arithmetic and operand grounding."""

from contextlib import redirect_stdout
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha1
from io import StringIO
from pathlib import Path
import math
import operator
import types

from e424_io import need, read_bytes
import program_readout


AUTHOR_SHA = "845cd131cab843eceff256cf6d392978cc470a7da4a80107beb56027fdca5c13"
AUTHOR_GIT_BLOB = "4829a4ca58a5725fb3f7a46b3b23b7f7e848a512"
AUTHOR_BYTES = 14305
ROUNDOFF = 100000
OPS = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul, "divide": operator.truediv}
COMMUTATIVE = {"add", "multiply"}


@dataclass(frozen=True)
class Binary:
    operation: str
    literal: tuple[str, str]
    numeric: tuple[Fraction, Fraction]


@dataclass(frozen=True)
class Outcome:
    status: str
    binary: Binary | None
    author_value: Fraction | None
    exact_value: Fraction | None


def load_author(path: Path):
    source = read_bytes(path, AUTHOR_SHA, AUTHOR_BYTES, private=False)
    need(len(source) == AUTHOR_BYTES
         and sha1(b"blob 14305\0" + source).hexdigest() == AUTHOR_GIT_BLOB,
         "e436-pinned-author-executor")
    module = types.ModuleType("finqa_author_e436")
    exec(compile(source, "<pinned FinQA author evaluator>", "exec"), module.__dict__)
    return module


def numeric(arg):
    if type(arg) is not str or len(arg) > 48:
        return None
    constant = program_readout.CONSTANT.fullmatch(arg)
    if constant:
        if constant[1] == "m1":
            return Fraction(-1)
        return Fraction(constant[1])
    if program_readout.NUMBER.fullmatch(arg) is None:
        return None
    normalized = arg.replace("−", "-").replace(",", "")
    percent = normalized.endswith("%")
    try:
        parsed = Fraction(Decimal(normalized.removesuffix("%")))
    except (InvalidOperation, ValueError, OverflowError):
        return None
    return parsed / 100 if percent else parsed


def editable_lexeme(raw):
    import re

    if type(raw) is not str or len(raw) > 60 or not raw:
        return None
    return numeric(re.sub(r"[$€£¥ ]", "", raw))


def allowed_binary(program):
    if len(program) != 1:
        return None
    op, a, b = program[0]
    if op not in OPS:
        return None
    x, y = numeric(a), numeric(b)
    if x is None or y is None:
        return None
    return Binary(op, (a, b), (x, y))


def reference(raw):
    need(type(raw) is list and len(raw) == 3 and all(type(x) is str for x in raw),
         "e436-reference-program-schema")
    result = allowed_binary([raw])
    need(result is not None, "e436-reference-binary-scope")
    return result


def exact_round(value):
    return Fraction(round(value * ROUNDOFF), ROUNDOFF)


def read_target(body):
    need(type(body) is dict and set(body) == {"numerator", "denominator"}
         and all(type(body[k]) is int for k in body) and 0 < body["denominator"] <= ROUNDOFF
         and ROUNDOFF % body["denominator"] == 0 and abs(body["numerator"]) <= 10**110,
         "e436-reference-exact-five-decimal")
    target = Fraction(body["numerator"], body["denominator"])
    need(target.denominator == body["denominator"], "e436-reference-rational-canonicalization")
    return target


def numeric_author(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        return None
    return Fraction(str(value))


def evaluate_binary(author, program):
    x, y = program.numeric
    if program.operation == "divide" and y == 0:
        return Outcome("arithmetic_error", program, None, None)
    exact = exact_round(OPS[program.operation](x, y))
    words = program_readout.native_tokens([(program.operation, *program.literal)])
    with redirect_stdout(StringIO()):
        flag, result = author.eval_program(words, [])
    from_author = numeric_author(result) if flag == 0 else None
    return Outcome("binary_executed" if from_author is not None else "author_execution_error",
                   program, from_author, exact)


def execute_completion(author, text):
    parse_status, program = program_readout.parse_completion(text)
    if parse_status != "program":
        return Outcome(parse_status, None, None, None)
    binary = allowed_binary(program)
    if binary is None:
        return Outcome("outside_registered_binary_arithmetic", None, None, None)
    return evaluate_binary(author, binary)


def grounds(prediction, target):
    if prediction.binary is None or prediction.binary.operation != target.operation:
        return False
    actual, expected = prediction.binary.numeric, target.numeric
    if prediction.binary.operation in COMMUTATIVE:
        return sorted(actual) == sorted(expected)
    return actual == expected


def correct(output, target):
    return output.author_value == target and output.author_value is not None


def correct_grounded(output, target, reference_binary):
    return correct(output, target) and output.exact_value == target and grounds(output, reference_binary)
