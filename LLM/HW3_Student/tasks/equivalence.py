"""Вариант C: эквивалентность программ. Независимые требования — в отдельном файле homework_3.md."""
from hw3.smt import Int, Bool, BoolVal, And, Or, Not, If, Implies

INPUTS = ('x', 'lower', 'upper')
OUTPUTS = ('result',)

def buggy(x: int, lower: int, upper: int) -> tuple[int]:
    offset = x - lower
    width = upper - lower
    if offset < 0:
        return (0,)
    if offset > width:
        return (width,)
    return (x,)

def reference(x: int, lower: int, upper: int) -> tuple[int]:
    if x < lower:
        return (lower,)
    if x > upper:
        return (upper,)
    return (x,)

def symbols():
    return {name: Int(name) for name in INPUTS}

def repaired(x: int, lower: int, upper: int):
    offset = x - lower
    width = upper - lower
    if offset < 0:
        return (lower,)
    if offset > width:
        return (lower + width,)
    return (lower + offset,)

def pre(v):
    return v["lower"] <= v["upper"]

def post(v, out):
    (result,) = out
    x, lower, upper = v["x"], v["lower"], v["upper"]
    return And(
        Implies(x < lower, result == lower),
        Implies(x > upper, result == upper),
        Implies(And(x >= lower, x <= upper), result == x),
        result >= lower,
        result <= upper,
    )

def encode_buggy(v):
    offset = v["x"] - v["lower"]
    width = v["upper"] - v["lower"]
    res = If(offset < 0, 0, If(offset > width, width, v["x"]))
    return (res,)

def encode_repaired(v):
    offset = v["x"] - v["lower"]
    width = v["upper"] - v["lower"]
    res = If(offset < 0, v["lower"], If(offset > width, v["lower"] + width, v["lower"] + offset))
    return (res,)

def changed_pre(v):
    return BoolVal(True)

def test_cases():
    return [
        # значения ниже, внутри и выше положительного интервала
        ((3, 5, 10), (5,)),
        ((7, 5, 10), (7,)),
        ((11, 5, 10), (10,)),
        # совпадающие границы
        ((10, 10, 10), (10,)),
        ((0, 5, 5), (5,)),
        # отрицательные границы
        ((-12, -11, 0), (-11,)),
        ((-15, -15, -10), (-15,)),
        ((-1, -10, -3), (-3,)),
    ]


def encode_reference(v):
    x, lower, upper = v["x"], v["lower"], v["upper"]
    res = If(x < lower, lower, If(x > upper, upper, x))
    return (res,)
