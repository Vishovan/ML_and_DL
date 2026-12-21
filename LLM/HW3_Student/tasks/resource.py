"""Обязательная задача: распределение ресурсов. Независимые требования — в отдельном файле homework_3.md."""
from hw3.smt import Int, Bool, BoolVal, And, Or, Not, If, Implies

INPUTS = ('capacity', 'used', 'request')
OUTPUTS = ('granted', 'after')

def buggy(capacity: int, used: int, request: int) -> tuple[bool, int]:
    if request <= capacity:
        return True, used + request
    return False, used

def symbols():
    return {name: Int(name) for name in INPUTS}

def repaired(capacity: int, used: int, request: int):
    if used + request <= capacity:
        return True, used + request
    return False, used

def pre(v):
    return And(
        v["capacity"] >= 0,
        v["used"] >= 0,
        v["used"] <= v["capacity"],
        v["request"] >= 0,
    )

def post(v, out):
    granted, after = out
    fits = v["used"] + v["request"] <= v["capacity"]
    return And(
        granted == fits,
        Implies(granted, after == v["used"] + v["request"]),
        Implies(Not(granted), after == v["used"]),
        after >= 0,
        after <= v["capacity"],
    )

def encode_buggy(v):
    cond = v["request"] <= v["capacity"]
    after = If(cond, v["used"] + v["request"], v["used"])
    return cond, after

def encode_repaired(v):
    cond = v["used"] + v["request"] <= v["capacity"]
    after = If(cond, v["used"] + v["request"], v["used"])
    return cond, after

def changed_pre(v):
    # без ограничения request >= 0
    return And(
        v["capacity"] >= 0,
        v["used"] >= 0,
        v["used"] <= v["capacity"],
    )

def test_cases():
    return [
        # нулевой запрос при пустой и полностью занятой ёмкости
        ((0, 0, 0), (True, 0)),
        ((5, 5, 0), (True, 5)),
        # обычный разрешённый запрос
        ((100000, 2, 2), (True, 4)),
        ((10, 0, 4), (True, 4)),
        # точное заполнение оставшегося места
        ((10, 2, 8), (True, 10)),
        ((7, 0, 7), (True, 7)),
        # отказ при превышении ёмкости или нехватке остатка
        ((0, 0, 2), (False, 0)),
        ((3, 2, 10), (False, 2)),
        ((10, 6, 5), (False, 6)),
    ]
