"""Вариант A: разделение ML-датасета. Независимые требования — в отдельном файле homework_3.md."""
from hw3.smt import Int, Bool, BoolVal, And, Or, Not, If, Implies

INPUTS = ('n', 'cut', 'index')
OUTPUTS = ('in_train', 'in_test', 'local')

def buggy(n: int, cut: int, index: int) -> tuple[bool, bool, int]:
    in_train = index <= cut
    in_test = index > cut
    local = index if in_train else index - cut - 1
    return in_train, in_test, local

def symbols():
    return {name: Int(name) for name in INPUTS}

def repaired(n: int, cut: int, index: int):
    """TODO: исправьте реализацию; функцию buggy() не изменяйте."""
    raise NotImplementedError("Заполните repaired()")

def pre(v):
    """TODO: запишите предусловие из условия; не сужайте область входов."""
    raise NotImplementedError("Заполните pre()")

def post(v, out):
    """TODO: запишите ВСЕ требования независимо от buggy/repaired; далее не меняйте."""
    raise NotImplementedError("Заполните post()")

def encode_buggy(v):
    """TODO: точно переведите исходный код, включая его ошибки."""
    raise NotImplementedError("Заполните encode_buggy()")

def encode_repaired(v):
    """TODO: переведите ваш исправленный код, а не желаемое поведение."""
    raise NotImplementedError("Заполните encode_repaired()")

def changed_pre(v):
    """TODO: отдельно измените одно предположение; исходное pre не меняйте."""
    raise NotImplementedError("Заполните changed_pre()")

def test_cases():
    """TODO: верните минимум пять разных пар (кортеж входов, кортеж ожидаемых выходов), включая границы."""
    raise NotImplementedError("Заполните test_cases()")
