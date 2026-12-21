"""Вариант B: права доступа ИИ-агента. Независимые требования — в отдельном файле homework_3.md."""
from hw3.smt import Int, Bool, BoolVal, And, Or, Not, If, Implies

INPUTS = ('active', 'member', 'can_write', 'action', 'quota')
OUTPUTS = ('allowed', 'quota_after')

def buggy(active: bool, member: bool, can_write: bool,
          action: int, quota: int) -> tuple[bool, int]:
    allowed = active and (member or can_write) and (action == 0 or quota > 0)
    quota_after = quota - 1 if allowed else quota
    return allowed, quota_after

def symbols():
    return {"active": Bool("active"), "member": Bool("member"),
            "can_write": Bool("can_write"), "action": Int("action"),
            "quota": Int("quota")}

def repaired(active: bool, member: bool, can_write: bool, action: int, quota: int):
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
