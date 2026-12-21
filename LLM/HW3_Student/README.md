# Домашнее задание 3

Выполненные задачи:
- Обязательная задача: `tasks/resource.py`
- Вариант C (эквивалентность программ): `tasks/equivalence.py`

## Окружение

- Python 3.15.2
- Z3 4.16.0.0 (`/opt/homebrew/lib/libz3.dylib`; в `requirements.txt` зафиксирован `z3-solver==4.13.3.0`)

## Установка и запуск

```bash
python3 -m pip install -r requirements.txt
```

Все проверки запускаются из корня проекта:

```bash
python3 run_task.py resource --stage tests
python3 run_task.py resource --stage buggy
python3 run_task.py resource

python3 run_task.py equivalence --stage tests
python3 run_task.py equivalence --stage buggy
python3 run_task.py equivalence
```

Итоговые JSON-файлы и запросы `.smt2` сохраняются в `results/`.
