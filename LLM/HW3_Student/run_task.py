"""Запускайте из корня архива. Незавершённый TODO даёт код 2, а не успешную проверку."""
import argparse
import importlib
import json
import sys
from pathlib import Path
from hw3.workflow import run, VerificationError


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("resource", "split", "authorization", "equivalence"))
    p.add_argument("--stage", choices=("tests", "buggy", "full"), default="full",
                   help="tests: начальные тесты; buggy: поиск ошибки; full: полная проверка")
    p.add_argument("--output", help="Путь для сохранения результатов в JSON")
    args = p.parse_args()
    suffix = "" if args.stage == "full" else "_" + args.stage
    output = Path(args.output) if args.output else Path("results") / (args.task + suffix + ".json")
    query_dir = output.parent / "queries"
    if args.stage != "full": query_dir = query_dir / args.stage
    def save(data):
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        result = run(importlib.import_module("tasks." + args.task), dump_dir=query_dir, stage=args.stage)
    except Exception as exc:
        incomplete = isinstance(exc, NotImplementedError)
        status = "INCOMPLETE" if incomplete else "NOT VERIFIED"
        # Replace prior evidence for this run, so a failed rerun cannot look successful.
        save({"task": args.task, "stage": args.stage, "status": status, "error": str(exc)})
        print(status + ": " + str(exc), file=sys.stderr)
        return 2 if incomplete else 1
    save(result)
    print(json.dumps(result, indent=2))
    print("Результаты сохранены в", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
