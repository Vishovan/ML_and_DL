"""Shared checking workflow. Fail closed on unknown, timeout or empty assumptions."""
from __future__ import annotations
import hashlib
import inspect
from pathlib import Path
from time import perf_counter
from hw3.smt import (Solver, And, Or, Not, evaluate, sat, unsat, unknown,
                     get_version_string, LIBRARY_PATH)

class VerificationError(RuntimeError):
    pass


def require_status(actual: str, expected: str, label: str, reason: str = ""):
    if actual != expected:
        raise VerificationError(f"{label}: expected {expected}, got {actual}. {reason}")


def query(formula, variables, *, timeout_ms=5000, rlimit=None, dump=None):
    solver = Solver()
    params = {"timeout": timeout_ms, "random_seed": 0}
    if rlimit is not None: params["rlimit"] = rlimit
    solver.set(**params)
    solver.add(formula)
    if dump is not None:
        dump = Path(dump); dump.parent.mkdir(parents=True, exist_ok=True)
        dump.write_text(solver.to_smt2(), encoding="utf-8")
    start = perf_counter()
    status = solver.check()
    data = {"status": status, "seconds": round(perf_counter() - start, 6)}
    if status == sat:
        model = solver.model()
        data["inputs"] = {name: model.eval(expr).as_python() for name, expr in variables.items()}
    elif status == unknown:
        data["reason"] = solver.reason_unknown()
    return data


def _bindings(variables, inputs):
    return [(expr, inputs[name]) for name, expr in variables.items()]


def _tuple_equal(actual, expected):
    return (type(actual) is tuple and len(actual) == len(expected)
            and all(type(a) is type(b) and a == b for a, b in zip(actual, expected)))


def replay(module, variables, result, version, predicate=None):
    """Run the original Python function and independently evaluate its postcondition."""
    if result["status"] != sat: return
    inputs = result["inputs"]
    args = [inputs[name] for name in module.INPUTS]
    function = module.buggy if version == "buggy" else module.repaired
    encoding = module.encode_buggy if version == "buggy" else module.encode_repaired
    concrete = function(*args)
    encoded = tuple(evaluate(x, _bindings(variables, inputs)) for x in encoding(variables))
    if not _tuple_equal(concrete, encoded):
        raise VerificationError("Counterexample does not match executable code: " + repr(inputs))
    if predicate is not None and not evaluate(predicate, _bindings(variables, inputs)):
        raise VerificationError("Model violates the queried precondition")
    holds = evaluate(module.post(variables, concrete), _bindings(variables, inputs))
    if holds:
        raise VerificationError("Claimed counterexample does not violate the postcondition")
    result.update(executable_output=list(concrete), symbolic_output=list(encoded),
                  counterexample_reproduced=True, postcondition_holds=False)


def run(module, *, dump_dir=None, stage="full"):
    """Run initial tests, bug discovery, or full verification in that order."""
    if stage not in ("tests", "buggy", "full"):
        raise ValueError("Unknown verification stage")
    variables = module.symbols()
    if tuple(variables) != module.INPUTS:
        raise VerificationError("Symbol order does not match INPUTS")
    precondition = module.pre(variables)
    prefix = module.__name__.split(".")[-1]
    def dump(label):
        return Path(dump_dir) / (prefix + "_" + label + ".smt2") if dump_dir else None
    pre_result = query(precondition, variables, dump=dump("pre"))
    require_status(pre_result["status"], sat, "Nonempty input domain", pre_result.get("reason", ""))
    cases = module.test_cases()
    if len(cases) < 5 or len({tuple(a) for a, _ in cases}) < 5:
        raise VerificationError("Provide at least five distinct tests")
    records = []
    for inputs, expected in cases:
        if type(inputs) is not tuple or type(expected) is not tuple:
            raise VerificationError("Use tuples for test inputs and expected outputs")
        if len(inputs) != len(module.INPUTS) or len(expected) != len(module.OUTPUTS):
            raise VerificationError("Wrong test input/output arity")
        values = dict(zip(module.INPUTS, inputs))
        binding = _bindings(variables, values)
        if not evaluate(precondition, binding):
            raise VerificationError("Initial test outside documented precondition: " + repr(inputs))
        if not evaluate(module.post(variables, expected), binding):
            raise VerificationError("Expected test output does not satisfy your specification")
        actual = module.buggy(*inputs)
        records.append({"inputs": list(inputs), "expected": list(expected),
                        "buggy_output": list(actual), "buggy_passed": _tuple_equal(actual, expected)})
    original_passed = sum(r["buggy_passed"] for r in records)
    result = {"task": prefix, "stage": stage, "solver": get_version_string(), "library": LIBRARY_PATH,
              "precondition": pre_result, "initial_tests": {"count": len(cases),
              "buggy_passed": original_passed, "buggy_failed": len(cases)-original_passed,
              "cases": records},
              "precondition_sha256": hashlib.sha256(inspect.getsource(module.pre).encode()).hexdigest(),
              "specification_sha256": hashlib.sha256(inspect.getsource(module.post).encode()).hexdigest()}
    if stage == "tests":
        result["scope"] = "Initial tests only; no symbolic program verification yet."
        return result

    def checked_encoding(enc):
        terms = enc(variables)
        if type(terms) is not tuple or len(terms) != len(module.OUTPUTS):
            raise VerificationError("Symbolic encoding must return a tuple of the documented arity")
        return terms

    buggy_encoding = checked_encoding(module.encode_buggy)
    for (inputs, expected), record in zip(cases, records):
        binding = _bindings(variables, dict(zip(module.INPUTS, inputs)))
        symbolic = tuple(evaluate(t, binding) for t in buggy_encoding)
        if not _tuple_equal(module.buggy(*inputs), symbolic):
            raise VerificationError("Buggy encoding mismatch on concrete test: " + repr(inputs))
        record["buggy_symbolic_output"] = list(symbolic)
    # One post function and one base precondition are used for both queries.
    before = query(And(precondition, Not(module.post(variables, buggy_encoding))),
                   variables, dump=dump("buggy"))
    require_status(before["status"], sat, "Bug discovery", before.get("reason", ""))
    replay(module, variables, before, "buggy", precondition)
    result["buggy"] = before
    result["initial_tests"]["encoding_case_checks"] = len(cases)
    if stage == "buggy":
        result["scope"] = "Bug discovery and replay only; repair not verified yet."
        return result

    repaired_encoding = checked_encoding(module.encode_repaired)
    for (inputs, expected), record in zip(cases, records):
        actual = module.repaired(*inputs)
        if not _tuple_equal(actual, expected):
            raise VerificationError("Repair fails a test: " + repr(inputs))
        binding = _bindings(variables, dict(zip(module.INPUTS, inputs)))
        symbolic = tuple(evaluate(t, binding) for t in repaired_encoding)
        if not _tuple_equal(actual, symbolic):
            raise VerificationError("Repaired encoding mismatch on concrete test: " + repr(inputs))
        record.update(repaired_output=list(actual), repaired_symbolic_output=list(symbolic), repaired_passed=True)
    result["initial_tests"].update(repaired_passed=len(cases), encoding_case_checks=2*len(cases))
    after = query(And(precondition, Not(module.post(variables, repaired_encoding))),
                  variables, dump=dump("repaired"))
    require_status(after["status"], unsat, "Repair verification", after.get("reason", ""))
    altered = module.changed_pre(variables)
    altered_domain = query(altered, variables, dump=dump("changed_pre"))
    require_status(altered_domain["status"], sat, "Changed domain nonempty", altered_domain.get("reason", ""))
    difference = query(precondition != altered, variables, dump=dump("pre_difference"))
    require_status(difference["status"], sat, "Changed assumption must actually change the domain")
    sensitivity = query(And(altered, Not(module.post(variables, repaired_encoding))),
                        variables, dump=dump("sensitivity"))
    if sensitivity["status"] == unknown:
        raise VerificationError("Sensitivity result inconclusive: " + sensitivity.get("reason", ""))
    replay(module, variables, sensitivity, "repaired", altered)
    equivalence_results = {}
    if hasattr(module, "reference"):
        ref = checked_encoding(module.encode_reference)
        for inputs, expected in cases:
            binding = _bindings(variables, dict(zip(module.INPUTS, inputs)))
            encoded = tuple(evaluate(t, binding) for t in ref)
            if not _tuple_equal(module.reference(*inputs), encoded):
                raise VerificationError("Reference encoding mismatch")
            if not _tuple_equal(module.reference(*inputs), expected):
                raise VerificationError("Reference disagrees with a test expectation")
        ref_correct = query(And(precondition, Not(module.post(variables, ref))), variables,
                            dump=dump("reference_contract"))
        require_status(ref_correct["status"], unsat, "Reference contract", ref_correct.get("reason", ""))
        for version, enc, expected_status in (("buggy", buggy_encoding, sat),
                                               ("repaired", repaired_encoding, unsat)):
            equiv_difference = Or(*[a != b for a,b in zip(enc, ref)])
            outcome = query(And(precondition, equiv_difference), variables, dump=dump(version+"_vs_reference"))
            require_status(outcome["status"], expected_status, version+" equivalence", outcome.get("reason", ""))
            if outcome["status"] == sat:
                args = [outcome["inputs"][n] for n in module.INPUTS]
                actual, reference = module.buggy(*args), module.reference(*args)
                if _tuple_equal(actual, reference):
                    raise VerificationError("Equivalence counterexample failed to reproduce")
                outcome.update(executable_output=list(actual), reference_output=list(reference),
                               counterexample_reproduced=True)
            equivalence_results[version] = outcome
        equivalence_results["reference_contract"] = ref_correct
    result.update(equivalence=equivalence_results, repaired=after,
                  changed_domain=altered_domain, changed_domain_difference=difference,
                  sensitivity=sensitivity,
                  scope="No counterexample under the SAME encoded pre/postconditions. Encoding accuracy and requirements adequacy are separate obligations; finite tests are not a proof.")
    return result
