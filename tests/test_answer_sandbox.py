"""Offline tests for answer_sandbox: no OpenAI calls (the LLM is faked)."""

import pytest

from answer_sandbox import check_code, matches, numbers_in_key, run_code, UnsafeCode, verify_answer


# --- sandbox: allowed programs ----------------------------------------------------------


def test_runs_sympy_calculus():
    code = "import sympy\nx = sympy.symbols('x')\nanswer = sympy.integrate(x*sympy.exp(x), (x, 0, 1))"
    result = run_code(code)
    assert result.ok and result.numeric == pytest.approx(1.0)


def test_exact_fraction_becomes_numeric():
    result = run_code("from fractions import Fraction\nanswer = Fraction(1, 6)")
    assert result.ok and result.answer == "1/6" and result.numeric == pytest.approx(1 / 6)


def test_runtime_error_is_reported_not_raised():
    result = run_code("answer = 1 / 0")
    assert not result.ok and "ZeroDivisionError" in result.error


# --- sandbox: blocked programs ----------------------------------------------------------


@pytest.mark.parametrize("code, reason", [
    ("import os\nanswer = 1", "import of 'os'"),
    ("import subprocess\nanswer = 1", "import of 'subprocess'"),
    ("from sympy import sympify\nanswer = sympify", "sympify"),
    ("import sympy\nanswer = sympy.sympify(1)", "sympify"),
    ("answer = (1).__class__", "__class__"),
    ("answer = open", "open"),
    ("answer = eval", "eval"),
    ("answer = getattr(1, 'real')", "getattr"),
    ("import sympy\nanswer = sympy.Rational('1/3')", "string literals"),
    ("x = 1", "variable named 'answer'"),
])
def test_static_check_rejects(code, reason):
    with pytest.raises(UnsafeCode, match=reason):
        check_code(code)
    assert not run_code(code).ok


def test_symbol_names_are_the_only_allowed_strings():
    check_code("import sympy\nx, y = sympy.symbols('x y')\nanswer = x + y")


def test_infinite_loop_times_out():
    result = run_code("answer = 0\nwhile True:\n    answer += 1", timeout=2)
    assert not result.ok and "timed out" in result.error


def test_allowed_stdlib_modules_work():
    result = run_code("import itertools\nanswer = len(list(itertools.permutations(range(4))))")
    assert result.ok and result.numeric == 24


# --- comparing against keys -------------------------------------------------------------


@pytest.mark.parametrize("key, value", [
    ("72", 72), ("1,628.89", 1628.89), ("1/6", 1 / 6), ("6.022 x 10^23", 6.022e23),
    ("1.2e5", 120000), ("75.0%", 0.75), ("-3.5", -3.5), ("x = 4 m/s", 4),
])
def test_numbers_in_key(key, value):
    assert any(n.value == pytest.approx(value) for n in numbers_in_key(key))


@pytest.mark.parametrize("computed, key, expected", [
    (0.3422, "0.34 M", True),        # key rounded to 2 decimals
    (72.0, "72", True),
    (5.6, "6", False),               # whole number keys get no rounding allowance
    (4.0, "2.00 M", False),          # the molarity bug from testing
    (1628.894627, "$1,628.89", True),
    (0.75, "75%", True),
    (7.4022, "7.40", True),
    (7.4022, "7.5", False),
])
def test_matches(computed, key, expected):
    assert any(matches(computed, n) for n in numbers_in_key(key)) is expected


# --- verify_answer with a fake model ----------------------------------------------------


class _FakeLLM:
    def __init__(self, applicable, code):
        self._program = {"applicable": applicable, "code": code}

    def with_structured_output(self, schema):
        program = schema(**self._program)

        class _Runner:
            def invoke(self, prompt):
                assert "SENTINEL" not in prompt  # the model must never see the answer key
                return program
        return _Runner()


def test_verify_match():
    llm = _FakeLLM(True, "answer = 2*6*6")
    assert verify_answer("Area of a 6 by 12 rectangle?", "72 (SENTINEL)", llm=llm).status == "match"


def test_verify_mismatch_reports_computed_value():
    llm = _FakeLLM(True, "answer = 58.5 / 58.44 / 0.250")
    result = verify_answer("Molarity of 58.5 g NaCl in 0.250 L?", "2.00 M", llm=llm)
    assert result.status == "mismatch" and result.computed_numeric == pytest.approx(4.004, rel=1e-3)


def test_verify_not_applicable():
    llm = _FakeLLM(False, "")
    assert verify_answer("Define a limiting reactant.", "The one used up first", llm=llm).status == "not_applicable"


def test_verify_unsafe_code_is_an_error_not_a_crash():
    llm = _FakeLLM(True, "import os\nanswer = 1")
    result = verify_answer("What is 1?", "1", llm=llm)
    assert result.status == "error" and "rejected" in result.detail
