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


# Real keys from the practice exam eval that were misread before LaTeX normalization.
@pytest.mark.parametrize("computed, key, expected", [
    (1.6, r"\(\frac{8}{5}\) ft/s upward", True),
    (3.5, r"\(\frac{7}{2}\)", True),
    (0.375, r"\(\frac{3}{8}\)", True),
    (5 / 13, r"\(\frac{5}{13}\)", True),
    (-1.6, r"The top's height is changing at \(- \frac{8}{5}\,\text{ft/s}\)", True),
    (-0.2, r"\(- \frac{1}{5}\,\text{rad/s}\) (the angle is decreasing).", True),
    (-0.75, r"\(-\$0.75\) per play", True),
    (0.815, r"Approximately \(81.5\%\).", True),
    (0.75, r"\(-\$0.75\) per play", False),          # sign matters
    (8.0, r"\(\frac{8}{5}\)", False),               # a fraction is one number, not 8 and 5
    (1.6, r"\(\dfrac{16}{10}\)", True),
])
def test_matches_latex_keys(computed, key, expected):
    assert any(matches(computed, n) for n in numbers_in_key(key)) is expected


@pytest.mark.parametrize("key, expected", [
    (r"1\frac{1}{2}", 1.5),
    (r"1 \frac{1}{2}", 1.5),
    (r"\(1\,\frac{1}{2}\)", 1.5),
    (r"2\dfrac{3}{4}", 2.75),
    (r"2\tfrac{3}{4}", 2.75),
    (r"-1\frac{1}{2}", -1.5),
    (r"−1\frac{1}{2}", -1.5),
    (r"- 1\frac{1}{2}", -1.5),
    (r"1,234\frac{1}{2}", 1234.5),
])
def test_mixed_latex_numbers_are_one_exact_value(key, expected):
    numbers = numbers_in_key(key)
    assert len(numbers) == 1
    assert numbers[0].value == pytest.approx(expected)
    assert numbers[0].tolerance == 1e-9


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


def test_mixed_latex_number_does_not_validate_concatenated_digits():
    result = verify_answer("What is three halves?", r"1\frac{1}{2}",
                           llm=_FakeLLM(True, "answer = 5.5"))
    assert result.status == "mismatch"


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


def test_symbolic_computations_are_available_to_generation():
    result = run_code("from sympy import MatrixSymbol, Identity\nA = MatrixSymbol('A', 2, 2)\nanswer = (A*Identity(2) - A).doit()")
    assert result.ok and result.answer == '0'
    assert not run_code("from sympy import MatrixSymbol\nanswer = MatrixSymbol('A', '2', 2)").ok


def test_final_expression_is_returned_without_relaxing_restrictions():
    result = run_code('x = 6\nx * 7')
    assert result.ok and result.numeric == 42
    assert not run_code('import os\nos.getcwd()').ok
    assert not run_code('x = (').ok


def test_structured_question_renders_checked_values_without_truncation():
    code = """from fractions import Fraction
mass, volume = 12, 3
concentration = Fraction(mass, volume)
assert concentration * volume == mass
answer = {'stem': f'{mass} g in {volume} L',
          'part': {'prompt': 'Concentration?', 'answer': f'{concentration} g/L'},
          'explanation': 'long explanation'}
""".replace("'long explanation'", repr('Work. ' * 200))
    result = run_code(code, structured=True)
    assert result.ok
    assert result.value['stem'] == '12 g in 3 L'
    assert result.value['part']['answer'] == '4 g/L'
    assert len(result.value['explanation']) > 500


@pytest.mark.parametrize('code', [
    "text = 'question'\nanswer = {'prompt': text}",
    "answer = {'prompt': 'question'}\nanswer = answer",
    "answer = {'prompt': 'question'}\nprint(answer)",
    "import sympy\nanswer = {'prompt': sympy.Matrix(['1+1'])}",
    "import sympy\nanswer = {'prompt': sympy.Matrix([f'{1+1}'])}",
])
def test_output_text_cannot_be_reused_as_executable_input(code):
    assert not run_code(code, structured=True).ok


def test_failed_check_does_not_return_structured_question():
    result = run_code("product = 6 * 7\nassert product == 43\nanswer = {'prompt': 'What is 6 times 7?', 'answer': '43'}",
                      structured=True)
    assert not result.ok and result.value is None
    assert 'line 2' in result.error and 'product=42' in result.error


def test_structured_math_requires_raw_output_strings():
    # Ordinary Python strings silently consume matrix row separators and \ne.
    result = run_code(r'answer = {"prompt": "\\begin{pmatrix}1&2\\3&4\\end{pmatrix}", "explanation": "1\ne0"}', structured=True)
    assert not result.ok and 'raw strings' in result.error
    result = run_code(r'answer = {"prompt": r"\begin{pmatrix}1&2\\3&4\end{pmatrix}", "explanation": r"1\ne0"}', structured=True)
    assert result.ok and r'1&2\\3&4' in result.value['prompt']
    assert result.value['explanation'] == r'1\ne0'


def test_raw_fstrings_with_latex_are_accepted():
    # Regression: on Python 3.12+ the text parts of an f-string report only their own
    # source span, so the check missed the rf prefix and rejected every LaTeX f-string.
    code = ('import sympy\nx = sympy.symbols("x")\nd = sympy.diff(5*x**3, x)\n'
            'answer = {"prompt": rf"Find \\(\\frac{{d}}{{dx}} 5x^3\\).", '
            '"choices": [rf"\\({sympy.latex(d)}\\)", Rf"\\(x\\)", fr"\\({2}\\)"]}')
    result = run_code(code, structured=True)
    assert result.ok, result.error
    assert result.value['prompt'] == r'Find \(\frac{d}{dx} 5x^3\).'
    assert result.value['choices'] == [r'\(15 x^{2}\)', r'\(x\)', r'\(2\)']


def test_unicode_math_symbols_survive_the_subprocess():
    # Regression: on Windows the child's stdin was encoded as cp1252, so code containing
    # − or √ crashed with a 'charmap' error and the question failed to generate.
    result = run_code('answer = {"prompt": r"Is \\(√4 − 1 = 1\\)? ≤ ≥ π"}', structured=True)
    assert result.ok, result.error
    assert result.value["prompt"] == r"Is \(√4 − 1 = 1\)? ≤ ≥ π"


def test_non_raw_fstrings_with_latex_are_still_rejected():
    result = run_code('x = 2\nanswer = {"prompt": f"\\\\(x={x}\\\\)"}', structured=True)
    assert not result.ok and 'raw strings' in result.error


def test_structured_plain_text_can_escape_quotes_and_newlines():
    result = run_code(r"answer = {'prompt': 'Explain why it isn\'t true.\nGive a reason.'}", structured=True)
    assert result.ok and result.value['prompt'] == "Explain why it isn't true.\nGive a reason."
