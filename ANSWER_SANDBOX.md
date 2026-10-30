# Answer key sandbox

Practice exam generation exposes `run_code` from `answer_sandbox.py` as the `execute_python`
tool for questions whose extracted blueprint has `requires_sandbox=true` (the fallback for
missing flags). Purely conceptual/textual questions classified false use structured output
without this tool. A mixed parent question uses the sandbox if any part needs computation.
See `PRACTICE_EXAM.md` for routing and concurrency configuration.
The generator can compute proposed answers and check constraints while constructing a
question, inspect execution errors and correct its work before submitting the final content.
There is no separate review model or key-translation stage.

Each call starts a fresh restricted Python process. In generation, code computes the givens
and solutions, checks them with assertions, then assigns the complete question dictionary to
`answer`. The server validates that dictionary against the existing question schema and saves
it directly: there is no model rewrite after execution. Numeric/tuple results remain available
for exploration. Schema and execution errors return to the same bounded generation session. Assertion failures include
the failing line and bounded computed values to support correction.

Generation permits 32,000 code characters, 80,000 output characters and six execution calls,
each limited to ten seconds. Strings/f-strings are permitted only as data in the final output
assignment (plus symbolic names); they cannot be passed to math APIs or reused by later code. Interpolate with raw f-strings;
output literals containing backslashes must be raw (`r` or `rf`) to avoid Python silently
consuming LaTeX commands and matrix row separators. String concatenation and helper text variables are not supported.
The scalar helper retains its 4,000-character code limit and 500-character answer preview.
Execution does not prove that the assertions are sufficient or that the question matches the source.

`verify_answer` remains a standalone scalar evaluation helper. It independently computes a
number without seeing the key and compares it using rounding-aware numeric matching. It is
not called by practice exam generation.

## Usage

```python
from answer_sandbox import verify_answer

result = verify_answer(
    "You invest $1,000 at 5% compounded annually. How much after 10 years?",
    "$1,500.00",
)
result.status            # "mismatch"
result.computed_numeric  # 1628.89
result.detail            # "code computed 1628.89, key says '$1,500.00'"
```

| status | meaning | suggested handling |
|---|---|---|
| `match` | computed answer agrees with a number in the key | keep the question |
| `mismatch` | it doesn't | repair using `computed`, or regenerate |
| `not_applicable` | no single numeric answer (definitions, proofs, essays) | inspect or handle outside the helper |
| `error` | code was rejected, crashed or timed out | inspect the execution error |

The standalone scalar solving call is **never shown the answer key**.

**Comparing to the key:** every number in the key is parsed (`72`, `1,628.89`, `1/6`,
`6.022 x 10^23`, `75%`). It matches if it's within the key's printed rounding (`0.34` accepts
0.335–0.345) or within 0.5%. Whole-number keys get no rounding allowance (`6` won't accept 5.6).
If a key has several numbers, any one matching counts. That's lenient on purpose: false alarms
were the problem with the current checker.

## Sandbox

Best effort, layered. It is not an OS-level jail:

1. **Static check (AST):** imports limited to `math`, `cmath`, `fractions`, `decimal`,
   `statistics`, `itertools`, `sympy`. No `_`-prefixed attributes, no `eval`/`exec`/`open`/
   `getattr`, no `sympify`/`parse_expr`/`lambdify`, strings only as symbol names or final structured output data
   (SymPy can evaluate string inputs).
2. **Child process:** `python -I`, empty environment (no API keys or DB credentials), temp
   working dir, restricted builtins, allow-listed import hook, 10 s timeout.

Before production, also run the child in a container (or gVisor/e2b).

## Tests

- `tests/test_answer_sandbox.py`: offline (fake LLM), covers sandbox escapes, timeouts and key parsing.
- `scripts/eval_answer_sandbox.py`: 18 hand-checked math questions (`tests/fixtures/answer_sandbox_cases.json`)
  against the real model, 7 with deliberately wrong keys (simple vs compound interest,
  permutations vs combinations, ...). gpt-4o: **18/18 on two runs: 7/7 wrong keys caught,
  0/9 correct keys flagged.**

```bash
.venv/Scripts/python -m pytest tests/test_answer_sandbox.py -q
.venv/Scripts/python scripts/eval_answer_sandbox.py -v
```
