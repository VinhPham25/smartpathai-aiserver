# Answer key sandbox

Checks a math question's answer key by having the model **write code that solves it**, running
that code in a restricted subprocess, and comparing the result to the key. It replaces "an LLM
re-checks another LLM's mental math" with "Python does the math."

Code: `answer_sandbox.py`. Not wired into practice exam generation yet (kept separate from the
POC on purpose); the integration point is the checker loop in `practice_exam.generate_practice_exam`.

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
| `not_applicable` | no single numeric answer (definitions, proofs, essays) | fall back to the LLM checker |
| `error` | code was rejected, crashed or timed out | treat as unverified, fall back |

The model is **never shown the answer key**, so a match is independent evidence.

**Comparing to the key:** every number in the key is parsed (`72`, `1,628.89`, `1/6`,
`6.022 x 10^23`, `75%`). It matches if it's within the key's printed rounding (`0.34` accepts
0.335–0.345) or within 0.5%. Whole-number keys get no rounding allowance (`6` won't accept 5.6).
If a key has several numbers, any one matching counts. That's lenient on purpose: false alarms
were the problem with the current checker.

## Sandbox

Best effort, layered. It is not an OS-level jail:

1. **Static check (AST):** imports limited to `math`, `cmath`, `fractions`, `decimal`,
   `statistics`, `itertools`, `sympy`. No `_`-prefixed attributes, no `eval`/`exec`/`open`/
   `getattr`, no `sympify`/`parse_expr`/`lambdify`, no string literals except symbol names
   (sympy parses strings with `eval`, so strings are an escape route).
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
