# Answer key sandbox

Practice exam generation exposes `run_code` from `answer_sandbox.py` as the `execute_python`
tool for questions whose extracted blueprint has `requires_sandbox=true` (the fallback for
missing flags). Purely conceptual/textual questions classified false use structured output
without this tool. A mixed parent question uses the sandbox if any part needs computation.
See `PRACTICE_EXAM.md` for routing and concurrency configuration.
The generator can compute proposed answers and check constraints while constructing a
question, inspect execution errors and correct its work before submitting the final content.
There is no separate review model or key-translation stage.

Each call starts a fresh OS-isolated Python process. In generation, code computes the givens
and solutions, checks them with assertions, then assigns the complete question dictionary to
`answer`. The server validates that dictionary against the existing question schema and saves
it directly: there is no model rewrite after execution. Numeric/tuple results remain available
for exploration. Schema and execution errors return to the same bounded generation session. Assertion failures include
the failing line and bounded computed values to support correction.

Generation permits 32,000 code characters, 80,000 combined stdout/stderr bytes and six execution calls,
each limited to ten seconds. Literal text/f-strings are permitted only as data in the final output
assignment (plus symbolic names). These AST rules are an additional check: some math APIs can
parse computed strings, so OS restrictions apply independently of the syntax checks. Interpolate with raw f-strings;
output literals containing backslashes must be raw (`r` or `rf`) to avoid Python silently
consuming LaTeX commands and matrix row separators. String concatenation and helper text variables are not supported.
The scalar helper retains its 4,000-character code limit, a 4,000-byte combined stdout/stderr
limit and a 500-character answer preview. Output is capped as it is read, including diagnostics;
exceeding the cap or timeout kills the execution process group. Structured output is serialized
directly as data and never passed to SymPy's string parser or numerical coercion. Scalar numeric
conversion accepts native numbers and numeric SymPy expressions, never strings or containers.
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

Execution requires an OS sandbox. There is no unisolated fallback:

1. **Static check (AST):** imports limited to `math`, `cmath`, `fractions`, `decimal`,
   `statistics`, `itertools`, `sympy`. No `_`-prefixed attributes, no `eval`/`exec`/`open`/
   `getattr`, no `sympify`/`parse_expr`/`lambdify`, strings only as symbol names or final structured output data
   (SymPy can evaluate string inputs).
2. **Math imports:** imports return facades exposing only the functions/classes/constants
   listed in `answer_sandbox.ALLOWED_MEMBERS`, rather than real module objects. Dotted imports,
   wildcard imports and unlisted imported names are rejected. For example, neither
   `from fractions import sys` nor an alias accessing `fractions.sys` exposes host modules.
3. **Child process:** `python -I`, empty environment (no API keys or DB credentials), isolated
   working directory, restricted builtins, 10 s wall timeout, CPU/file-size limits and bounded
   stdout/stderr capture. Linux additionally enforces a 512 MiB address-space limit and 64 file descriptors.
4. **OS boundary:** Linux uses Landlock to permit reads from interpreter/dependency trees
   only. It grants no filesystem write/create/truncate permission, including to `/tmp` and the
   working directory. No writable tmpfs mounts are created. A default-deny syscall allowlist rejects sockets,
   process creation/execution, signals to other processes, cross-process memory access, shared
   memory/IPC allocation, file truncation and namespace changes. macOS uses `sandbox-exec` with
   a default-deny profile permitting runtime reads while denying writes, network access and
   process creation. The Linux memory limit is not
   available through the macOS runner; use Linux for production execution.

### Runtime setup

On Debian/Ubuntu, install the native dependencies before starting the AI service:

```bash
sudo apt-get update
sudo apt-get install libseccomp2
```

Linux x86-64 and aarch64 require a kernel with Landlock enabled (ABI 1 or newer) and permission
to apply seccomp filters. The Dockerfile includes libseccomp2. The runner uses no namespaces,
privileged containers, Docker socket or relaxed outer security policy. It works with Docker
Desktop's default policy on its Landlock-enabled Linux kernel. Test on the actual host with
the offline sandbox suite below; an unsupported kernel fails closed.

`render.yaml` uses the Docker runtime so Render installs the same native dependencies. The
image respects Render's `PORT` variable and defaults to 8080 locally. `/health` runs a numerical
readiness probe and reports 503 if isolation or math dependencies are unavailable; successful
probes are cached. Generation checks readiness before any model call. An infrastructure failure
during execution stops immediately and returns 503, rather than spending six model retries or
reporting an empty exam as successful. Set the same `PRACTICE_EXAM_SERVICE_TOKEN` in Express and
the AI service; Compose forwards this variable and Render declares it as a private setting.

macOS uses `/usr/bin/sandbox-exec` for local development. Windows execution is disabled;
run the service/tests in a supported Linux environment. A missing sandbox executable or a
runtime policy that prevents isolation returns an execution error and never runs generated
code directly. Keep API keys and application files outside interpreter/dependency directories,
since those runtime trees are readable inside the sandbox.

## Tests

- `tests/test_answer_sandbox.py`: offline (fake LLM), covers inert output strings, import
  escapes, direct OS denial of host-file reads/network access/writes, aggregate output limits,
  timeouts and key parsing. The direct OS test deliberately bypasses AST/builtin restrictions.
- `scripts/eval_answer_sandbox.py`: 18 hand-checked math questions (`tests/fixtures/answer_sandbox_cases.json`)
  against the real model, 7 with deliberately wrong keys (simple vs compound interest,
  permutations vs combinations, ...). gpt-4o: **18/18 on two runs: 7/7 wrong keys caught,
  0/9 correct keys flagged.**

```bash
.venv/Scripts/python -m pytest tests/test_answer_sandbox.py -q
.venv/Scripts/python scripts/eval_answer_sandbox.py -v
```
