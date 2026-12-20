# Practice exams

The sample exam sets the sections, topic order, question types, marks and subquestions.
The existing Neo4j study graph supplies the material for new questions. Users upload
the sample PDF; their notes are already in the graph.

Generation extracts the source structure, maps each question to graph concepts, then
creates each parent question and its dependent parts in one session. During detailed extraction,
the model sets `requires_sandbox` per parent question. Any part needing numerical or symbolic
computation, or verification of generated constraints/givens, makes the entire question use
the sandbox. Purely conceptual or textual tasks use strict structured output directly.
This is task-based: conceptual science can skip Python, while quantitative history can need it.
Missing flags default to true; uncertain classifications should also be true.
For sandbox questions the model writes code that constructs givens, checks the solutions and returns the completed
question dictionary from the restricted Python sandbox. The server saves that dictionary
directly without a subsequent model rewrite. There is no separate model review or
post-generation answer checker. Schema, choices, dependencies and points are validated
in code; invalid questions remain visible with an error and are excluded from scoring.
Recoverable diagrams become textual givens. Questions with essential information that cannot
be recovered or expressed in text retain their position with empty parts. Missing
topical support causes generation to fail. Coverage mapping uses assessed topics and tasks,
not the full sample claims; derivable results need not appear verbatim in the notes. When
valid supporting nodes exist, model-reported coverage gaps are logged as advisory notes,
not an automatic veto. This does not certify complete coverage of every question detail.

The model defaults to `gpt-6-luna`. Layout inventory, concept mapping and generation use the Responses API with high reasoning.
Per-question extraction and grading use strict JSON schemas through Chat Completions. Each question gets at most six execution
calls, including submission, each limited to ten seconds. Failed execution or schema validation
returns feedback within that same session. See
`ANSWER_SANDBOX.md` for the execution contract. Correct source interpretation and reasoning
still depend on the model; executing code does not guarantee a correct question.

Independent source extractions and sandbox generation sessions use a shared pool per AI
server process, including across simultaneous exam requests. Its limit is configured by
`PRACTICE_EXAM_SANDBOX_CONCURRENCY` (default **4**). Non-sandbox generation uses a separate
shared pool configured by `PRACTICE_EXAM_TEXT_CONCURRENCY` (default **8**). Each setting accepts
an integer from 1 to 16, read at process startup; restart the server after changing it.
Mixed generation can therefore run up to the sum of both limits (12 by default).
Each additional server process has its own pools; account for that when sizing provider load.
Results retain source order;
dependent parts and execution retries stay in one worker. Invalid content affects only its
question. Provider/network failures still fail the request and cancel queued work; already
running calls finish. Layout inventory precedes parallel extraction; concept mapping then
precedes parallel generation. Extraction uses the sandbox pool limit regardless of subject.
These settings control concurrent parent-question sessions, not questions packed into one
prompt or the provider Batch API. Each question gets a
compact list of other question topics instead of the text of all previously generated items.

### Comparing concurrency limits

Keep sandbox concurrency at 4 until live measurements justify raising it. The higher text
default is an initial tuning value, not a demonstrated throughput guarantee. Increasing
concurrency can hit provider rate limits even when Python execution is inexpensive.

With dependencies and API credentials already supplied privately in the environment, run:

```bash
python scripts/benchmark_practice_exam_batching.py --configs 4:4 6:6 4:8 --repeats 3
```

This makes paid model calls using public synthetic math, conceptual science and history
exams with eight standalone questions each. It reads no database and prints JSON metrics
only. Use `--cases math` or `--cases science history` for narrower comparisons. Each row
reports elapsed seconds, time per valid question, valid/invalid counts, sandbox calls,
execution failures, retries and sandbox-classification mismatches. A retry means any
execution after the first in a question, including exploratory calls. Compare identical
cases across configurations and repeat runs; check the recovered question count is eight.
Timing includes layout extraction and graph mapping. An `error_type` row stops the benchmark;
it is a failed request, not a performance result. Do not tune defaults from failed requests.
The tiny fixtures exercise scheduling and routing; also test representative multipart exams
and review generated answers before drawing conclusions about production quality.

The sample wording remains available as a reference. The generation prompt requires fresh
wording and substantive changes to givens/scenarios, preserving assessed skills and difficulty;
each item must change a meaningful claim, given or scenario, rather than only its wording or variables.

Extraction inventories printed sections, questions and response-group counts, then reads each
question using PDF text plus page images. It preserves explicit per-item marks and divides a
group total equally only when no individual allocation is printed. Missing layout totals stay
unknown until detailed extraction; they do not erase recovered per-item marks. Without printed sections,
questions belong to one `Exam` section. Samples are limited to 40 pages.

Repeated items have `group_label` and `group_instructions`. `binary` preserves labels such as
Possible/Impossible. `multi_select` stores a JSON array of exact choice texts and grading
compares sets, independent of selection order. The UI supports grouped controls and KaTeX math.

## Running locally

The AI server needs `OPENAI_API_KEY`, `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`
and `PRACTICE_EXAM_SERVICE_TOKEN`. Set the same service token in Express.
Generation requires a healthy OS sandbox as described in `ANSWER_SANDBOX.md`
(Landlock and libseccomp on Linux, `sandbox-exec` on macOS). Readiness is checked before model
calls and reported at `/health`; unavailable execution returns 503. There is no unisolated fallback.
`PRACTICE_EXAM_MODEL` optionally overrides the model (default: `LLM_MODEL`). Set `LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL` to use a non-OpenAI provider; OpenAI-only options (Responses API, reasoning effort) are then omitted automatically. `OPENAI_API_BASE_URL` routes calls
through an OpenAI-compatible test bridge when configured.

Point both servers at disposable databases when testing. For a local Docker Neo4j
published on port 7688, use `bolt://host.docker.internal:7688` in the AI container.

```bash
cd smartpathai-aiserver
docker build -t smartpathai-aiserver .
docker run --rm -p 8000:8080 --env-file /path/to/local-test.env smartpathai-aiserver
```

In a second terminal:

```bash
cd Smart-Path-AI/server
MONGO_URI=mongodb://127.0.0.1:27028/smartpath_exam_local \
PYTHON_SERVICE_URL=http://127.0.0.1:8000 \
PRACTICE_EXAM_SERVICE_TOKEN=your-matching-local-token \
npm run dev
```

API docs: <http://localhost:8000/docs>. The command above starts Express only.

## API and storage

The UI should call Express at `/api/practice-exams`. Express checks chat ownership,
resolves the graph ID, stores the private exam in MongoDB and returns questions
without the answer key. Attempts support draft saving, submission and saved results.
Exams and attempts use separate collections; quiz progress is not updated.

See [the UI integration guide](../Smart-Path-AI/PRACTICE_EXAM_UI.md) for the Express
routes and request examples. The React practice-exam panel supports grouping, selections and KaTeX math.

## Python API

These endpoints are internal. Both require `X-Practice-Exam-Token`, matching
`PRACTICE_EXAM_SERVICE_TOKEN`. Use Express for browser requests.

### Generate — `POST /practice-exam/generate`

Send `multipart/form-data`:

| Field | Required | Value |
| --- | --- | --- |
| `graph_id` | Yes | Existing study graph ID, resolved by Express from the user's chat |
| `practice_exam` | Yes | Sample exam PDF, up to 10 MB |

The former `notes` upload field is no longer accepted as study material.

```bash
curl http://localhost:8000/practice-exam/generate \
  -H "X-Practice-Exam-Token: $PRACTICE_EXAM_SERVICE_TOKEN" \
  -F graph_id=your-local-graph-id \
  -F practice_exam=@sample.pdf
```

The response has this shape (objects abbreviated):

```json
{
  "status": "success",
  "schema_version": 2,
  "format": { "title": "...", "sections": [] },
  "exam": { "schema_version": 2, "title": "...", "total_points": 5, "sections": [] }
}
```

`format` is the extracted blueprint, including source question examples. `exam` is
the generated private exam. Store both on the server; do not forward them raw to the browser.

The exam contains title, instructions, optional `time_limit_minutes`, total points
and ordered sections. Each section has a name, instructions and questions. Each
question has `id`, printed `label`, shared `stem`, `concept_ids` and ordered `parts`.
Every successful question has parts, including standalone questions. Invalid generated questions
have an error and may retain their parts for display only. Questions with no generated content
have empty parts.

Each part contains `id`, `label`, `type`, `prompt`, `choices`, `points`, `depends_on`
and private `answer`, `explanation`, `rubric`. Supported types are `mcq`, `tf`,
`binary`, `multi_select`, `short_answer`, `long_answer` and `numeric`. Dependencies reference earlier parts
in the same question. Express removes the private fields before returning the exam.

### Grade — `POST /practice-exam/grade`

Send JSON with the complete saved private exam and the submitted answers:

```json
{
  "exam": { "schema_version": 2, "title": "...", "total_points": 5, "sections": [] },
  "answers": [{ "part_id": "q1-p1", "user_answer": "0.1 mol" }]
}
```

The `exam` above is abbreviated; replace it with the full `exam` object from generation.
Express loads this from MongoDB. The browser supplies answers only, never the grading key.

```bash
curl http://localhost:8000/practice-exam/grade \
  -H "X-Practice-Exam-Token: $PRACTICE_EXAM_SERVICE_TOKEN" \
  -H "Content-Type: application/json" \
  --data-binary @submission.json
```

Example response for a one-part exam:

```json
{
  "status": "success",
  "score": 2,
  "total": 2,
  "results": [{
    "part_id": "q1-p1",
    "points_earned": 2,
    "points_possible": 2,
    "isCorrect": true,
    "feedback": "Correct calculation and units.",
    "correct_answer": "0.1 mol",
    "explanation": "Divide mass by molar mass."
  }]
}
```

MCQ answers must use the full choice text; true/false answers use `True` or `False`.
Both use exact comparison after trimming and case normalization. Written and numeric
parts are graded together per parent question using rubrics and partial credit.
Omitted answers score zero; `isCorrect` means full credit. Duplicate or unknown
part IDs and inconsistent point totals are rejected. Grading does not update quiz progress.

### Errors

| Status | Meaning |
| --- | --- |
| `400` | Sample filename is not a PDF |
| `401` | Missing or incorrect service token |
| `404` | Study graph not found |
| `413` | PDF exceeds 10 MB |
| `422` | Invalid request, unsupported sample, missing graph coverage or failed validation |
| `502` | Generation or grading service failed |
| `503` | Service token is not configured |

Errors use `{ "detail": ... }`; request validation may return a list of field errors.

## Limitations

- Sample PDF: 10 MB, 60,000 characters; at most 40 questions and 100 parts.
- Essential diagrams cannot be reproduced; affected questions are shown as generation failures.
  Scanned PDFs need the parser's Document AI credentials.
- Missing material in the study graph cannot be recovered during generation.
- The generator can still make interpretation, reasoning or coding errors.
- Generation is synchronous; large exams may time out. There is no background queue.
- The time limit is informational. Deleting a chat does not delete its stored exams.

## Tests

From the AI server directory:

```bash
python -m unittest tests.test_practice_exam tests.test_practice_exam_api -v
```

The unit tests mock graph and model responses; they do not access databases or OpenAI.
The Express test commands are in the UI integration guide.
