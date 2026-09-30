# Practice exams

The sample exam sets the sections, topic order, question types, marks and subquestions.
The existing Neo4j study graph supplies the material for new questions. Users upload
the sample PDF; their notes are already in the graph.

Generation extracts that structure, maps each question to graph concepts, then generates
and checks the questions. Missing topic coverage or invalid questions cause generation
to fail. Multipart questions are generated together to preserve shared context.

This uses LangChain structured output, with `gpt-4o` by default. It has its own generation
pipeline; it does not use the quiz generator, an agent or a retrieval chain.

## Running locally

The AI server needs `OPENAI_API_KEY`, `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`
and `PRACTICE_EXAM_SERVICE_TOKEN`. Set the same service token in Express.
`PRACTICE_EXAM_MODEL` optionally overrides the model.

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
routes and request examples. There is no practice-exam UI yet.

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
Every question has parts, including standalone questions.

Each part contains `id`, `label`, `type`, `prompt`, `choices`, `points`, `depends_on`
and private `answer`, `explanation`, `rubric`. Supported types are `mcq`, `tf`,
`short_answer`, `long_answer` and `numeric`. Dependencies reference earlier parts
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
- Essential diagrams are unsupported. Scanned PDFs need the parser's Document AI credentials.
- Missing material in the study graph cannot be recovered during generation.
- Model checks can still miss answer errors or reject usable questions.
- Generation is synchronous; large exams may time out. There is no background queue.
- The time limit is informational. Deleting a chat does not delete its stored exams.

## Tests

From the AI server directory:

```bash
python -m unittest tests.test_practice_exam tests.test_practice_exam_api -v
```

The unit tests mock graph and model responses; they do not access databases or OpenAI.
The Express test commands are in the UI integration guide.
