# Practice Exam API

Generates a practice exam whose **content** comes from a student's notes and whose **format**
(sections, question types, counts, point values, difficulty) copies an uploaded practice exam.

Code: `practice_exam.py` (pipeline + schemas), endpoints in `api.py`.

## How it works

1. Extract text from the notes PDF(s) and the practice exam PDF (`PDFParser`).
2. **Read format:** one LLM call reads the practice exam and returns an `ExamFormat`: per
   section, the question type, count, points, what the questions make students *do*
   (recall vs. calculate vs. multi-step), and one example question to imitate.
3. **Write exam:** one LLM call per section writes new questions from the notes in that
   style. Malformed questions (mcq without valid choices, tf without True/False) are
   dropped and the section is retried once.

Nothing is written to Neo4j or Mongo. Saving exams is the Express server's job.

## `POST /practice-exam/generate`

`multipart/form-data`:

| field | type | notes |
|---|---|---|
| `notes` | PDF file, repeatable | one or more notes PDFs |
| `practice_exam` | PDF file | the exam whose format to copy |

```bash
curl -X POST localhost:8000/practice-exam/generate \
  -F notes=@chem_notes.pdf -F practice_exam=@chem_practice_exam.pdf
```

Takes ~20-40s. Response:

```jsonc
{
  "status": "success",
  "format": {                       // ExamFormat: useful for debugging / showing "based on"
    "title": "CHEM 1211 Practice Exam 2",
    "time_limit_minutes": 50,
    "difficulty": "medium",
    "style_notes": "...",
    "sections": [
      { "name": "Part I: Multiple Choice", "question_type": "mcq", "count": 5,
        "points_each": 3, "instructions": "Choose the best answer.",
        "task": "...", "example_question": "..." }
    ]
  },
  "exam": {                         // PracticeExam: what the frontend renders
    "title": "CHEM 1211 Practice Exam 2",
    "instructions": null,
    "time_limit_minutes": 50,
    "total_points": 41,
    "sections": [
      {
        "name": "Part I: Multiple Choice",
        "instructions": "Choose the best answer.",
        "questions": [
          {
            "id": "3f9a1c2e",
            "type": "mcq",            // mcq | tf | short_answer | long_answer | numeric
            "prompt": "What is the molar mass of CO2?",
            "choices": ["32.00 g/mol", "28.02 g/mol", "44.01 g/mol", "12.01 g/mol"], // mcq only, else null
            "answer": "44.01 g/mol",  // mcq: exact choice text; tf: "True"/"False"
            "explanation": "...",
            "points": 3,
            "topic": "Molar mass"
          }
        ]
      }
    ]
  }
}
```

Errors: `400` a file isn't a PDF; `422` no text could be extracted; `500` anything else.

**Frontend note:** `answer` and `explanation` are in the payload. Hide them until the exam is
submitted (or strip them in Express before sending to the browser).

## `POST /practice-exam/grade`

```json
{
  "answers": [
    { "question_id": "3f9a1c2e", "type": "mcq", "prompt": "...",
      "correct_answer": "44.01 g/mol", "user_answer": "44.01 g/mol", "points": 3 }
  ]
}
```

mcq/tf are compared exactly (case-insensitive). numeric/short_answer/long_answer are graded
by the LLM via `verify_user_answer`. Unlike `/verify-answer`, this does **not** update
knowledge-graph confidence scores.

```json
{
  "status": "success", "score": 13, "total": 25,
  "results": [ { "question_id": "3f9a1c2e", "isCorrect": true,
                 "feedback": "Correct!", "points_earned": 3 } ]
}
```

## Known limitations / next steps

- **Answer key math can be wrong.** gpt-4o-mini occasionally miscalculates the model answer
  on computation questions (seen in testing: a molarity answer off by 2x). Fix idea: a
  second "solve and check" pass per numeric/long_answer question.
- Scanned/handwritten PDFs need the Google Document AI keys (`keys/*.json`).
- Inputs are truncated (notes 60k chars, exam 30k chars); max 40 questions.
- Not yet linked to the knowledge graph. Sprint 2: map `topic` to graph nodes so exam
  results update confidence scores.

## Test fixtures

`tests/fixtures/practice_exam/` has a sample chemistry notes PDF and practice exam PDF.
