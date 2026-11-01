# Practice exam evaluation

Issue #58. How well does generation reproduce an uploaded exam, and do two generations from
the same upload repeat questions?

## Setup

- **5 subjects**: linear algebra, calculus, probability, US history, cell biology (3 that use the
  math sandbox, 2 that don't). Each has hand-written notes and an **easy** and a **hard** sample
  exam (`tests/fixtures/practice_exam_eval/`). Hard exams have multi-part questions with
  dependencies, select-all, proofs and essays.
- `expected.json` holds the true structure of each sample exam (questions, parts, types, points).
- Notes become an in-memory graph in `showGraph` format, so **Neo4j is never touched**.
- Every exam was generated **twice** with the real pipeline (`gpt-6-luna`), giving 20 exams and 100 questions.
- Scoring: structure is compared exactly; a separate model call rates difficulty and similarity
  (blind to which question is the original, order randomized); math answers are re-solved by
  `answer_sandbox.verify_answer` without seeing the key. Every alarming number below was checked by hand.

```bash
.venv/Scripts/python scripts/eval_practice_exam.py                 # ~25 min, writes .tmp/practice_exam_eval/<time>/
.venv/Scripts/python scripts/eval_practice_exam.py --topics calculus --levels easy --runs 1
.venv/Scripts/python scripts/eval_practice_exam.py --rescore .tmp/practice_exam_eval/<time>   # re-judge only
```

## Bugs found and fixed (in this PR)

| bug | effect | fix |
|---|---|---|
| Raw f-string check broken on **Python 3.12** | Every `rf"..."` with LaTeX was rejected, so the model burned its 6 tries. **7 of 10 questions failed** in the first trial. Docker (3.11) was unaffected, which is why it hid. | Judge f-string pieces by the enclosing f-string's prefix |
| Sandbox stdin used **cp1252 on Windows** | Code containing `−` or `√` crashed ('charmap' error). Caused both failures in the full run. | UTF-8 both ways |
| Answer-key reader ignored **LaTeX** | `\frac{8}{5}` read as 8 and 5, `-\$0.75` lost its sign: 9 false "wrong key" alarms | Normalize LaTeX first |

Each has a regression test in `tests/test_answer_sandbox.py`.

## Results (20 exams, after the 3.12 fix, before the Windows fix)

| | result |
|---|---|
| Exams generated | **20/20**, 1.5–3 min each (avg ~2 min) |
| Questions that failed | **2/100**, both the Windows unicode bug (now fixed) |
| Structure (counts, part types, points) | **100%** on every generated question: multi-part, select-all and dependent parts all preserved |
| Tests the same skill as the source | **97/98** |
| Math answer keys re-solved independently | **26 agree, 0 actually wrong**. The 1 flagged mismatch is the checker's mistake (empirical rule: key 81.5% is correct). 19 weren't single-number answers. |
| Difficulty, easy sources (1–5 scale) | source 1.16, generated 1.30 |
| Difficulty, hard sources | source 2.35, generated 2.65; generated was harder on 13/48, easier on 0/48 |
| Same question in both runs (judge) | 18/48 pairs. See below. |
| Near-copy of the source question (judge) | 37/98, mostly easy recall questions. See below. |

Generation used about 315 model calls, **613k input and 295k output tokens** for all 20 exams,
roughly 30k in / 15k out per exam. Each scoring pass used about 190 calls and 85k tokens.

## What the numbers mean

**Structure and correctness are solid.** Every generated exam matched its source's layout
exactly, and no generated math key was wrong.

**Difficulty runs slightly high.** Generated questions are never easier than the source and are
harder about 25% of the time. US history hard was the largest gap (2.8 → 3.4), mostly because
added "assume..." conditions and longer prompts make the questions heavier to read. Worth
watching; not a problem yet.

**Randomness is the real weakness**, but the 18/48 overstates it. Checking the pairs by hand:
- **Real repeats.** Calculus easy Q1 used the *identical* function `-4x^3 + 7x - 9` in both runs.
  Math questions sometimes land on the same numbers.
- **Unavoidable for recall.** "Which phase has chromosomes lined up in the middle?" can only be
  metaphase. With a small note set, easy recall questions converge on the same fact.
- **Over-strict judging.** The fencing optimization used 420 m vs 480 m: different work, but flagged.

The "near-copy of source" count follows the same pattern: easy recall questions (definitions,
single facts) stay close to the source because there is little to vary; hard questions rarely
copy (US history hard 0/10, linear algebra hard 1/9).

## Recommendations

1. **Pass the previous exam's questions** (or a random seed) into generation when the same sample
   is uploaded again, with "do not reuse these givens or facts." Cheapest fix for repeats.
2. For **recall questions**, have the mapping step pick a *different supporting concept* on
   regeneration instead of rephrasing the same fact.
3. Consider telling the generator that matching difficulty means **not adding extra conditions**
   (US history / cell bio hard trended harder and wordier).
4. Run the AI server on **3.11** (as Docker does) or keep these fixes. Anyone running natively on
   3.12 was losing most questions before this PR.
