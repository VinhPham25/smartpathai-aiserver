# Practice exam concurrency: initial live measurements

Date: October 30, 2026. AI-server base revision: `454d730`, with the adaptive
batching changes in this working tree. One run per case/configuration, eight
standalone parent questions per exam. These are preliminary measurements, not
statistical evidence of an optimal concurrency limit.

Command (API credentials supplied privately in the environment):

```bash
python scripts/benchmark_practice_exam_batching.py --configs 4:4 6:6 4:8 --repeats 1
```

The benchmark ran in a disposable container using the existing local AI-server
image, mounted source read-only, with the declared SymPy 1.14.0 dependency installed.
It used only the script's synthetic graphs/exams and accessed no database.
Timings include source layout extraction, detailed extraction, graph mapping and
generation. The model and API routing used the existing local configuration.
No service ports were published.

| Sandbox/text concurrency | Case | Seconds | Valid/total | Sandbox calls | Failed executions | Retries |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4/4 | math | 66.195 | 8/8 | 10 | 2 | 2 |
| 4/4 | science | 43.714 | 8/8 | 0 | 0 | 0 |
| 4/4 | history | 42.602 | 8/8 | 0 | 0 | 0 |
| 6/6 | math | 46.122 | 8/8 | 12 | 4 | 4 |
| 6/6 | science | 31.809 | 8/8 | 0 | 0 | 0 |
| 6/6 | history | 35.115 | 8/8 | 0 | 0 | 0 |
| 4/8 | math | 55.595 | 8/8 | 13 | 5 | 5 |
| 4/8 | science | 28.279 | 8/8 | 0 | 0 | 0 |
| 4/8 | history | 30.510 | 8/8 | 0 | 0 | 0 |

All 72 generated questions passed the existing structural/content validation.
All recovered question counts were eight, and all sandbox flags matched the
expected task classification. The science case is conceptual experimental design;
the history case is textual evidence interpretation. Neither invoked Python.
“Valid” means accepted by the service validators, not independently certified
factual correctness. Generated prose answers were not independently graded.

Failed sandbox executions were recovered within the existing six-call session
budget; no question was excluded from scoring. Retries count all execution calls
after the first within a question, including exploration.

## Interpretation and defaults

Text concurrency 8 was faster than 4 on these two small conceptual workloads
(science 43.714 → 28.279 seconds; history 42.602 → 30.510 seconds).
Use 8 as the initial configurable text default.

Sandbox concurrency 6 completed successfully and was faster than the first
concurrency-4 math run, but required more retries. The second concurrency-4 math
run also had more retries, illustrating generation variability. These measurements
do not establish that concurrency caused the retry differences or that the
sandbox itself is the bottleneck. Keep the sandbox default at 4 for now; 6 is
available through `PRACTICE_EXAM_SANDBOX_CONCURRENCY`.

Before raising the sandbox default, repeat each case at least three times,
include representative complex multipart questions and check rate limits,
timeouts, valid-question throughput and answer quality. The harness defaults to
three repetitions for that purpose. The tiny fixtures do not establish a safe
upper bound for production load.

## Verification

The practice-exam, API and sandbox suites passed (88 tests before the final
extraction-classification regression was added). The added regression and all
batching/service unit tests then passed with nondefault concurrency settings
(37 tests, including that new test). This covers 89 distinct passing tests.

