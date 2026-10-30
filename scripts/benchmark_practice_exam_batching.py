"""Live, paid-model benchmark; prints metrics only, never exam/graph/environment data.

Run from the repo root with dependencies and API credentials in the environment:
  python scripts/benchmark_practice_exam_batching.py --configs 4:4 6:6 4:8 --repeats 3
Each config is SANDBOX_CONCURRENCY:TEXT_CONCURRENCY. No database is accessed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
import json
import logging
from pathlib import Path
import sys
from threading import Lock, local
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import practice_exam as pe


def cases():
    """Small public, synthetic workloads; eight independent parents exercise 4 vs 6 vs 8."""
    subjects = {
        'math': ('Linear equations', 'For ax + b = c with a nonzero, x = (c-b)/a.',
                 [f'Solve {i+2}x + {i+1} = {4*(i+2)+i+1}. Show your work.' for i in range(8)], True),
        'science': ('Experimental design',
                    'An independent variable is deliberately changed. A dependent variable is measured. '
                    'Controlled variables are kept constant. A control group provides a comparison. '
                    'Confounding variables can provide alternative explanations.',
                    ['Explain why a control group helps interpret an experiment.',
                     'Explain why a researcher should keep temperature constant when testing light.',
                     'Distinguish the independent and dependent variables in a plant growth experiment.',
                     'Describe how a confounding variable weakens a causal conclusion.',
                     'Explain the purpose of changing only one independent variable.',
                     'Explain why a comparison group should experience the same background conditions.',
                     'Distinguish a measured outcome from a controlled variable.',
                     'Describe a flaw in testing two treatments while also changing temperature.'], False),
        'history': ('Historical evidence',
                    'A primary source is evidence created during the period studied, such as a diary. '
                    'A secondary source interprets past events using evidence. Corroboration compares '
                    'independent sources. Author perspective, purpose and audience can shape an account. '
                    'An account can be useful evidence even when biased.',
                    ['Explain how a diary can serve as a primary source.',
                     'Explain why historians compare independent accounts.',
                     'Distinguish an eyewitness letter from a later historical interpretation.',
                     'Explain how intended audience can shape an account.',
                     'Explain why a biased account can still be useful evidence.',
                     'Describe how an author’s purpose affects source interpretation.',
                     'Explain why a later textbook is a secondary source.',
                     'Describe how conflicting accounts can inform historical investigation.'], False),
    }
    for name, (topic, notes, questions, expected) in subjects.items():
        yield name, {
            'nodes': [{'id': 'topic', 'labels': ['Topic'],
                       'properties': {'name': topic, 'text': notes, 'topicID': 'benchmark-topic'}}],
            'relationships': [],
        }, ('Benchmark practice exam\nOne section: Exam. Medium difficulty. '
            'Each numbered question is standalone, worth 1 point.\n' +
            '\n'.join(f'{i}. {q}' for i, q in enumerate(questions, 1))), expected


def run_case(graph, source, expected):
    counts = {'sandbox_calls': 0, 'sandbox_failures': 0, 'sandbox_retries': 0}
    lock, state = Lock(), local()
    execute, generate = pe.execute_python, pe._generate_question

    @wraps(execute)
    def measured_execute(code):
        result = execute(code)
        with lock:
            counts['sandbox_calls'] += 1
            counts['sandbox_failures'] += int(not result['ok'])
            counts['sandbox_retries'] += int(getattr(state, 'calls', 0) > 0)
        state.calls = getattr(state, 'calls', 0) + 1
        return result

    def measured_generate(slot, prompt):
        state.calls = 0
        return generate(slot, prompt)

    started = time.perf_counter()
    try:
        with patch.object(pe, 'execute_python', measured_execute), \
             patch.object(pe, '_generate_question', measured_generate):
            result = pe.generate_practice_exam(graph, source)
        questions = [q for s in result['exam']['sections'] for q in s['questions']]
        slots = [q for s in result['format']['sections'] for q in s['questions']]
        valid = sum(not q['error'] for q in questions)
        elapsed = time.perf_counter() - started
        return {**counts, 'seconds': round(elapsed, 3), 'questions': len(questions),
                'valid': valid, 'invalid': len(questions) - valid,
                'seconds_per_valid': round(elapsed / valid, 3) if valid else None,
                'expected_questions': 8,
                'sandbox_classification_mismatches': sum(q['requires_sandbox'] != expected for q in slots)}
    except Exception as exc:
        # Provider exceptions can contain request data; report only the class name.
        return {**counts, 'seconds': round(time.perf_counter() - started, 3),
                'error_type': type(exc).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', nargs='+', default=['4:4', '6:6', '4:8'])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--cases', nargs='+', choices=['math', 'science', 'history'],
                        default=['math', 'science', 'history'])
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    configs = []
    for config in args.configs:
        try:
            sandbox, text = map(int, config.split(':'))
            if not (1 <= sandbox <= 16 and 1 <= text <= 16):
                raise ValueError
        except ValueError:
            parser.error('configs must be SANDBOX:TEXT with each limit between 1 and 16')
        configs.append((sandbox, text))
    logging.disable(logging.CRITICAL)
    # Alternate configurations each repetition to reduce ordering effects.
    for repeat in range(args.repeats):
        for sandbox, text in configs:
            with ThreadPoolExecutor(max_workers=sandbox) as sandbox_pool, \
                 ThreadPoolExecutor(max_workers=text) as text_pool, \
                 patch.object(pe, '_GENERATION_POOL', sandbox_pool), \
                 patch.object(pe, '_TEXT_GENERATION_POOL', text_pool):
                for name, graph, source, expected in cases():
                    if name in args.cases:
                        metrics = run_case(graph, source, expected)
                        print(json.dumps({'case': name, 'repeat': repeat + 1,
                            'sandbox_concurrency': sandbox, 'text_concurrency': text, **metrics}), flush=True)
                        if 'error_type' in metrics:
                            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
