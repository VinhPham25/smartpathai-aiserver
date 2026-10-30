"""Offline routing, validation and shared concurrency checks."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from unittest.mock import Mock, patch

import practice_exam as pe
from tests.test_practice_exam import blueprint, graph, FakeModel


class BatchingTests(unittest.TestCase):
    def test_extraction_preserves_model_sandbox_classification(self):
        class ConceptualModel(FakeModel):
            def invoke(self, prompt):
                content = super().invoke(prompt)
                if self.schema.__name__ == 'ExtractedQuestion':
                    content.requires_sandbox = False
                return content

        with patch.object(pe, '_llm', side_effect=lambda **kwargs: ConceptualModel()):
            result = pe.extract_exam_format('Conceptual exam')
        self.assertFalse(result.sections[0].questions[0].requires_sandbox)

    def test_missing_flag_defaults_to_sandbox_and_rejects_string_flags(self):
        slot = blueprint().sections[0].questions[0]
        self.assertTrue(slot.requires_sandbox)
        self.assertTrue(pe.QuestionBlueprint.model_validate(
            slot.model_dump(exclude={'requires_sandbox'})).requires_sandbox)
        with self.assertRaises(ValueError):
            pe.QuestionBlueprint.model_validate({**slot.model_dump(), 'requires_sandbox': 'false'})

    def test_non_sandbox_generation_uses_structured_output_without_execution(self):
        slot = blueprint().sections[0].questions[0]
        slot.requires_sandbox = False
        model = Mock()
        expected = object()
        model.with_structured_output.return_value.invoke.return_value = expected
        with patch.object(pe, '_llm', return_value=model), patch.object(pe, 'execute_python') as execute:
            self.assertIs(pe._generate_question(slot, 'Generate'), expected)
        model.bind_tools.assert_not_called()
        model.with_structured_output.assert_called_once()
        execute.assert_not_called()

    def test_text_path_preserves_validation_and_omits_execution_instructions(self):
        for invalid in (False, True):
            b = blueprint()
            b.sections[0].questions[0].requires_sandbox = False
            prompts = []

            def generate(slot, prompt):
                prompts.append(prompt)
                schema = pe._question_schema(slot)
                content = schema(stem='', **{
                    slot.parts[0].id: pe._PartContent(prompt='Compute?', answer='2', explanation='Given', rubric='Exact'),
                    slot.parts[1].id: pe._MCQContent(prompt='Choose?', explanation='Given',
                        choices=['1', '2', '3', '4'] if not invalid else ['1', '1', '3', '4'],
                        correct_choice_index=1, rubric='Exact')})
                return content

            with patch.object(pe, 'extract_exam_format', return_value=b), \
                 patch.object(pe, '_map_questions', return_value={'q1': ['n1']}), \
                 patch.object(pe, '_generate_question', side_effect=generate):
                result = pe.generate_practice_exam(graph(), 'sample')
            q = result['exam']['sections'][0]['questions'][0]
            self.assertEqual(bool(q['error']), invalid)
            self.assertEqual(result['exam']['total_points'], 0 if invalid else 5)
            self.assertNotIn('Use execute_python', prompts[0])
            self.assertIn('structured output schema', prompts[0])

    def test_mixed_jobs_share_type_limits_across_requests_and_preserve_order(self):
        release, ready = Event(), Event()
        lock = Lock()
        active = {'sandbox': 0, 'text': 0}
        peak = dict(active)

        def work(job):
            kind, index = job
            with lock:
                active[kind] += 1
                peak[kind] = max(peak[kind], active[kind])
                if active == {'sandbox': 2, 'text': 3}:
                    ready.set()
            try:
                self.assertTrue(release.wait(5))
                return job
            finally:
                with lock:
                    active[kind] -= 1

        jobs = [(kind, i) for i in range(6) for kind in ('sandbox', 'text')]
        with ThreadPoolExecutor(max_workers=2) as sandbox, \
             ThreadPoolExecutor(max_workers=3) as text, \
             ThreadPoolExecutor(max_workers=2) as requests:
            def run():
                return list(pe._parallel(work, jobs,
                    pool_for_job=lambda job: sandbox if job[0] == 'sandbox' else text))
            pending = [requests.submit(run) for _ in range(2)]
            try:
                self.assertTrue(ready.wait(5))
            finally:
                release.set()
            self.assertEqual([f.result(timeout=5) for f in pending], [jobs, jobs])
        self.assertEqual(peak, {'sandbox': 2, 'text': 3})

    def test_config_limits_are_bounded(self):
        for value in ('0', '-1', '17', 'six'):
            with patch.dict(pe.os.environ, {'TEST_EXAM_LIMIT': value}):
                with self.assertRaises(ValueError):
                    pe._worker_limit('TEST_EXAM_LIMIT', 4)
        with patch.dict(pe.os.environ, {'TEST_EXAM_LIMIT': '6'}):
            self.assertEqual(pe._worker_limit('TEST_EXAM_LIMIT', 4), 6)


if __name__ == '__main__':
    unittest.main()
