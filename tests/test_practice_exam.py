"""Deterministic service tests. Run: python -m unittest tests.test_practice_exam -v."""
import asyncio
import json
import unittest
import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, ToolMessage

import practice_exam as pe


def blueprint():
    return pe.ExamBlueprint(title='Solutions', difficulty='medium', style_notes='Calculate then explain',
        sections=[pe.SectionBlueprint(name='Part I', instructions='Show work', questions=[
            pe.QuestionBlueprint(id='q1', label='1', topic='Molarity', task='Calculate and interpret',
                example_question='Find moles then concentration', parts=[
                    pe.PartBlueprint(id='q1-a', label='a', type='numeric', points=2, topic='Moles', task='Calculate moles'),
                    pe.PartBlueprint(id='q1-b', label='b', type='mcq', points=3, topic='Molarity', task='Choose concentration', depends_on=['q1-a']),
                ])])])


def question():
    return pe.ExamQuestion(id='q1', label='1', stem='Two moles in one liter', concept_ids=['topic-molarity'], parts=[
        pe.ExamPart(id='q1-a', label='a', type='numeric', prompt='How many moles?', answer='2 mol',
                    explanation='Given in the scenario', rubric='One point method, one point answer', points=2),
        pe.ExamPart(id='q1-b', label='b', type='mcq', prompt='Concentration?', choices=['1 M', '2 M', '3 M', '4 M'],
                    answer='2 M', explanation='M = n/V', rubric='Exact choice', points=3, depends_on=['q1-a']),
    ])


def exam():
    return pe.PracticeExam(title='Solutions', total_points=5,
        sections=[pe.ExamSection(name='Part I', questions=[question()])])


def graph():
    return {'nodes': [
        {'id': 'n1', 'labels': ['Topic'], 'properties': {'name': 'Molarity', 'topicID': 'topic-molarity',
            'graphId': 'test', 'confidence': 0.5, 'embedding': [0.1, 0.2]}},
        {'id': 'n2', 'labels': ['Formula'], 'properties': {'name': 'Molar concentration', 'text': 'M = n/V'}},
        {'id': 'n3', 'labels': ['User'], 'properties': {'name': 'Private user'}},
    ], 'relationships': [{'source': 'n1', 'target': 'n2', 'type': 'HAS_FORMULA'}]}


def generated_question(schema):
    return schema(stem=question().stem, **{
        'q1-p1': pe._PartContent(**{k: getattr(question().parts[0], k)
                                  for k in ['prompt', 'answer', 'explanation', 'rubric']}),
        'q1-p2': pe._MCQContent(prompt='Concentration?', choices=['1 M', '2 M', '3 M', '4 M'],
                               correct_choice_index=1, explanation='M = n/V', rubric='Exact choice'),
    })


class FakeModel:
    def with_structured_output(self, schema, **kwargs):
        self.schema = schema
        return self
    def bind_tools(self, tools, **kwargs):
        self.schema = pe._GeneratedQuestion
        self.tool_mode = True
        return self
    def invoke(self, prompt):
        if getattr(self, 'tool_mode', False):
            self.tool_mode = False
            output = json.loads(prompt[0].content.split('\nOUTPUT SCHEMA:\n')[1])
            self.schema = pe.create_model('_GeneratedQuestion', __base__=pe._GeneratedQuestion, **{
                key: (pe._MCQContent if value.get('$ref', '').endswith('/_MCQContent')
                      else pe._MultiSelectContent if value.get('$ref', '').endswith('/_MultiSelectContent')
                      else pe._PartContent, ...) for key, value in output['properties'].items() if key != 'stem'})
            content = self.invoke(prompt)
            self.tool_mode = True
            return AIMessage(content='', tool_calls=[{'id': 'final', 'name': 'execute_python',
                'args': {'code': 'answer = ' + repr(content.model_dump())}}])
        if self.schema is pe._ExamLayout:
            return pe._ExamLayout(**blueprint().model_dump(exclude={'sections'}), sections=[
                pe._SourceSection(name='Part I', instructions='Show work', questions=[
                    pe._SourceQuestion(label='1', pages=[1], groups=[pe._SourceGroup(label='', item_count=2, total_points=5)])])])
        if self.schema.__name__ == 'ExtractedQuestion':
            slot = blueprint().sections[0].questions[0]
            return self.schema(**slot.model_dump(exclude={'parts'}), group_0=[p.model_dump() for p in slot.parts])
        if self.schema.__name__ == 'ExamConceptMappings':
            return self.schema(q1=pe._Mapping(concept_ids=['n1']))
        if self.schema.__name__ == '_GeneratedQuestion':
            return generated_question(self.schema)
        raise AssertionError(f'Unexpected schema: {self.schema}')
    async def ainvoke(self, prompt):
        return pe._QuestionGrade(results=[pe._PartGrade(part_id='q1-a', points_earned=1, feedback='Correct method, incorrect final value')])


class PracticeExamTests(unittest.TestCase):
    def test_question_requests_retry_transient_errors_but_not_timeouts_or_bad_requests(self):
        request = httpx.Request('POST', 'https://example.test/responses')
        cases = [
            (APIConnectionError(request=request), True),
            (RateLimitError('rate limited', response=httpx.Response(429, request=request), body=None), True),
            (APIStatusError('unavailable', response=httpx.Response(503, request=request), body=None), True),
            (APITimeoutError(request=request), False),
            (APIStatusError('bad request', response=httpx.Response(400, request=request), body=None), False),
        ]
        for error, retry in cases:
            with self.subTest(error=type(error).__name__), patch.object(pe.time, 'sleep'):
                model = Mock()
                model.invoke.side_effect = [error, 'success']
                if retry:
                    self.assertEqual(pe._invoke_question_model(model, 'prompt'), 'success')
                else:
                    with self.assertRaises(type(error)):
                        pe._invoke_question_model(model, 'prompt')
                self.assertEqual(model.invoke.call_count, 2 if retry else 1)

    def test_question_generation_gets_one_longer_request_for_both_paths(self):
        for sandbox in (False, True):
            with self.subTest(sandbox=sandbox):
                slot = blueprint().sections[0].questions[0]
                slot.requires_sandbox = sandbox
                slot.parts[0].id = 'q1-p1'
                slot.parts[1].id = 'q1-p2'
                slot.parts[1].depends_on = ['q1-p1']
                content = generated_question(pe._question_schema(slot))
                with patch.object(pe, '_llm', return_value=FakeModel()) as model, \
                     patch.object(pe, 'execute_python', return_value={'ok': True, 'value': content.model_dump()}):
                    pe._generate_question(slot, 'Generate')
                model.assert_called_once_with(reasoning=True, timeout=180, max_retries=0)

    def test_other_exam_stages_keep_the_existing_request_budget(self):
        with patch('langchain_openai.ChatOpenAI') as model:
            pe._llm()
        self.assertEqual(model.call_args.kwargs['timeout'], 90)
        self.assertEqual(model.call_args.kwargs['max_retries'], 1)

    def test_timeout_is_reported_explicitly_and_excluded_from_scoring(self):
        timeout = APITimeoutError(request=httpx.Request('POST', 'https://example.test/responses'))
        with patch.object(pe, 'require_sandbox_ready'), \
             patch.object(pe, 'extract_exam_format', return_value=blueprint()), \
             patch.object(pe, '_llm', side_effect=lambda *args, **kwargs: FakeModel()), \
             patch.object(pe, '_generate_question', side_effect=timeout):
            result = pe.generate_practice_exam(graph(), 'Sample exam')
        exam = pe.PracticeExam.model_validate(result['exam'])
        self.assertIn('timed out', exam.sections[0].questions[0].error)
        self.assertEqual(exam.sections[0].questions[0].parts, [])
        self.assertEqual(exam.total_points, 0)

    def test_unavailable_sandbox_fails_before_model_calls(self):
        with patch.object(pe, 'require_sandbox_ready', side_effect=pe.SandboxUnavailable('not ready')), \
             patch.object(pe, '_llm') as model:
            with self.assertRaises(pe.SandboxUnavailable):
                pe.generate_practice_exam(graph(), 'sample')
        model.assert_not_called()

    def test_runtime_sandbox_failure_does_not_retry_generation(self):
        model = Mock()
        model.bind_tools.return_value = model
        model.invoke.return_value = AIMessage(content='', tool_calls=[{
            'id': 'execution', 'name': 'execute_python', 'args': {'code': 'answer = 42'}}])
        with patch.object(pe, '_llm', return_value=model), \
             patch.object(pe, 'execute_python', return_value={
                 'ok': False, 'unavailable': True, 'error': 'OS isolation failed'}) as execute:
            with self.assertRaises(pe.SandboxUnavailable):
                pe._generate_question(blueprint().sections[0].questions[0], 'Generate')
        execute.assert_called_once()

    def test_graph_keeps_subject_specific_neighbors_and_excludes_private_metadata(self):
        nodes, relationships = pe.graph_material(graph())
        context = pe._question_context(['n1'], nodes, relationships)
        self.assertIn('HAS_FORMULA', context)
        self.assertIn('M = n/V', context)
        self.assertNotIn('embedding', context)
        self.assertNotIn('confidence', context)
        self.assertNotIn('Private user', context)

    def test_rejects_forward_dependencies_and_excess_questions(self):
        for change in ('dependency', 'limit'):
            b = blueprint()
            q = b.sections[0].questions[0]
            if change == 'dependency': q.parts[0].depends_on = ['q1-b']
            else: b.sections[0].questions = [q] * 41
            with self.assertRaises(ValueError): pe.validate_blueprint(b)

    def test_visual_question_preserves_position_and_is_excluded_from_grading(self):
        b = blueprint()
        b.sections[0].questions[0].parts[0].id = 'q1-p1'
        b.sections[0].questions[0].parts[1].id = 'q1-p2'
        b.sections[0].questions[0].parts[1].depends_on = ['q1-p1']
        visual = b.sections[0].questions[0].model_copy(deep=True)
        visual.id, visual.label, visual.requires_visual = 'q2', '2', True
        for part in visual.parts:
            part.id = part.id.replace('q1', 'q2')
            part.depends_on = [d.replace('q1', 'q2') for d in part.depends_on]
        b.sections[0].questions.append(visual)
        pe.validate_blueprint(b)
        # FakeModel supplies only q1 mappings/content; visual q2 must never be requested.
        with patch.object(pe, 'extract_exam_format', return_value=b), \
             patch.object(pe, '_llm', side_effect=lambda *args, **kwargs: FakeModel()):
            result = pe.generate_practice_exam(graph(), 'Sample exam')
        generated = pe.PracticeExam.model_validate(result['exam'])
        good, failed = generated.sections[0].questions
        self.assertEqual([good.label, failed.label], ['1', '2'])
        self.assertIn('diagram', failed.error)
        self.assertEqual((failed.parts, failed.concept_ids), ([], []))
        self.assertEqual(generated.total_points, 5)
        graded = asyncio.run(pe.grade_practice_exam(pe.GradePracticeExamRequest(exam=generated, answers=[])))
        self.assertEqual(graded['total'], 5)
        self.assertEqual([r['part_id'] for r in graded['results']], ['q1-p1', 'q1-p2'])
        with self.assertRaises(ValueError):
            asyncio.run(pe.grade_practice_exam(pe.GradePracticeExamRequest(exam=generated, answers=[
                pe.SubmittedAnswer(part_id='q2-a', user_answer='x')])))

    def test_all_visual_questions_return_failures_without_model_calls(self):
        b = blueprint()
        b.sections[0].questions[0].requires_visual = True
        with patch.object(pe, 'extract_exam_format', return_value=b), patch.object(pe, '_llm') as model:
            result = pe.generate_practice_exam(graph(), 'Sample exam')
        model.assert_not_called()
        self.assertEqual(result['exam']['total_points'], 0)
        self.assertTrue(result['exam']['sections'][0]['questions'][0]['error'])

    def test_unverified_question_retains_parts_for_display(self):
        warning = pe.ExamQuestion(**question().model_dump(exclude={'error'}), error='Could not verify')
        self.assertEqual(len(warning.parts), 2)
        with self.assertRaises(ValueError):
            pe.ExamQuestion(id='q1', label='1', stem='', concept_ids=[], parts=[])

    def test_preserves_multipart_order_points_and_concepts(self):
        with patch.object(pe, '_llm', side_effect=lambda *args, **kwargs: FakeModel()):
            result = pe.generate_practice_exam(graph(), 'Sample exam text')
        self.assertEqual(result['exam']['total_points'], 5)
        parts = result['exam']['sections'][0]['questions'][0]['parts']
        self.assertEqual([p['id'] for p in parts], ['q1-p1', 'q1-p2'])
        self.assertEqual(parts[1]['depends_on'], ['q1-p1'])

    def test_parallel_fatal_error_does_not_wait_for_slow_earlier_question(self):
        slow_started, release = Event(), Event()
        def work(index):
            if index == 0:
                slow_started.set()
                if not release.wait(5):
                    raise AssertionError('Batch waited for the slow question before surfacing failure')
            else:
                if not slow_started.wait(5):
                    raise AssertionError('Slow question never started')
                raise RuntimeError('Provider unavailable')
        try:
            with self.assertRaisesRegex(RuntimeError, 'Provider unavailable'):
                pe._parallel(work, [0, 1])
        finally:
            release.set()

    def test_source_extraction_runs_concurrently_and_keeps_source_order(self):
        layout = FakeModel().with_structured_output(pe._ExamLayout).invoke('Sample')
        second = layout.sections[0].questions[0].model_copy(deep=True)
        second.label, second.groups[0].total_points = '2', 7
        layout.sections[0].questions.append(second)
        started, second_done = Barrier(2), Event()

        class ExtractionModel(FakeModel):
            def invoke(self, prompt):
                if self.schema is pe._ExamLayout:
                    return layout
                if self.schema.__name__ == 'ExtractedQuestion':
                    source = json.loads(prompt[0].content[0]['text'].split('EXTRACT ONLY THIS QUESTION:\n')[1])
                    started.wait(timeout=5)
                    if source['label'] == '1':
                        if not second_done.wait(5):
                            raise AssertionError('Second extraction did not finish')
                    else:
                        second_done.set()
                return super().invoke(prompt)

        with patch.object(pe, '_llm', side_effect=lambda *args, **kwargs: ExtractionModel()):
            result = pe.extract_exam_format('Sample')
        first, second = result.sections[0].questions
        self.assertEqual([first.label, second.label], ['1', '2'])
        self.assertEqual([p.points for p in first.parts], [2.5, 2.5])
        self.assertEqual([p.points for p in second.parts], [3.5, 3.5])
        self.assertEqual([p.id for p in second.parts], ['q2-p1', 'q2-p2'])
        self.assertEqual(second.parts[1].depends_on, ['q2-p1'])

    def test_parallel_exams_share_limit_preserve_order_and_isolate_invalid_questions(self):
        b = blueprint()
        source = b.sections[0].questions[0]
        slots = []
        for i in range(1, 7):
            slot = source.model_copy(deep=True)
            slot.id, slot.label = f'q{i}', str(i)
            for j, part in enumerate(slot.parts, 1):
                part.id = f'q{i}-p{j}'
                part.depends_on = [f'q{i}-p1'] if j == 2 else []
            slots.append(slot)
        b.sections[0].questions = slots[:3]
        b.sections.append(pe.SectionBlueprint(name='Part II', questions=slots[3:]))
        ready, release, second_done = Event(), Event(), Event()
        lock = Lock()
        active = peak = 0
        finished = []

        def generate(slot, prompt):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                if active == 4:
                    ready.set()
            try:
                self.assertTrue(release.wait(5))
                if slot.id == 'q1':
                    self.assertTrue(second_done.wait(5))
                if slot.id == 'q3':
                    raise ValueError('Invalid generated content')
                content = pe._question_schema(slot)(stem=question().stem, **{
                    slot.parts[0].id: pe._PartContent(prompt='How many moles?', answer='2 mol',
                        explanation='Given in the scenario', rubric='Two points'),
                    slot.parts[1].id: pe._MCQContent(prompt='Concentration?',
                        choices=['1 M', '2 M', '3 M', '4 M'], correct_choice_index=1,
                        explanation='M = n/V', rubric='Exact choice')})
                with lock:
                    finished.append(slot.id)
                if slot.id == 'q2':
                    second_done.set()
                return content
            finally:
                with lock:
                    active -= 1

        with patch.object(pe, 'extract_exam_format', return_value=b), \
             patch.object(pe, '_map_questions', return_value={q.id: ['n1'] for q in slots}), \
             patch.object(pe, '_generate_question', side_effect=generate), \
             ThreadPoolExecutor(max_workers=4) as pool, \
             patch.object(pe, '_GENERATION_POOL', pool), \
             ThreadPoolExecutor(max_workers=2) as requests:
            pending = [requests.submit(pe.generate_practice_exam, graph(), 'Sample') for _ in range(2)]
            try:
                self.assertTrue(ready.wait(5), 'Independent questions must run concurrently')
                self.assertEqual(active, 4)
            finally:
                release.set()
            results = [f.result(timeout=5) for f in pending]
        self.assertEqual(peak, 4)
        self.assertLess(finished.index('q2'), finished.index('q1'))
        for result in results:
            qs = [q for s in result['exam']['sections'] for q in s['questions']]
            self.assertEqual([q['id'] for q in qs], [q.id for q in slots])
            self.assertTrue(qs[2]['error'])
            self.assertEqual(result['exam']['total_points'], 25)
            self.assertEqual(qs[5]['parts'][1]['depends_on'], ['q6-p1'])

    def test_mapping_rejects_unsupported_and_unknown_concepts(self):
        nodes, relationships = pe.graph_material(graph())
        for mapping in [pe._Mapping(concept_ids=[], missing_material='No titration material'),
                        pe._Mapping(concept_ids=['invented'])]:
            model = FakeModel()
            with patch.object(model, 'invoke', side_effect=lambda prompt: model.schema(q1=mapping)), patch.object(pe, '_llm', return_value=model):
                self.assertEqual(pe._map_questions(blueprint(), nodes, relationships), {})

    def test_mapping_gaps_are_advisory_when_supporting_nodes_exist(self):
        nodes, relationships = pe.graph_material(graph())
        model = FakeModel()
        note = 'The graph covers the method but not the particular sample equation or dimensions.'
        with patch.object(model, 'invoke', side_effect=lambda prompt: model.schema(
                q1=pe._Mapping(concept_ids=['n1'], missing_material=note))), \
             patch.object(pe, '_llm', return_value=model), \
             self.assertLogs(pe.logger, level='WARNING') as logs:
            mapped = pe._map_questions(blueprint(), nodes, relationships)
        self.assertEqual(mapped, {'q1': ['n1']})
        self.assertIn(note, logs.output[0])

    def test_mapping_uses_assessed_tasks_without_judging_sample_claims(self):
        b = blueprint()
        b.sections[0].questions[0].example_question = 'SAMPLE_CLAIM_NOT_FOR_COVERAGE_CHECK'
        b.sections[0].questions[0].shared_context = 'SAMPLE_GIVENS_NOT_FOR_COVERAGE_CHECK'
        nodes, relationships = pe.graph_material(graph())
        model = FakeModel()
        with patch.object(model, 'invoke', wraps=model.invoke) as invoke, patch.object(pe, '_llm', return_value=model):
            mapped = pe._map_questions(b, nodes, relationships)
        prompt = invoke.call_args.args[0]
        self.assertIn('Moles', prompt)
        self.assertIn('Choose concentration', prompt)
        self.assertIn('M = n/V', prompt)
        self.assertNotIn('SAMPLE_CLAIM_NOT_FOR_COVERAGE_CHECK', prompt)
        self.assertNotIn('SAMPLE_GIVENS_NOT_FOR_COVERAGE_CHECK', prompt)
        self.assertEqual(mapped, {'q1': ['n1']})

    def test_mapping_schema_requires_every_parent_question(self):
        b = blueprint()
        second = b.sections[0].questions[0].model_copy(deep=True)
        second.id = 'q2'
        b.sections[0].questions.append(second)
        nodes, relationships = pe.graph_material(graph())
        # FakeModel supplies only q1: the required q2 schema field must reject this.
        with patch.object(pe, '_llm', side_effect=lambda *args, **kwargs: FakeModel()):
            with self.assertRaises(ValueError): pe._map_questions(b, nodes, relationships)

    def test_shared_scenario_cannot_disappear(self):
        slot = blueprint().sections[0].questions[0]
        slot.shared_context = 'A solution with given mass and volume'
        generated = question()
        generated.stem = ''
        with self.assertRaises(ValueError): pe.validate_question(generated, slot, ['topic-molarity'])

    def test_missing_answers_count_against_full_total(self):
        result = asyncio.run(pe.grade_practice_exam(pe.GradePracticeExamRequest(exam=exam(), answers=[
            pe.SubmittedAnswer(part_id='q1-b', user_answer='2 M')])))
        self.assertEqual((result['score'], result['total']), (3, 5))
        self.assertEqual(result['results'][0]['points_earned'], 0)

    def test_partial_credit_and_duplicate_unknown_answers(self):
        with patch.object(pe, '_llm', side_effect=lambda *args, **kwargs: FakeModel()):
            result = asyncio.run(pe.grade_practice_exam(pe.GradePracticeExamRequest(exam=exam(), answers=[
                pe.SubmittedAnswer(part_id='q1-a', user_answer='1 mol'), pe.SubmittedAnswer(part_id='q1-b', user_answer='2 M')])))
        self.assertEqual(result['score'], 4)
        self.assertFalse(result['results'][0]['isCorrect'])
        for answers in [[pe.SubmittedAnswer(part_id='unknown', user_answer='x')],
                        [pe.SubmittedAnswer(part_id='q1-a', user_answer='x')] * 2]:
            with self.assertRaises(ValueError):
                asyncio.run(pe.grade_practice_exam(pe.GradePracticeExamRequest(exam=exam(), answers=answers)))

    def test_mcq_answer_is_derived_from_choice_index(self):
        content = pe._MCQContent(prompt='Concentration?', choices=['1 M', '2 M', '3 M', '4 M'],
                                 correct_choice_index=1, explanation='M = n/V', rubric='Exact choice')
        content.choices[1] = ' 2 M '
        self.assertEqual(pe._solution(content, 'mcq')['answer'], '2 M')
        for changes in ({'correct_choice_index': 4}, {'choices': ['1 M', '2 M', '3 M']}):
            with self.assertRaises(ValueError):
                pe._MCQContent(**{**content.model_dump(), **changes})
        with self.assertRaises(ValueError):
            pe._solution(content, 'numeric')
        invalid = question()
        invalid.parts[1].choices[2] = '2 M'
        with self.assertRaises(ValueError):
            pe.validate_question(invalid, blueprint().sections[0].questions[0], ['topic-molarity'])

    def test_choice_grading_preserves_case_but_true_false_ignores_it(self):
        for kind in ('mcq', 'binary', 'tf'):
            value = exam()
            part = value.sections[0].questions[0].parts[1]
            part.type = kind
            part.choices = ['CO', 'Co', 'C', 'O'] if kind == 'mcq' else ['CO', 'Co']
            part.answer = 'CO'
            if kind == 'tf':
                part.choices, part.answer = None, 'True'
            for submitted, expected in ([('true', 3)] if kind == 'tf' else [('Co', 0), ('CO', 3)]):
                with self.subTest(kind=kind, submitted=submitted):
                    result = asyncio.run(pe.grade_practice_exam(pe.GradePracticeExamRequest(
                        exam=value, answers=[pe.SubmittedAnswer(part_id=part.id, user_answer=submitted)])))
                    self.assertEqual(result['score'], expected)

    def test_binary_generation_does_not_collapse_case_distinct_labels(self):
        b = blueprint()
        slot = b.sections[0].questions[0]
        slot.parts = slot.parts[:1]
        slot.parts[0].type = 'binary'
        slot.parts[0].response_options = ['CO', 'Co']
        for answer in ('CO', 'Co', 'co'):
            content = pe._question_schema(slot)(stem='', **{slot.parts[0].id: pe._PartContent(
                prompt='Choose the correct chemical symbol.', answer=answer,
                explanation='Use case-sensitive chemical notation.', rubric='Exact choice')})
            with self.subTest(answer=answer), \
                 patch.object(pe, 'extract_exam_format', return_value=b), \
                 patch.object(pe, '_map_questions', return_value={'q1': ['n1']}), \
                 patch.object(pe, '_generate_question', return_value=content):
                result = pe.generate_practice_exam(graph(), 'sample')
                generated = result['exam']['sections'][0]['questions'][0]
                if answer == 'co':
                    self.assertTrue(generated['error'])
                else:
                    self.assertIsNone(generated['error'])
                    self.assertEqual(generated['parts'][0]['answer'], answer)

    def test_grouped_true_false_items_remain_individually_answerable(self):
        b = blueprint()
        slot = b.sections[0].questions[0]
        slot.parts = [pe.PartBlueprint(id=f'q1-p{i}', label=f'({i})', group_label='(a)',
            group_instructions='Mark each statement True or False.', type='tf', points=1,
            task='Evaluate statement', topic='Matrices') for i in range(1, 9)]
        class GroupModel(FakeModel):
            def invoke(self, prompt):
                if self.schema is pe._ExamLayout:
                    value = super().invoke(prompt)
                    value.sections[0].questions[0].groups = [pe._SourceGroup(label='(a)', item_count=8, total_points=8)]
                    return value
                if self.schema.__name__ == 'ExtractedQuestion':
                    return self.schema(**slot.model_dump(exclude={'parts'}), group_0=[p.model_dump() for p in slot.parts])
                if self.schema.__name__ == '_GeneratedQuestion' and not getattr(self, 'tool_mode', False):
                    return self.schema(stem='', **{p.id: pe._PartContent(prompt=f'Statement {i}',
                        answer='True', explanation='Definition', rubric='One point')
                        for i, p in enumerate(slot.parts, 1)})
                return super().invoke(prompt)
        with patch.object(pe, '_llm', side_effect=lambda *args, **kwargs: GroupModel()):
            result = pe.generate_practice_exam(graph(), 'Sample with eight True/False rows')
        parts = result['exam']['sections'][0]['questions'][0]['parts']
        self.assertEqual(len(parts), 8)
        self.assertEqual(result['exam']['total_points'], 8)
        self.assertTrue(all(p['type'] == 'tf' and p['group_label'] == '(a)' for p in parts))

    def test_source_inventory_rejects_collapsed_response_rows(self):
        class CollapsedModel(FakeModel):
            def invoke(self, prompt):
                value = super().invoke(prompt)
                if self.schema is pe._ExamLayout:
                    value.sections[0].questions[0].groups[0].item_count = 8
                return value
        with patch.object(pe, '_llm', side_effect=lambda *args, **kwargs: CollapsedModel()):
            extracted = pe.extract_exam_format('Eight separate rows')
        self.assertTrue(extracted.sections[0].questions[0].error)

    def test_repeated_default_sections_merge_and_source_ids_are_normalized(self):
        class RepeatedSections(FakeModel):
            def invoke(self, prompt):
                value = super().invoke(prompt)
                if self.schema is pe._ExamLayout:
                    value.sections[0].name = 'Exam'
                    second = value.sections[0].model_copy(deep=True)
                    second.questions[0].label = '2'
                    value.sections.append(second)
                return value
        with patch.object(pe, '_llm', side_effect=lambda *args, **kwargs: RepeatedSections()):
            result = pe.extract_exam_format('Two questions, no section headings')
        self.assertEqual(len(result.sections), 1)
        self.assertEqual([q.label for q in result.sections[0].questions], ['1', '2'])
        self.assertEqual(result.sections[0].questions[1].parts[0].id, 'q2-p1')

    def test_binary_labels_and_multiselect_grading(self):
        q = question()
        q.parts[0].type = 'binary'
        q.parts[0].choices = ['Possible', 'Impossible']
        q.parts[0].answer = 'Possible'
        q.parts[1].type = 'multi_select'
        q.parts[1].answer = '["1 M", "3 M"]'
        b = blueprint().sections[0].questions[0]
        b.parts[0].type = 'binary'
        b.parts[0].response_options = ['Possible', 'Impossible']
        b.parts[1].type = 'multi_select'
        pe.validate_question(q, b, q.concept_ids)
        value = exam()
        value.sections[0].questions = [q]
        graded = asyncio.run(pe.grade_practice_exam(pe.GradePracticeExamRequest(exam=value, answers=[
            pe.SubmittedAnswer(part_id='q1-a', user_answer='Possible'),
            pe.SubmittedAnswer(part_id='q1-b', user_answer='["3 M", "1 M"]')])))
        self.assertEqual(graded['score'], 5)
        with self.assertRaises(ValueError):
            asyncio.run(pe.grade_practice_exam(pe.GradePracticeExamRequest(exam=value, answers=[
                pe.SubmittedAnswer(part_id='q1-b', user_answer='["invented"]')])))

    def test_calculation_feedback_is_available_before_final_submission(self):
        class ToolModel(FakeModel):
            calls = 0
            def invoke(self, messages):
                if not getattr(self, 'tool_mode', False):
                    return super().invoke(messages)
                self.calls += 1
                if self.calls <= 2:
                    if self.calls == 2:
                        self.assert_feedback = 'ZeroDivisionError' in messages[-1].content
                    return AIMessage(content='', tool_calls=[{'id': str(self.calls), 'name': 'execute_python',
                        'args': {'code': 'answer = 1 / 0' if self.calls == 1 else 'answer = 2 * 3'}}])
                self.last_feedback = messages[-1]
                return super().invoke(messages)
        model = ToolModel()
        slot = blueprint().sections[0].questions[0]
        slot.parts[0].id, slot.parts[1].id = 'q1-p1', 'q1-p2'
        with patch.object(pe, '_llm', return_value=model):
            result = pe._generate_question(slot, 'Generate a new question')
        self.assertEqual(result.stem, question().stem)
        self.assertTrue(model.assert_feedback)
        self.assertIsInstance(model.last_feedback, ToolMessage)
        self.assertIn('6', model.last_feedback.content)

    def test_failed_assertion_cannot_submit_question(self):
        class FailedModel(FakeModel):
            def invoke(self, messages):
                return AIMessage(content='', tool_calls=[{'id': 'check', 'name': 'execute_python',
                    'args': {'code': "assert 2 == 3\nanswer = {'stem': 'unchecked'}"}}])
        with patch.object(pe, '_llm', return_value=FailedModel()):
            with self.assertRaisesRegex(ValueError, 'execution budget'):
                pe._generate_question(blueprint().sections[0].questions[0], 'Generate')

    def test_checked_question_is_returned_without_a_model_rewrite(self):
        slot = blueprint().sections[0].questions[0]
        slot.parts = slot.parts[:1]
        model = Mock()
        model.bind_tools.return_value = model
        model.invoke.return_value = AIMessage(content='', tool_calls=[{
            'id': 'submit', 'name': 'execute_python', 'args': {'code': """mass, volume = 12, 3
concentration = mass / volume
assert concentration * volume == mass
answer = {'stem': f'{mass} g in {volume} L', 'q1-a': {
    'prompt': 'Concentration?', 'answer': f'{concentration} g/L',
    'explanation': f'{mass}/{volume} = {concentration}', 'rubric': '2 points for the concentration.'}}
"""}}])
        with patch.object(pe, '_llm', return_value=model):
            result = pe._generate_question(slot, 'Generate')
        self.assertEqual(result.stem, '12 g in 3 L')
        self.assertEqual(getattr(result, 'q1-a').answer, '4.0 g/L')
        model.invoke.assert_called_once()

    def test_calculation_budget_is_bounded(self):
        class LoopModel(FakeModel):
            choices = []
            def bind_tools(self, tools, **kwargs):
                self.choices.append(kwargs['tool_choice'])
                return super().bind_tools(tools, **kwargs)
            def invoke(self, messages):
                return AIMessage(content='', tool_calls=[{'id': 'loop', 'name': 'execute_python',
                    'args': {'code': 'answer = 1'}}])
        model = LoopModel()
        with patch.object(pe, '_llm', return_value=model), patch.object(pe, 'execute_python') as run:
            run.return_value = {'ok': True, 'answer': '1'}
            with self.assertRaises(ValueError):
                pe._generate_question(blueprint().sections[0].questions[0], 'Generate')
        self.assertEqual(run.call_count, pe.MAX_TOOL_CALLS)
        self.assertEqual(model.choices[-1], 'execute_python')

    def test_unknown_tools_never_execute(self):
        class UnknownTool(FakeModel):
            def invoke(self, messages):
                return AIMessage(content='', tool_calls=[{'id': 'bad', 'name': 'shell', 'args': {}}])
        with patch.object(pe, '_llm', return_value=UnknownTool()), patch.object(pe, 'execute_python') as run:
            with self.assertRaises(ValueError):
                pe._generate_question(blueprint().sections[0].questions[0], 'Generate')
        run.assert_not_called()

    def test_invalid_choices_get_execution_feedback_and_remain_excluded(self):
        model = FakeModel()
        original = model.invoke
        def invoke(messages):
            result = original(messages)
            if isinstance(result, AIMessage):
                result.tool_calls[0]['args']['code'] = result.tool_calls[0]['args']['code'].replace("['1 M', '2 M', '3 M', '4 M']", "['2 M'] * 4")
            return result
        with patch.object(pe, '_llm', return_value=model), patch.object(model, 'invoke', side_effect=invoke):
            result = pe.generate_practice_exam(graph(), 'Sample')
        failed = result['exam']['sections'][0]['questions'][0]
        self.assertTrue(failed['error'])
        self.assertEqual(len(failed['parts']), 0)
        self.assertEqual(result['exam']['total_points'], 0)

    def test_explicit_item_points_are_preserved(self):
        class PointModel(FakeModel):
            def invoke(self, prompt):
                value = super().invoke(prompt)
                if self.schema is pe._ExamLayout:
                    value.sections[0].questions[0].groups[0].item_points = [2, 3]
                return value
        with patch.object(pe, '_llm', return_value=PointModel()):
            result = pe.extract_exam_format('Unequal printed points')
        self.assertEqual([p.points for p in result.sections[0].questions[0].parts], [2, 3])

    def test_unknown_layout_totals_use_detailed_or_explicit_item_points(self):
        for marks, expected in [({'total_points': None}, [2, 3]), ({}, [2, 3]),
                                ({'total_points': None, 'item_points': [1, 4]}, [1, 4])]:
            class PointModel(FakeModel):
                def invoke(self, prompt):
                    value = super().invoke(prompt)
                    if self.schema is pe._ExamLayout:
                        payload = value.model_dump()
                        payload['sections'][0]['questions'][0]['groups'][0] = {
                            'label': '', 'item_count': 2, **marks}
                        return pe._ExamLayout.model_validate(payload)
                    return value
            with self.subTest(marks=marks), patch.object(pe, '_llm', side_effect=lambda **kwargs: PointModel()):
                result = pe.extract_exam_format('Read printed marks in detailed extraction')
            self.assertEqual([p.points for p in result.sections[0].questions[0].parts], expected)

    def test_choice_groups_keep_multiple_answerable_items(self):
        class ChoiceGroup(FakeModel):
            def invoke(self, prompt):
                if self.schema.__name__ == 'ExtractedQuestion':
                    slot = blueprint().sections[0].questions[0]
                    parts = [p.model_dump() for p in slot.parts]
                    for part in parts:
                        part['type'] = 'mcq'
                    return self.schema(**slot.model_dump(exclude={'parts'}), group_0=parts)
                value = super().invoke(prompt)
                if self.schema is pe._ExamLayout:
                    value.sections[0].questions[0].groups[0].response_type = 'mcq'
                return value
        with patch.object(pe, '_llm', return_value=ChoiceGroup()):
            result = pe.extract_exam_format('Two independently answerable choice questions')
        self.assertEqual([p.type for p in result.sections[0].questions[0].parts], ['mcq', 'mcq'])

    def test_invalid_printed_point_allocations_are_rejected(self):
        for points in ([2], [2, 4], [-1, 6]):
            class PointModel(FakeModel):
                def invoke(self, prompt):
                    value = super().invoke(prompt)
                    if self.schema is pe._ExamLayout:
                        value.sections[0].questions[0].groups[0].item_points = points
                    return value
            with self.subTest(points=points), patch.object(pe, '_llm', return_value=PointModel()):
                extracted = pe.extract_exam_format('Invalid point allocation')
                self.assertTrue(extracted.sections[0].questions[0].error)


if __name__ == '__main__':
    unittest.main()
