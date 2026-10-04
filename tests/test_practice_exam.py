"""Deterministic service tests. Run: python -m unittest tests.test_practice_exam -v."""
import asyncio
import unittest
from unittest.mock import patch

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


def repaired_question(schema, answer, explanation):
    return schema(**{
        'q1-p1': pe._WrittenSolution(answer=answer, explanation=explanation, rubric='Amount'),
        'q1-p2': pe._MCQSolution(choices=['1 M', '2 M', '3 M', '4 M'], correct_choice_index=1,
                                explanation='M = n/V', rubric='Exact choice'),
    })


class FakeModel:
    def with_structured_output(self, schema):
        self.schema = schema
        return self
    def invoke(self, prompt):
        if self.schema.__name__ == 'ExamConceptMappings':
            return self.schema(q1=pe._Mapping(concept_ids=['n1']))
        if self.schema.__name__ == '_GeneratedQuestion':
            return generated_question(self.schema)
        return {pe.ExamBlueprint: blueprint(), pe._Check: pe._Check(issues=[])}[self.schema]
    async def ainvoke(self, prompt):
        return pe._QuestionGrade(results=[pe._PartGrade(part_id='q1-a', points_earned=1, feedback='Correct method, incorrect final value')])


class PracticeExamTests(unittest.TestCase):
    def test_graph_keeps_subject_specific_neighbors_and_excludes_private_metadata(self):
        nodes, relationships = pe.graph_material(graph())
        context = pe._question_context(['n1'], nodes, relationships)
        self.assertIn('HAS_FORMULA', context)
        self.assertIn('M = n/V', context)
        self.assertNotIn('embedding', context)
        self.assertNotIn('confidence', context)
        self.assertNotIn('Private user', context)

    def test_rejects_visuals_forward_dependencies_and_excess_questions(self):
        for change in ('visual', 'dependency', 'limit'):
            b = blueprint()
            q = b.sections[0].questions[0]
            if change == 'visual': q.requires_visual = True
            elif change == 'dependency': q.parts[0].depends_on = ['q1-b']
            else: b.sections[0].questions = [q] * 41
            with self.assertRaises(ValueError): pe.validate_blueprint(b)

    def test_preserves_multipart_order_points_and_concepts(self):
        with patch.object(pe, '_llm', side_effect=lambda *args: FakeModel()):
            result = pe.generate_practice_exam(graph(), 'Sample exam text')
        self.assertEqual(result['exam']['total_points'], 5)
        parts = result['exam']['sections'][0]['questions'][0]['parts']
        self.assertEqual([p['id'] for p in parts], ['q1-p1', 'q1-p2'])
        self.assertEqual(parts[1]['depends_on'], ['q1-p1'])

    def test_mapping_rejects_unsupported_and_unknown_concepts(self):
        nodes, relationships = pe.graph_material(graph())
        for mapping in [pe._Mapping(concept_ids=[], missing_material='No titration material'),
                        pe._Mapping(concept_ids=['invented'])]:
            model = FakeModel()
            with patch.object(model, 'invoke', side_effect=lambda prompt: model.schema(q1=mapping)), patch.object(pe, '_llm', return_value=model):
                with self.assertRaises(ValueError): pe._map_questions(blueprint(), nodes, relationships)

    def test_mapping_schema_requires_every_parent_question(self):
        b = blueprint()
        second = b.sections[0].questions[0].model_copy(deep=True)
        second.id = 'q2'
        b.sections[0].questions.append(second)
        nodes, relationships = pe.graph_material(graph())
        # FakeModel supplies only q1: the required q2 schema field must reject this.
        with patch.object(pe, '_llm', side_effect=lambda *args: FakeModel()):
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
        with patch.object(pe, '_llm', side_effect=lambda *args: FakeModel()):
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

    def test_solution_repair_preserves_question_and_rechecks_answers(self):
        checks = []
        repairs = []
        def model(*args):
            fake = FakeModel()
            original = fake.invoke
            def invoke(prompt):
                if fake.schema is pe._Check:
                    checks.append(prompt)
                    return pe._Check(issues=[pe._CheckIssue(part_id='q1-p1',
                        problem='Key disagrees with the calculation', corrected_answer='2 mol')]
                        if len(checks) == 1 else [])
                if fake.schema.__name__ == '_RepairedQuestion':
                    repairs.append(prompt)
                    return repaired_question(fake.schema, '2 mol', 'Two moles given')
                value = original(prompt)
                if fake.schema.__name__ == '_GeneratedQuestion':
                    getattr(value, 'q1-p1').answer = '3 mol'
                return value
            fake.invoke = invoke
            return fake
        with patch.object(pe, '_llm', side_effect=model):
            result = pe.generate_practice_exam(graph(), 'Sample exam')
        q = result['exam']['sections'][0]['questions'][0]
        self.assertEqual(q['stem'], question().stem)
        self.assertEqual([p['prompt'] for p in q['parts']], [p.prompt for p in question().parts])
        self.assertEqual(q['parts'][0]['answer'], '2 mol')
        self.assertEqual(len(repairs), 1)
        self.assertEqual(len(checks), 2)
        with self.assertRaises(ValueError):
            pe._question_schema(blueprint().sections[0].questions[0], repair=True)(**{
                'q1-a': {'prompt': 'Changed givens', 'answer': '2 mol',
                         'explanation': 'Given', 'rubric': 'Correct'}})

    def test_identical_answer_correction_does_not_trigger_repair(self):
        def model(*args):
            fake = FakeModel()
            original = fake.invoke
            def invoke(prompt):
                if fake.schema is pe._Check:
                    return pe._Check(issues=[pe._CheckIssue(part_id='q1-p1',
                        problem='Incorrect answer', corrected_answer='2 mol')])
                return original(prompt)
            fake.invoke = invoke
            return fake
        with patch.object(pe, '_llm', side_effect=model):
            result = pe.generate_practice_exam(graph(), 'Sample exam')
        self.assertEqual(result['exam']['sections'][0]['questions'][0]['parts'][0]['answer'], '2 mol')

    def test_explanation_error_is_not_ignored_when_corrected_key_matches(self):
        def model(*args):
            fake = FakeModel()
            original = fake.invoke
            def invoke(prompt):
                if fake.schema is pe._Check:
                    return pe._Check(issues=[pe._CheckIssue(part_id='q1-p1',
                        kind='explanation', problem='Explanation uses an incorrect calculation', corrected_answer='2 mol')])
                if fake.schema.__name__ == '_RepairedQuestion':
                    return repaired_question(fake.schema, '2 mol', 'Still incorrect')
                return original(prompt)
            fake.invoke = invoke
            return fake
        with patch.object(pe, '_llm', side_effect=model):
            with self.assertRaisesRegex(ValueError, 'Explanation uses an incorrect calculation'):
                pe.generate_practice_exam(graph(), 'Sample exam')

    def test_failed_repair_still_rejects_the_exam(self):
        fake_issue = pe._Check(issues=[pe._CheckIssue(part_id='q1-p1',
            problem='Calculation still wrong', corrected_answer='4 mol')])
        def model(*args):
            fake = FakeModel()
            original = fake.invoke
            def invoke(prompt):
                if fake.schema is pe._Check:
                    return fake_issue
                if fake.schema.__name__ == '_RepairedQuestion':
                    return repaired_question(fake.schema, '3 mol', 'Incorrect')
                return original(prompt)
            fake.invoke = invoke
            return fake
        with patch.object(pe, '_llm', side_effect=model):
            with self.assertRaisesRegex(ValueError, 'Unable to generate a valid question'):
                pe.generate_practice_exam(graph(), 'Sample exam')

    def test_shape_failure_retries_whole_slot_and_does_not_append_duplicates(self):
        calls = []
        def model(*args):
            fake = FakeModel()
            original = fake.invoke
            def invoke(prompt):
                if fake.schema.__name__ == '_GeneratedQuestion':
                    calls.append(1)
                    q = generated_question(fake.schema)
                    if len(calls) == 1:
                        fake.schema(**q.model_dump(exclude={'q1-p2'}))
                    return q
                return original(prompt)
            fake.invoke = invoke
            return fake
        with patch.object(pe, '_llm', side_effect=model):
            result = pe.generate_practice_exam(graph(), 'Sample exam')
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(result['exam']['sections'][0]['questions']), 1)


if __name__ == '__main__':
    unittest.main()
