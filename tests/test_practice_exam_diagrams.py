"""Deterministic diagram contracts and generation; no live model requests."""
import asyncio
from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage
from pydantic import TypeAdapter, ValidationError

import practice_exam as pe
from practice_exam_diagrams import Diagram, NodeLinkDiagram, PlotDiagram


def plot():
    return PlotDiagram(kind='plot', caption='Position over time', x_label='Time (s)', y_label='Position (m)',
        x_min=0, x_max=4, y_min=0, y_max=10,
        series=[{'label': 'Object A', 'style': 'line', 'points': [{'x': 0, 'y': 1}, {'x': 4, 'y': 9}]}])


def network():
    return NodeLinkDiagram(kind='node_link', caption='Directed network',
        nodes=[{'id': 'a', 'label': 'A', 'x': 0, 'y': 0}, {'id': 'b', 'label': 'B', 'x': 1, 'y': 1}],
        edges=[{'source': 'a', 'target': 'b', 'label': '4', 'directed': True}])


def slot(diagram):
    return pe.QuestionBlueprint(id='q1', label='1', topic='Rate of change', task='Read the diagram',
        example_question='Find the rate from the graph', diagram=diagram,
        parts=[pe.PartBlueprint(id='q1-p1', label='', type='numeric', points=3,
            topic='Rate of change', task='Calculate the slope')])


def test_source_schema_uses_supported_union_keywords():
    import json
    schema = json.dumps(pe.QuestionBlueprint.model_json_schema())
    assert '"oneOf"' not in schema
    assert '"discriminator"' not in schema
    assert '"anyOf"' in schema


@pytest.mark.parametrize('change', [
    {'x_max': 0}, {'y_min': 10}, {'x_min': float('nan')}, {'y_max': float('inf')},
    {'series': []}, {'series': [{'label': 'x', 'style': 'line', 'points': [{'x': 5, 'y': 0}]}]},
    {'svg': '<script>bad</script>'},
])
def test_rejects_invalid_plot(change):
    with pytest.raises(ValidationError):
        TypeAdapter(Diagram).validate_python({**plot().model_dump(), **change})


@pytest.mark.parametrize('change', ['unknown', 'duplicate_id', 'same_position', 'parallel', 'out_of_bounds'])
def test_rejects_invalid_network(change):
    data = network().model_dump()
    if change == 'unknown': data['edges'][0]['target'] = 'missing'
    if change == 'duplicate_id': data['nodes'][1]['id'] = 'a'
    if change == 'same_position': data['nodes'][1].update(x=0, y=0)
    if change == 'parallel': data['edges'] *= 2
    if change == 'out_of_bounds': data['nodes'][0]['x'] = -1
    with pytest.raises(ValidationError):
        TypeAdapter(Diagram).validate_python(data)


@pytest.mark.parametrize('diagram', [plot(), network()])
def test_generation_requires_matching_diagram(diagram):
    schema = pe._question_schema(slot(diagram))
    payload = {'stem': '', 'q1-p1': {'prompt': 'Read the diagram', 'answer': '2',
        'explanation': 'Computed from givens', 'rubric': 'Correct value'}}
    with pytest.raises(ValidationError): schema.model_validate(payload)
    assert schema.model_validate({**payload, 'diagram': diagram.model_dump()}).diagram == diagram
    other = network() if diagram.kind == 'plot' else plot()
    with pytest.raises(ValidationError): schema.model_validate({**payload, 'diagram': other.model_dump()})


def test_conceptual_diagram_uses_structured_generation_without_sandbox():
    source = slot(network())
    source.requires_sandbox = False
    schema = pe._question_schema(source)
    expected = schema(stem='', diagram=network(), **{'q1-p1': pe._PartContent(
        prompt='Which way does the arrow point?', answer='From A to B',
        explanation='The arrowhead is at B.', rubric='Correct direction')})
    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = expected
    with patch.object(pe, '_llm', return_value=model), patch.object(pe, 'execute_python') as execute:
        assert pe._generate_question(source, 'Generate a diagram question') == expected
    execute.assert_not_called()
    assert 'diagram' in model.with_structured_output.call_args.args[0].model_fields


def test_supported_visual_is_generated_saved_and_graded_with_sandbox_givens():
    source = slot(plot())
    blueprint = pe.ExamBlueprint(title='Graphs', difficulty='medium', style_notes='Read plotted data',
        sections=[pe.SectionBlueprint(name='Motion', questions=[source])])
    diagram = plot().model_dump()
    diagram['series'][0]['points'] = [{'x': 0, 'y': 2}, {'x': 4, 'y': 6}]
    payload = {'stem': 'Use the position graph.', 'diagram': diagram,
        'q1-p1': {'prompt': 'What is the velocity in m/s?', 'answer': '1',
            'explanation': '(6 - 2) / (4 - 0) = 1 m/s', 'rubric': '3 points for 1 m/s'}}
    code = 'velocity = (6 - 2) / 4\nassert velocity == 1\nanswer = ' + repr(payload)
    model = Mock()
    model.bind_tools.return_value = model
    # Missing required diagram must be rejected and retried rather than silently losing the visual.
    missing = {k: v for k, v in payload.items() if k != 'diagram'}
    model.invoke.side_effect = [AIMessage(content='', tool_calls=[{'id': str(i), 'name': 'execute_python',
        'args': {'code': program}}]) for i, program in enumerate(['answer = ' + repr(missing), code])]
    graph = {'nodes': [{'id': 'slope', 'labels': ['Topic'], 'properties': {'name': 'Slope', 'text': 'Slope = change in y / change in x'}}]}
    with patch.object(pe, 'extract_exam_format', return_value=blueprint), \
         patch.object(pe, '_map_questions', return_value={'q1': ['slope']}), \
         patch.object(pe, '_llm', return_value=model):
        result = pe.generate_practice_exam(graph, 'Source graph question')
    saved = pe.PracticeExam.model_validate_json(pe.PracticeExam.model_validate(result['exam']).model_dump_json())
    question = saved.sections[0].questions[0]
    assert question.error is None
    assert question.diagram.model_dump() == diagram
    assert saved.total_points == 3
    assert model.invoke.call_count == 2
    assert 'SAME computed givens' in model.invoke.call_args_list[0].args[0][0].content
    grader = Mock()
    from unittest.mock import AsyncMock
    grader.with_structured_output.return_value = grader
    grader.ainvoke = AsyncMock(return_value=pe._QuestionGrade(results=[
        pe._PartGrade(part_id='q1-p1', points_earned=3, feedback='Correct')]))
    with patch.object(pe, '_llm', return_value=grader):
        graded = asyncio.run(pe.grade_practice_exam(pe.GradePracticeExamRequest(exam=saved,
            answers=[pe.SubmittedAnswer(part_id='q1-p1', user_answer='1 m/s')])))
    assert (graded['score'], graded['total']) == (3, 3)
    assert '"diagram"' in grader.ainvoke.call_args.args[0]


@pytest.mark.parametrize('invalid_attempts', [0, 1, 2])
def test_source_extraction_receives_image_and_recovers_supported_diagram(invalid_attempts):
    source = slot(plot())
    layout = pe._ExamLayout(title='Motion', difficulty='medium', style_notes='Read graphs', sections=[
        pe._SourceSection(name='Motion', questions=[pe._SourceQuestion(label='1', pages=[1],
            groups=[pe._SourceGroup(label='', item_count=1, total_points=3)])])])
    model = Mock()
    attempts = []
    def structured(schema, **kwargs):
        def invoke(messages):
            content = messages[0].content
            assert any(p.get('type') == 'image_url' and p['image_url']['url'] == 'data:image/png;base64,test' for p in content)
            if schema is pe._ExamLayout:
                return layout
            assert 'Preserve axis units' in content[0]['text']
            attempts.append(1)
            payload = source.model_dump(exclude={'parts'})
            if len(attempts) <= invalid_attempts:
                payload['diagram'] = network().model_dump()
                payload['diagram']['edges'][0]['target'] = 'missing'
            elif invalid_attempts == 2:
                assert 'diagram=null' in content[-1]['text']
                payload.update(diagram=None, requires_visual=True)
            elif invalid_attempts == 1:
                assert 'exactly match a node id' in content[-1]['text']
            return schema(**payload, group_0=[source.parts[0].model_dump()])
        return Mock(invoke=invoke)
    model.with_structured_output.side_effect = structured
    with patch.object(pe, '_llm', return_value=model):
        extracted = pe.extract_exam_format('PDF PAGE 1\n1. Read the graph.', ['data:image/png;base64,test'])
    recovered = extracted.sections[0].questions[0]
    assert len(attempts) == invalid_attempts + 1
    assert recovered.diagram == (None if invalid_attempts == 2 else source.diagram)
    assert recovered.requires_visual == (invalid_attempts == 2)
    assert recovered.parts[0].points == 3


def test_markov_chain_preserves_self_loops_and_opposite_arrows():
    payload = network().model_dump()
    payload['edges'] = [
        {'source': 'a', 'target': 'a', 'label': '0.3', 'directed': True},
        {'source': 'a', 'target': 'b', 'label': '0.7', 'directed': True},
        {'source': 'b', 'target': 'a', 'label': '0.6', 'directed': True},
        {'source': 'b', 'target': 'b', 'label': '0.4', 'directed': True},
    ]
    assert len(NodeLinkDiagram.model_validate(payload).edges) == 4
    payload['edges'][0]['target'] = 'missing'
    with pytest.raises(ValidationError, match='missing node id'):
        NodeLinkDiagram.model_validate(payload)


@pytest.mark.parametrize('failure', [ValueError('bad extraction'), TimeoutError('model timeout'), RuntimeError('API unavailable')])
def test_source_question_failure_does_not_abort_other_questions(failure):
    import json
    from tests.test_practice_exam import FakeModel, graph
    class Model(FakeModel):
        def invoke(self, messages):
            if self.schema.__name__ == 'ExtractedQuestion':
                inventory = json.loads(messages[0].content[0]['text'].split('\nEXTRACT ONLY THIS QUESTION:\n')[1])
                if inventory['label'] == '2':
                    raise failure
            content = super().invoke(messages)
            if self.schema is pe._ExamLayout:
                content.sections[0].questions.append(content.sections[0].questions[0].model_copy(update={'label': '2'}))
            return content
    with patch.object(pe, '_llm', side_effect=lambda **kwargs: Model()):
        result = pe.generate_practice_exam(graph(), 'Exam with two questions')
    good, failed = result['exam']['sections'][0]['questions']
    assert good['error'] is None
    assert failed['label'] == '2' and failed['error'] and failed['parts'] == []
    assert result['exam']['total_points'] == 5


@pytest.mark.parametrize('failure', [ValueError('invalid answer'), TimeoutError('timeout'), RuntimeError('API failure')])
def test_generation_failure_excludes_only_that_question(failure):
    from tests.test_practice_exam import FakeModel, generated_question, graph
    with patch.object(pe, '_llm', side_effect=lambda **kwargs: FakeModel()):
        b = pe.extract_exam_format('Question one')
    second = b.sections[0].questions[0].model_copy(deep=True)
    second.id, second.label = 'q2', '2'
    for part in second.parts:
        part.id = part.id.replace('q1', 'q2')
        part.depends_on = [d.replace('q1', 'q2') for d in part.depends_on]
    b.sections[0].questions.append(second)
    def generate(source, prompt):
        if source.id == 'q2': raise failure
        return generated_question(pe._question_schema(source))
    with patch.object(pe, 'extract_exam_format', return_value=b), \
         patch.object(pe, '_map_questions', return_value={'q1': ['n1'], 'q2': ['n1']}), \
         patch.object(pe, '_generate_question', side_effect=generate):
        result = pe.generate_practice_exam(graph(), 'Exam')
    good, failed = result['exam']['sections'][0]['questions']
    assert good['error'] is None
    assert failed['error'] and failed['parts'] == []
    assert result['exam']['total_points'] == 5
