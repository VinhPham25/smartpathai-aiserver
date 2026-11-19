"""Study uploads must not silently discard model output that failed JSON parsing."""
import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

with patch.dict(os.environ, {'OPENAI_API_KEY': 'offline-placeholder'}):
    import helpers


def test_malformed_graph_output_fails_the_upload():
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='not JSON'))])
    with patch.object(helpers.async_client.chat.completions, 'create', new=AsyncMock(return_value=response)):
        with pytest.raises(ValueError, match='study material batch 1'):
            asyncio.run(helpers.chat_generate_json(['A subspace contains zero.'], {'nodes': set(), 'relationships': set()}, 'local-test', 'math', 0))


def test_graph_output_keeps_complete_source_properties():
    text = '{"nodes":[{"label":"Formula","name":"Rank nullity","properties":{"text":"rank(A) + nullity(A) = n","graphId":"local-test"}}],"relationships":[]}'
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
    with patch.object(helpers.async_client.chat.completions, 'create', new=AsyncMock(return_value=response)):
        result = asyncio.run(helpers.chat_generate_json(['Rank-nullity.'], {'nodes': set(), 'relationships': set()}, 'local-test', 'math', 0))
    assert result['nodes'][0]['properties']['text'] == 'rank(A) + nullity(A) = n'


def test_subject_classification_uses_supported_completion_limit():
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='science'))])
    with patch.dict(os.environ, {'OPENAI_API_KEY': 'offline-placeholder'}), patch.object(
        helpers.openai.chat.completions, 'create', return_value=response
    ) as create:
        assert helpers.classify_document_subject('Cells contain DNA.') == 'science'
    assert create.call_args.kwargs['max_completion_tokens'] == 10
    assert 'max_tokens' not in create.call_args.kwargs


def test_empty_extraction_does_not_make_a_subject_classification_request():
    with patch.object(helpers.openai.chat.completions, 'create') as create:
        assert helpers.classify_document_subject('  \n ') == 'default'
    create.assert_not_called()


def test_image_graph_generation_uses_supported_completion_limit():
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content='{"nodes":[{"label":"Topic","name":"Cell"}],"relationships":[]}'
    ))])
    image = {'page': 1, 'bytes': b'png', 'ext': 'png', 'width': 200, 'height': 200}
    with patch.object(helpers.async_client.chat.completions, 'create',
                      new=AsyncMock(return_value=response)) as create:
        result = asyncio.run(helpers.chat_generate_json_for_image(image, '', 'local-test', 'science'))
    assert result['nodes'][0]['name'] == 'Cell'
    assert create.call_args.kwargs['max_completion_tokens'] == 2000
    assert 'max_tokens' not in create.call_args.kwargs
