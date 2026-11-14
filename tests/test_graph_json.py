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
