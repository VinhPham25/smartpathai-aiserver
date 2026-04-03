import os
import sys
import pytest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from helpers import chat_generate_cypher_for_image


FAKE_CYPHER = (
    'MERGE (t:Topic {name: "Diagram Topic", graphId: "test-graph", '
    'topicID: apoc.create.uuid(), confidence: 0.5})'
)


def _mock_response(content: str):
    mock_choice = MagicMock()
    mock_choice.message.content = content
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    return mock_resp


class TestChatGenerateCypherForImage:

    @patch('helpers.openai.chat.completions.create')
    def test_returns_string_on_success(self, mock_create, sample_image_dict, fake_global_schema):
        mock_create.return_value = _mock_response(FAKE_CYPHER)
        result = chat_generate_cypher_for_image(
            image=sample_image_dict,
            context_text="Some nearby text about a diagram",
            global_schema=fake_global_schema,
            graph_id="test-graph",
        )
        assert isinstance(result, str)
        assert len(result) > 0

    @patch('helpers.openai.chat.completions.create')
    def test_openai_called_with_image_url_content(self, mock_create, sample_image_dict, fake_global_schema):
        mock_create.return_value = _mock_response(FAKE_CYPHER)
        chat_generate_cypher_for_image(
            image=sample_image_dict,
            context_text="context",
            global_schema=fake_global_schema,
            graph_id="test-graph",
        )
        call_kwargs = mock_create.call_args[1]
        messages = call_kwargs['messages']
        user_msg = next(m for m in messages if m['role'] == 'user')
        content_types = [part['type'] for part in user_msg['content']]
        assert 'image_url' in content_types
        assert 'text' in content_types

    @patch('helpers.openai.chat.completions.create')
    def test_model_is_gpt4o(self, mock_create, sample_image_dict, fake_global_schema):
        mock_create.return_value = _mock_response(FAKE_CYPHER)
        chat_generate_cypher_for_image(
            image=sample_image_dict,
            context_text="",
            global_schema=fake_global_schema,
            graph_id="g1",
        )
        assert mock_create.call_args[1]['model'] == "gpt-4o"

    @patch('helpers.openai.chat.completions.create')
    def test_schema_updated_after_call(self, mock_create, sample_image_dict, fake_global_schema):
        mock_create.return_value = _mock_response(
            'MERGE (s:Scientist {name: "Einstein", graphId: "g1"})'
        )
        chat_generate_cypher_for_image(
            image=sample_image_dict,
            context_text="",
            global_schema=fake_global_schema,
            graph_id="g1",
        )
        assert any("Scientist" in n for n in fake_global_schema["nodes"])

    @patch('helpers.openai.chat.completions.create')
    def test_raises_on_openai_error(self, mock_create, sample_image_dict, fake_global_schema):
        mock_create.side_effect = Exception("rate limit")
        with pytest.raises(Exception, match="rate limit"):
            chat_generate_cypher_for_image(
                image=sample_image_dict,
                context_text="",
                global_schema=fake_global_schema,
                graph_id="g1",
            )

    def test_raises_without_api_key(self, sample_image_dict, fake_global_schema, monkeypatch):
        monkeypatch.delenv('OPENAI_API_KEY', raising=False)
        with pytest.raises(ValueError, match="OpenAI API key"):
            chat_generate_cypher_for_image(
                image=sample_image_dict,
                context_text="",
                global_schema=fake_global_schema,
                graph_id="g1",
            )

    @patch('helpers.openai.chat.completions.create')
    def test_jpeg_uses_correct_media_type(self, mock_create, fake_global_schema):
        jpeg_img = {
            'page': 2,
            'bbox': (0.0, 100.0, 200.0, 300.0),
            'bytes': b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9',
            'ext': 'jpeg',
            'width': 200,
            'height': 200,
        }
        mock_create.return_value = _mock_response("MERGE (t:Topic {name: 'x', graphId: 'g1'})")
        chat_generate_cypher_for_image(
            image=jpeg_img,
            context_text="",
            global_schema=fake_global_schema,
            graph_id="g1",
        )
        messages = mock_create.call_args[1]['messages']
        user_msg = next(m for m in messages if m['role'] == 'user')
        image_part = next(p for p in user_msg['content'] if p['type'] == 'image_url')
        assert "image/jpeg" in image_part['image_url']['url']

    @patch('helpers.openai.chat.completions.create')
    def test_context_text_is_truncated_to_800_chars(self, mock_create, sample_image_dict, fake_global_schema):
        mock_create.return_value = _mock_response(FAKE_CYPHER)
        long_context = "x" * 2000
        chat_generate_cypher_for_image(
            image=sample_image_dict,
            context_text=long_context,
            global_schema=fake_global_schema,
            graph_id="g1",
        )
        messages = mock_create.call_args[1]['messages']
        user_msg = next(m for m in messages if m['role'] == 'user')
        text_part = next(p for p in user_msg['content'] if p['type'] == 'text')
        # The 800-char truncated context should appear in the text, not the full 2000
        assert "x" * 801 not in text_part['text']
        assert "x" * 800 in text_part['text']
