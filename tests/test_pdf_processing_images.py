"""PDF image failures must not discard successfully processed study material."""
import asyncio
import io
import json
import os
from unittest.mock import AsyncMock, Mock, patch

from fastapi import UploadFile

with patch.dict(os.environ, {'OPENAI_API_KEY': 'offline-placeholder'}):
    import api
    import helpers


def test_image_failure_keeps_text_and_other_image_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('NEO4J_URI', 'bolt://127.0.0.1:7688')
    monkeypatch.setenv('NEO4J_USERNAME', 'test')
    monkeypatch.setenv('NEO4J_PASSWORD', 'test')
    handler = Mock()
    parser = Mock()
    parser.extract_content.return_value = {
        'text': ['Algebra notes'], 'tables': [],
        'images': [
            {'page': 1, 'bytes': b'first', 'ext': 'png', 'width': 200, 'height': 200},
            {'page': 2, 'bytes': b'second', 'ext': 'png', 'width': 200, 'height': 200},
        ],
    }
    text_nodes = [{'label': 'Topic', 'name': 'Algebra'}]
    image_nodes = [{'label': 'Topic', 'name': 'Diagram'}]
    image_request = AsyncMock(side_effect=[RuntimeError('service unavailable'), {'nodes': image_nodes, 'relationships': []}])
    with patch.object(api, 'Neo4jHandler', return_value=handler), \
         patch.object(api, 'PDFParser', return_value=parser), \
         patch.object(api, 'store_graph_metadata'), \
         patch.object(api, 'extract_center_name_from_chunk', return_value='Algebra'), \
         patch.object(api, 'chat_generate_json', new=AsyncMock(return_value={'nodes': text_nodes, 'relationships': []})), \
         patch.object(api, 'chat_generate_json_for_image', new=image_request), \
         patch.object(api, 'ensure_unique_named_nodes'), \
         patch.object(api, 'ensure_center_based_structure'), \
         patch.object(helpers, 'store_node_embeddings'):
        response = asyncio.run(api.process_pdf(
            UploadFile(filename='notes.pdf', file=io.BytesIO(b'%PDF-test')), graph_id=None, subject='math',
        ))

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload['processed_chunks'] == 1
    assert payload['images_processed'] == 1
    assert payload['failed_images'] == [{'page': 1, 'error': 'Could not process image on page 1.'}]
    handler.bulk_upsert_graph.assert_called_once_with(text_nodes + image_nodes, [], payload['graph_id'])
