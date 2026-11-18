"""Endpoint adapters with graph/model calls mocked. No network or database access."""
import asyncio
import io
import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import AIMessage

import practice_exam as pe

# Importing helpers creates an OpenAI client but performs no calls. Explicit test config
# avoids loading the real key/Neo4j settings when running from a mounted checkout.
with patch.dict(os.environ, {'OPENAI_API_KEY': 'local-test-placeholder',
                            'NEO4J_URI': 'bolt://127.0.0.1:7688',
                            'NEO4J_USERNAME': 'neo4j', 'NEO4J_PASSWORD': 'local-test'}):
    import api
from fastapi import HTTPException, UploadFile
from tests.test_practice_exam import blueprint, graph, exam
from upload_parsing import parse_uploaded_pdf
from pathlib import Path


class EndpointTests(unittest.TestCase):
    def test_image_assisted_sample_does_not_use_document_ai(self):
        import fitz
        document = fitz.open()
        page = document.new_page(width=612, height=792)
        page.draw_rect(fitz.Rect(0, 0, 306, 792), color=(0, 0, 0), fill=(0, 0, 0))
        page.insert_text((325, 50), 'Explain the diagram')
        data = document.tobytes()
        document.close()
        with patch('upload_parsing.PDFParser.extract_content', side_effect=AssertionError('Unexpected OCR')):
            result = asyncio.run(parse_uploaded_pdf(
                UploadFile(filename='diagram.pdf', file=io.BytesIO(data)), include_page_images=True))
        self.assertIn('Explain the diagram', result['text'][0])
        self.assertEqual(len(result['page_images']), 1)

    def test_page_limit_is_checked_before_parsing_or_rendering(self):
        import fitz
        document = fitz.open()
        for _ in range(41):
            document.new_page()
        data = document.tobytes()
        document.close()
        with patch('upload_parsing.PDFParser.extract_content', side_effect=AssertionError('Unexpected parsing')), \
             patch.object(fitz.Page, 'get_pixmap', side_effect=AssertionError('Unexpected rendering')):
            with self.assertRaisesRegex(ValueError, '40 pages'):
                asyncio.run(parse_uploaded_pdf(
                    UploadFile(filename='long.pdf', file=io.BytesIO(data)), include_page_images=True))

    def test_sandbox_outage_is_503_instead_of_empty_exam_success(self):
        upload = UploadFile(filename='sample.pdf', file=io.BytesIO(b'%PDF-test'))
        with patch.object(api, 'parse_uploaded_pdf', new=AsyncMock(return_value={'text': ['sample']})), \
             patch.object(api, 'showGraph', return_value=graph()), \
             patch.object(api, 'generate_practice_exam', side_effect=api.SandboxUnavailable('not ready')):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(api.generate_practice_exam_endpoint('owned-graph', upload))
        self.assertEqual(raised.exception.status_code, 503)

    def test_runtime_sandbox_outage_is_503_after_readiness_succeeds(self):
        upload = UploadFile(filename='sample.pdf', file=io.BytesIO(b'%PDF-test'))
        model = Mock()
        model.bind_tools.return_value = model
        model.invoke.return_value = AIMessage(content='', tool_calls=[{
            'id': 'execution', 'name': 'execute_python', 'args': {'code': 'answer = 42'}}])
        with patch.object(api, 'parse_uploaded_pdf', new=AsyncMock(return_value={'text': ['sample']})), \
             patch.object(api, 'showGraph', return_value=graph()), \
             patch.object(pe, 'require_sandbox_ready') as ready, \
             patch.object(pe, 'extract_exam_format', return_value=blueprint()), \
             patch.object(pe, '_map_questions', return_value={'q1': ['n1']}), \
             patch.object(pe, '_llm', return_value=model), \
             patch.object(pe, 'execute_python', return_value={
                 'ok': False, 'unavailable': True, 'error': 'OS isolation failed'}) as execute:
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(api.generate_practice_exam_endpoint('owned-graph', upload))
        self.assertEqual(raised.exception.status_code, 503)
        ready.assert_called_once_with()
        execute.assert_called_once_with('answer = 42')

    def test_health_reports_sandbox_readiness(self):
        with patch.object(api, 'require_sandbox_ready'):
            self.assertEqual(api.health(), {'status': 'ok'})
        with patch.object(api, 'require_sandbox_ready', side_effect=api.SandboxUnavailable('not ready')):
            with self.assertRaises(HTTPException) as raised:
                api.health()
        self.assertEqual(raised.exception.status_code, 503)

    def test_sample_pdf_preserves_heading_and_instructions(self):
        fixture = Path(__file__).parent / 'fixtures/practice_exam/chem_practice_exam.pdf'
        with fixture.open('rb') as stream:
            content = asyncio.run(parse_uploaded_pdf(UploadFile(filename='../../sample.pdf', file=stream)))
        text = '\n'.join(content['text'])
        self.assertIn('CHEM 1211 Practice Exam 2', text)
        self.assertIn('Time: 50 minutes', text)
        self.assertIn('Part I', text)

    def test_sample_pdf_page_images_are_available_for_matrix_layout(self):
        fixture = Path(__file__).parent / 'fixtures/practice_exam/chem_practice_exam.pdf'
        with fixture.open('rb') as stream:
            content = asyncio.run(parse_uploaded_pdf(UploadFile(filename='sample.pdf', file=stream), include_page_images=True))
        self.assertEqual(len(content['page_images']), 1)
        self.assertTrue(content['text'][0].startswith('PDF PAGE 1\n'))
        self.assertTrue(content['page_images'][0].startswith('data:image/png;base64,'))

    def test_token_fails_closed(self):
        with patch.dict(os.environ, {'PRACTICE_EXAM_SERVICE_TOKEN': ''}):
            with self.assertRaises(HTTPException) as raised: api.require_exam_service('any')
            self.assertEqual(raised.exception.status_code, 503)
        with patch.dict(os.environ, {'PRACTICE_EXAM_SERVICE_TOKEN': 'local-token'}):
            for token in [None, 'wrong']:
                with self.assertRaises(HTTPException) as raised: api.require_exam_service(token)
                self.assertEqual(raised.exception.status_code, 401)
            api.require_exam_service('local-token')

    def test_generation_uses_requested_graph_not_notes(self):
        upload = UploadFile(filename='sample.pdf', file=io.BytesIO(b'%PDF-test'))
        with patch.object(api, 'parse_uploaded_pdf', new=AsyncMock(return_value={'text': ['sample']})), \
             patch.object(api, 'showGraph', return_value=graph()) as fetch, \
             patch.object(api, 'generate_practice_exam', return_value={'exam': exam().model_dump()}) as generate:
            response = asyncio.run(api.generate_practice_exam_endpoint('owned-graph', upload))
        self.assertEqual(response.status_code, 200)
        fetch.assert_called_once_with('owned-graph')
        generate.assert_called_once_with(graph(), 'sample', None)

    def test_missing_graph_is_404_and_non_pdf_is_400(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(api.generate_practice_exam_endpoint('graph', UploadFile(filename='sample.txt', file=io.BytesIO(b'bad'))))
        self.assertEqual(raised.exception.status_code, 400)
        with patch.object(api, 'parse_uploaded_pdf', new=AsyncMock(return_value={'text': ['sample']})), \
             patch.object(api, 'showGraph', return_value={'nodes': []}):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(api.generate_practice_exam_endpoint('graph', UploadFile(filename='sample.pdf', file=io.BytesIO(b'%PDF'))))
        self.assertEqual(raised.exception.status_code, 404)


if __name__ == '__main__':
    unittest.main()
