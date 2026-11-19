import fitz

from pdfparser import PDFParser


def make_pdf(tmp_path, text=None):
    path = tmp_path / 'notes.pdf'
    with fitz.open() as pdf:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 200), text)
        else:
            # Vector strokes can represent handwriting without a PDF text layer.
            page.draw_line((72, 200), (250, 250))
        pdf.save(path)
    return path


def test_empty_text_uses_ocr_even_when_handwriting_heuristic_misses(tmp_path, monkeypatch):
    parser = PDFParser(str(make_pdf(tmp_path)))
    monkeypatch.setattr(parser, '_page_is_handwritten', lambda _page: False)
    calls = []

    def ocr():
        calls.append(True)
        return {'text': ['Handwritten notes about regularization'], 'tables': []}

    monkeypatch.setattr(parser, '_extract_with_document_ai', ocr)
    result = parser.extract_content()
    assert result['text'] == ['Handwritten notes about regularization']
    assert calls == [True]
    assert parser.extract_content() is result
    assert calls == [True]


def test_printed_pdf_keeps_normal_extraction_without_ocr(tmp_path, monkeypatch):
    parser = PDFParser(str(make_pdf(tmp_path, 'Printed regularization notes')))
    monkeypatch.setattr(parser, '_page_is_handwritten', lambda _page: False)

    def unexpected_ocr():
        raise AssertionError('Selectable text should not require OCR')

    monkeypatch.setattr(parser, '_extract_with_document_ai', unexpected_ocr)
    assert parser.extract_content()['text'] == ['Printed regularization notes']


def test_ocr_failure_is_not_silently_replaced_with_empty_content(tmp_path, monkeypatch):
    import pytest

    parser = PDFParser(str(make_pdf(tmp_path)))
    monkeypatch.setattr(parser, '_page_is_handwritten', lambda _page: False)

    def failed_ocr():
        raise ValueError('Document AI permission denied')

    monkeypatch.setattr(parser, '_extract_with_document_ai', failed_ocr)
    with pytest.raises(ValueError, match='Document AI permission denied'):
        parser.extract_content()


def test_usable_images_remain_available_when_ocr_is_unavailable(tmp_path, monkeypatch):
    parser = PDFParser(str(make_pdf(tmp_path)))
    monkeypatch.setattr(parser, '_page_is_handwritten', lambda _page: False)
    image = {'page': 1, 'bytes': b'png', 'ext': 'png', 'width': 200, 'height': 200}
    monkeypatch.setattr(parser, 'extract_images', lambda: [image])

    def failed_ocr():
        raise ValueError('Document AI permission denied')

    monkeypatch.setattr(parser, '_extract_with_document_ai', failed_ocr)
    result = parser.extract_content()
    assert not any(result['text'])
    assert result['images'] == [image]


def test_detected_handwriting_preserves_images_with_and_without_ocr(tmp_path, monkeypatch):
    image = {'page': 1, 'bytes': b'png', 'ext': 'png', 'width': 200, 'height': 200}
    for fail in (False, True):
        parser = PDFParser(str(make_pdf(tmp_path)))
        monkeypatch.setattr(parser, '_page_is_handwritten', lambda _page: True)
        monkeypatch.setattr(parser, 'extract_images', lambda: [image])

        def ocr():
            if fail:
                raise ValueError('Document AI unavailable')
            return {'text': ['Handwritten notes'], 'tables': [], 'images': []}

        monkeypatch.setattr(parser, '_extract_with_document_ai', ocr)
        result = parser.extract_content()
        assert result['images'] == [image]
        if fail:
            assert not any(result['text'])
        else:
            assert result['text'] == ['Handwritten notes']


def test_selectable_text_survives_false_handwriting_detection_and_ocr_failure(tmp_path, monkeypatch):
    parser = PDFParser(str(make_pdf(tmp_path, 'Printed notes remain usable')))
    monkeypatch.setattr(parser, '_page_is_handwritten', lambda _page: True)
    calls = []

    def failed_ocr():
        calls.append(True)
        raise ValueError('Document AI unavailable')

    monkeypatch.setattr(parser, '_extract_with_document_ai', failed_ocr)
    assert parser.extract_content()['text'] == ['Printed notes remain usable']
    assert calls == [True]


def test_empty_ocr_result_falls_back_to_selectable_text(tmp_path, monkeypatch):
    parser = PDFParser(str(make_pdf(tmp_path, 'Printed notes remain usable')))
    monkeypatch.setattr(parser, '_page_is_handwritten', lambda _page: True)
    calls = []

    def empty_ocr():
        calls.append(True)
        return {'text': [''], 'tables': []}

    monkeypatch.setattr(parser, '_extract_with_document_ai', empty_ocr)
    assert parser.extract_content()['text'] == ['Printed notes remain usable']
    assert calls == [True]


def test_empty_pages_keep_later_text_on_its_pdf_page(tmp_path, monkeypatch):
    path = tmp_path / 'mixed.pdf'
    with fitz.open() as pdf:
        pdf.new_page()
        pdf.new_page().insert_text((72, 200), 'Second page notes')
        pdf.save(path)
    parser = PDFParser(str(path))
    monkeypatch.setattr(parser, '_page_is_handwritten', lambda _page: False)
    assert parser.extract_content()['text'] == ['', 'Second page notes']


def test_mixed_pdf_uses_ocr_for_handwriting_without_replacing_selectable_text(tmp_path, monkeypatch):
    path = tmp_path / 'mixed.pdf'
    with fitz.open() as pdf:
        pdf.new_page().insert_text((72, 200), 'Printed notes')
        pdf.new_page().draw_line((72, 200), (250, 250))
        pdf.save(path)
    parser = PDFParser(str(path))
    monkeypatch.setattr(parser, '_page_is_handwritten', lambda _page: False)
    monkeypatch.setattr(parser, '_extract_with_document_ai', lambda: {
        'text': ['OCR variant of printed notes', 'Handwritten notes'], 'tables': [],
    })
    assert parser.extract_content()['text'] == ['Printed notes', 'Handwritten notes']


def test_mixed_pdf_keeps_selectable_text_if_ocr_is_unavailable(tmp_path, monkeypatch):
    path = tmp_path / 'mixed.pdf'
    with fitz.open() as pdf:
        pdf.new_page().insert_text((72, 200), 'Printed notes')
        pdf.new_page().draw_line((72, 200), (250, 250))
        pdf.save(path)
    parser = PDFParser(str(path))
    monkeypatch.setattr(parser, '_page_is_handwritten', lambda _page: False)

    def failed_ocr():
        raise ValueError('Document AI unavailable')

    monkeypatch.setattr(parser, '_extract_with_document_ai', failed_ocr)
    assert parser.extract_content()['text'] == ['Printed notes', '']


def test_document_ai_retains_empty_page_positions(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import pdfparser

    parser = PDFParser(str(make_pdf(tmp_path)))
    for key in ('GCP_PROJECT_ID', 'GCP_LOCATION', 'DOCAI_PROCESSOR_ID'):
        monkeypatch.setenv(key, 'test')
    segment = SimpleNamespace(start_index=0, end_index=11)
    layout = SimpleNamespace(text_anchor=SimpleNamespace(text_segments=[segment]))
    pages = [SimpleNamespace(paragraphs=[], blocks=[]),
             SimpleNamespace(paragraphs=[SimpleNamespace(layout=layout)], blocks=[])]
    client = Mock()
    client.processor_path.return_value = 'projects/test/locations/test/processors/test'
    client.process_document.return_value = SimpleNamespace(document=SimpleNamespace(text='Second page', pages=pages))
    monkeypatch.setattr(pdfparser.documentai, 'DocumentProcessorServiceClient', lambda **_kwargs: client)
    assert parser._extract_with_document_ai()['text'] == ['', 'Second page']
