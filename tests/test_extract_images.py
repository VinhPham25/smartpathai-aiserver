import os
import pytest

# Skip entire module if fixture PDFs haven't been generated yet
FIXTURE_DIR = os.path.join(os.path.dirname(__file__), 'fixtures')
FIXTURES_EXIST = all(
    os.path.exists(os.path.join(FIXTURE_DIR, f))
    for f in ('sample_with_images.pdf', 'sample_no_images.pdf', 'sample_small_images.pdf')
)

pytestmark = pytest.mark.skipif(
    not FIXTURES_EXIST,
    reason="Fixture PDFs not found — run `python tests/create_fixtures.py` first"
)

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pdfparser import PDFParser


class TestExtractImages:

    def test_returns_list_for_pdf_with_images(self, pdf_with_images):
        parser = PDFParser(pdf_with_images)
        images = parser.extract_images()
        assert isinstance(images, list)
        assert len(images) >= 1

    def test_image_dict_has_required_keys(self, pdf_with_images):
        parser = PDFParser(pdf_with_images)
        images = parser.extract_images()
        required_keys = {'page', 'bbox', 'bytes', 'ext', 'width', 'height'}
        for img in images:
            assert required_keys.issubset(img.keys()), (
                f"Image dict missing keys: {required_keys - img.keys()}"
            )

    def test_image_bytes_are_non_empty(self, pdf_with_images):
        parser = PDFParser(pdf_with_images)
        images = parser.extract_images()
        for img in images:
            assert len(img['bytes']) > 0

    def test_page_numbers_are_one_based(self, pdf_with_images):
        parser = PDFParser(pdf_with_images)
        images = parser.extract_images()
        for img in images:
            assert img['page'] >= 1

    def test_bbox_is_four_tuple(self, pdf_with_images):
        parser = PDFParser(pdf_with_images)
        images = parser.extract_images()
        for img in images:
            assert len(img['bbox']) == 4

    def test_returns_empty_list_for_pdf_without_images(self, pdf_no_images):
        parser = PDFParser(pdf_no_images)
        images = parser.extract_images()
        assert images == []

    def test_small_images_are_filtered_out(self, pdf_small_images):
        parser = PDFParser(pdf_small_images)
        images = parser.extract_images(min_width=100, min_height=100)
        assert images == []

    def test_small_images_pass_with_low_threshold(self, pdf_small_images):
        parser = PDFParser(pdf_small_images)
        images = parser.extract_images(min_width=1, min_height=1)
        assert len(images) >= 1

    def test_no_duplicate_images_returned(self, pdf_with_images):
        parser = PDFParser(pdf_with_images)
        images = parser.extract_images()
        # Each image should appear at most once (xref deduplication)
        # We check by verifying bbox+ext combinations are unique
        seen = set()
        for img in images:
            key = (img['bbox'], img['ext'], img['width'], img['height'])
            assert key not in seen, f"Duplicate image returned: {key}"
            seen.add(key)

    def test_header_images_are_excluded(self, pdf_with_images):
        """Images placed in the top 10% of the page should be excluded."""
        import fitz
        parser = PDFParser(pdf_with_images, header_height=0.1)
        images = parser.extract_images()
        doc = fitz.open(pdf_with_images)
        for img in images:
            page = doc[img['page'] - 1]
            header_boundary = page.rect.height * 0.1
            y0 = img['bbox'][1]
            assert y0 >= header_boundary, (
                f"Image on page {img['page']} is inside the header zone (y0={y0:.1f}, "
                f"boundary={header_boundary:.1f})"
            )
        doc.close()

    def test_extract_content_includes_images_key(self, pdf_with_images):
        parser = PDFParser(pdf_with_images)
        content = parser.extract_content()
        assert 'images' in content
        assert isinstance(content['images'], list)

    def test_extract_content_images_key_present_for_no_image_pdf(self, pdf_no_images):
        parser = PDFParser(pdf_no_images)
        content = parser.extract_content()
        assert 'images' in content
        assert content['images'] == []
