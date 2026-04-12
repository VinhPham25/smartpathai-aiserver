import fitz  # PyMuPDF
import io
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import pdfplumber
from dotenv import load_dotenv
from google.api_core.client_options import ClientOptions
from google.cloud import documentai

load_dotenv(".env")
logger = logging.getLogger(__name__)


class PDFParser:
    def __init__(
        self,
        pdf_path: str,
        header_height: Optional[float] = 0.1,
        footer_height: Optional[float] = 0.1,
        max_workers: Optional[int] = 8,
    ):
        """
        Initialize the PDF parser

        Args:
            pdf_path (str): Path to the PDF file to be parsed
            header_height (float, optional): Percentage of page height to ignore as header. Defaults to 0.1 (10%).
            footer_height (float, optional): Percentage of page height to ignore as footer. Defaults to 0.1 (10%).
            max_workers (int, optional): Maximum number of worker threads for parallel processing. Defaults to 8.
        """
        self.pdf_path = pdf_path
        self.header_height = header_height
        self.footer_height = footer_height
        self.max_workers = max_workers
        self._cache = None

    def _page_is_handwritten(self, page) -> bool:
        """
        Check if a page contains handwritten content by sampling text
        and asking a lightweight LLM to classify it.

        Args:
            page: PDF page object

        Returns:
            bool: True if handwritten content is detected
        """

        # Convert page to image
        from PIL import Image

        img = page.to_image()
        img_bytes = io.BytesIO()
        img.save(img_bytes, format="PNG")
        image = Image.open(img_bytes)

        # Convert to grayscale and analyze pixel distribution
        gray_image = image.convert("L")
        pixels = np.array(gray_image)
        # Try to extract a small text sample from the page
        sample_text = page.extract_text()

        # If pdfplumber extracts clean text, the page is almost certainly
        # digitally typeset — no need for an LLM call at all
        if sample_text:
            sample_text = sample_text.strip()
            word_count = len(sample_text.split())
            if word_count >= 10:
                return False  # Clean digital text found, definitely not handwritten

        # No text extracted or very little — could be handwritten, scanned, or
        # a purely visual page. Sample ~25 words via OCR for the LLM to evaluate.
        try:
            img = page.to_image(resolution=150)
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='PNG')
            img_bytes.seek(0)
            pil_image = Image.open(img_bytes)
            ocr_text = pytesseract.image_to_string(pil_image, config='--psm 6')
        except Exception as e:
            logger.warning("OCR failed during handwriting check: %s", e)
            return False  # Assume digital if OCR fails

        words = ocr_text.strip().split()
        if not words:
            logger.info("Page %d: no OCR text found, skipping handwriting check.", page.page_number)
            return False

        # Take up to 30 words for the LLM sample
        sample = ' '.join(words[:30])

        return self._llm_classify_handwritten(sample, page.page_number)


    def _llm_classify_handwritten(self, text_sample: str, page_number: int) -> bool:
        """
        Ask a cheap LLM to classify whether a short OCR'd text sample
        looks like it came from handwritten content vs. a printed/typed page.

        Args:
            text_sample: Up to ~30 OCR'd words from the page
            page_number: For logging

        Returns:
            bool: True if the LLM thinks the text is handwritten
        """
        client = openai.OpenAI()  # Uses OPENAI_API_KEY from env

        prompt = (
            "You are classifying OCR output. The following text was extracted from a PDF page via OCR.\n\n"
            f'OCR sample: "{text_sample}"\n\n'
            "Does this text look like it came from handwritten content? "
            "Signs of handwriting include irregular spacing, misspellings, run-together words, "
            "missing letters, unusual punctuation, or garbled output typical of OCR on cursive/print handwriting. "
            "Signs of typed/printed text include clean words, consistent spacing, and standard punctuation.\n\n"
            "You must reply with exactly one word, either YES or NO, nothing else."
        )

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=5,
            )
            answer = response.choices[0].message.content.strip().upper()
            is_hw = "YES" in answer
            logger.info(
                "Page %d handwriting check — sample: %r → LLM said: %s",
                page_number, text_sample[:60], answer
            )
            return is_hw

        except Exception as e:
            logger.warning("LLM handwriting classification failed: %s — defaulting to False", e)
            return False

    # ------------------------------------------------------------------
    # Document AI helpers (handwritten OCR path)
    # ------------------------------------------------------------------

    def _text_from_layout(self, document, layout) -> str:
        """
        Reconstruct text from a Document AI Layout object using its text anchors.

        Args:
            document: The full Document AI Document object (carries `document.text`).
            layout:   A Layout proto (paragraph, block, etc.) with `text_anchor`.

        Returns:
            str: Reconstructed text for this layout element.
        """
        text = ""
        for segment in layout.text_anchor.text_segments:
            start = int(segment.start_index) if segment.start_index else 0
            end = int(segment.end_index)
            text += document.text[start:end]
        return text

    def _extract_with_document_ai(
        self,
    ) -> Dict[str, Union[List[str], List[pd.DataFrame]]]:
        """
        Send the entire PDF to Google Document AI and reconstruct page-level text.

        Reads GCP_PROJECT_ID, GCP_LOCATION, and DOCAI_PROCESSOR_ID from env.

        Returns:
            Dict with keys:
                "text"   – list of per-page text strings
                "tables" – empty list (handwritten OCR path does not extract tables)
        """
        project_id = os.environ.get("GCP_PROJECT_ID")
        location = os.environ.get("GCP_LOCATION")
        processor_id = os.environ.get("DOCAI_PROCESSOR_ID")

        missing = [
            v
            for v, val in [
                ("GCP_PROJECT_ID", project_id),
                ("GCP_LOCATION", location),
                ("DOCAI_PROCESSOR_ID", processor_id),
            ]
            if not val
        ]

        if missing:
            msg = f"Document AI extraction requires env vars: {', '.join(missing)}"
            logger.error(msg)
            raise ValueError(msg)

        logger.info(
            "Starting Document AI extraction for handwritten PDF: %s", self.pdf_path
        )

        opts = ClientOptions(api_endpoint=f"{location}-documentai.googleapis.com")
        client = documentai.DocumentProcessorServiceClient(client_options=opts)

        name = client.processor_path(project_id, location, processor_id)

        with open(self.pdf_path, "rb") as f:
            file_bytes = f.read()

        raw_document = documentai.RawDocument(
            content=file_bytes,
            mime_type="application/pdf",
        )
        request = documentai.ProcessRequest(name=name, raw_document=raw_document)

        result = client.process_document(request=request)
        document = result.document

        all_text: List[str] = []
        for page in document.pages:
            page_text = ""

            # Prefer paragraph-level text; fall back to block-level text.
            if page.paragraphs:
                page_text = " ".join(
                    self._text_from_layout(document, p.layout).strip()
                    for p in page.paragraphs
                    if p.layout
                )
            elif page.blocks:
                page_text = " ".join(
                    self._text_from_layout(document, b.layout).strip()
                    for b in page.blocks
                    if b.layout
                )

            page_text = page_text.strip()
            if page_text:
                all_text.append(page_text)

        logger.info(
            "Document AI extraction succeeded: %d page(s) extracted from %s",
            len(all_text),
            self.pdf_path,
        )
        return {"text": all_text, "tables": [], "images": []}

    # ------------------------------------------------------------------
    # PDF extraction helpers (non-handwritten path)
    # ------------------------------------------------------------------

    def _extract_single_page(
        self,
        pdf_bytes: bytes,
        page_index: int,
        header_height: float,
        footer_height: float,
    ) -> Tuple[int, Optional[str], List[pd.DataFrame], bool]:
        """
        Extract one page from an in-memory PDF.

        Each thread receives the same raw bytes and wraps them in its own
        BytesIO, so every thread has an independent file pointer. No disk
        I/O races, no file-locking issues on Windows.

        Args:
            pdf_bytes: Raw bytes of the PDF file.
            page_index: Index of the page to extract.
            header_height: Percentage of page height to ignore at top.
            footer_height: Percentage of page height to ignore at bottom.

        Returns:
            Tuple (page_index, extracted_text or None, list of tables, is_handwritten):
        """

        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            page = pdf.pages[page_index]

            # Get page dimensions and define a bounding box that excludes header and footer areas
            height = page.height
            bounding_box = (
                0,
                height * header_height,
                page.width,
                height * (1 - footer_height),
            )
            cropped = page.within_bbox(bounding_box)

            # Extract tables first
            tables: List[pd.DataFrame] = []
            for raw in cropped.extract_tables() or []:
                if raw and raw[0]:
                    df = pd.DataFrame(raw[1:], columns=raw[0])
                    df = df.replace("", pd.NA).dropna(how="all")
                    tables.append(df)

            text = (cropped.extract_text() or "").strip()
            return page_index, text or None, tables

    # ------------------------------------------------------------------
    # Public extraction API
    # ------------------------------------------------------------------

    def extract_images(self, min_width: int = 100, min_height: int = 100) -> List[Dict]:
        """
        Extract embedded images from the PDF using PyMuPDF.
        Respects the same header/footer exclusion zones as extract_content().

        Args:
            min_width:  Minimum image width in pixels. Images smaller than this
                        are assumed decorative and skipped. Default: 100.
            min_height: Minimum image height in pixels. Default: 100.

        Returns:
            List of dicts, each containing:
                page   (int)   — 1-based page number
                bytes  (bytes) — raw image bytes in original encoding
                ext    (str)   — 'png', 'jpeg', 'webp', or 'gif'
                width  (int)   — pixel width
                height (int)   — pixel height
        """
        images: List[Dict] = []
        seen_xrefs: set = set()
        try:
            doc = fitz.open(self.pdf_path)
        except Exception as e:
            logger.error(f"PyMuPDF could not open PDF for image extraction: {e}")
            return images
        try:
            for page_num, page in enumerate(doc):
                for img in page.get_images(full=True):
                    xref = img[0]
                    if xref in seen_xrefs:
                        logger.debug(f"Page {page_num + 1}: skipping duplicate image (xref={xref})")
                        continue
                    try:
                        base_image = doc.extract_image(xref)
                    except Exception:
                        logger.debug(f"Page {page_num + 1}: skipping unextractable image (xref={xref})")
                        continue
                    w = base_image.get('width', 0)
                    h = base_image.get('height', 0)
                    if w < min_width or h < min_height:
                        logger.debug(
                            f"Page {page_num + 1}: skipping small image ({w}x{h}px, "
                            f"minimum {min_width}x{min_height}px)"
                        )
                        continue
                    ext = base_image.get('ext', 'png')
                    if ext not in ('png', 'jpeg', 'webp', 'gif'):
                        logger.debug(
                            f"Page {page_num + 1}: skipping unsupported format '{ext}' (xref={xref})"
                        )
                        continue
                    raw_bytes = base_image['image']
                    if len(raw_bytes) > 10 * 1024 * 1024:
                        logger.warning(
                            f"Page {page_num + 1}: skipping oversized image "
                            f"({len(raw_bytes) // 1024}KB, xref={xref})"
                        )
                        continue
                    seen_xrefs.add(xref)
                    images.append({
                        'page': page_num + 1,
                        'bytes': raw_bytes,
                        'ext': ext,
                        'width': w,
                        'height': h,
                    })
            logger.info(
                f"Image extraction complete: {len(images)} usable image(s) from {self.pdf_path}"
            )
        finally:
            doc.close()
        return images

    def extract_content(self) -> Dict[str, Union[List[str], List[pd.DataFrame]]]:
        """
        Extract all text and tables from the PDF using a thread pool.
        Caches results after first extraction to speed up subsequent calls.

        Returns:
            Dict: Dictionary with keys:
            {
                "text": List of extracted text strings (one per page),
                "tables": List of pandas DataFrames containing extracted tables
            }
        """

        if self._cache is not None:
            return self._cache

        try:
            # Single disk read — all threads work from this bytes object.
            with open(self.pdf_path, "rb") as f:
                pdf_bytes = f.read()

            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                # Peek at first page to check if handwritten to determine extraction strategy
                if self._page_is_handwritten(pdf.pages[0]):
                    logger.info(
                        "Handwritten content detected - switching to Document AI OCR."
                    )
                    # TODO: Perhaps switch to a hybrid approach, where the below OCR extraction is only done for singular pages.
                    # Would make it cheaper token and time-wise
                    # If this is implemented, move these ~10 lines of logic into _extract_single_page()
                    self._cache = self._extract_with_document_ai()
                    return self._cache

                # Peek at page count
                page_count = len(pdf.pages)

            logger.info(f"Extracting {page_count} pages ({self.max_workers} workers)")

            results: Dict[int, Tuple] = {}
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {
                    pool.submit(
                        self._extract_single_page,
                        pdf_bytes,
                        index,
                        self.header_height,
                        self.footer_height,
                    ): index
                    for index in range(page_count)
            with pdfplumber.open(self.pdf_path) as pdf:
                self.pdf = pdf
                all_text = []
                all_tables = []
                # Check only the first page for handwritten content to save LLM calls
                first_page = pdf.pages[0] if pdf.pages else None
                if first_page and self.is_handwritten(first_page):
                    logger.info(
                        "Handwritten content detected on first page – switching to Document AI OCR for the entire PDF."
                    )
                    return self._extract_with_document_ai()

                for page in pdf.pages:

                    # Get page dimensions
                    height = page.height
                    header_boundary = height * self.header_height
                    footer_boundary = height * (1 - self.footer_height)

                    # Extract content from the middle section of the page
                    middle_section = {
                        'top': header_boundary,
                        'bottom': footer_boundary,
                        'left': 0,
                        'right': page.width
                    }

                    # Extract tables first
                    tables = page.within_bbox(
                        (middle_section['left'], middle_section['top'],
                         middle_section['right'], middle_section['bottom'])
                    ).extract_tables()

                    if tables:
                        for table in tables:
                            # Convert table to pandas DataFrame and clean it
                            df = pd.DataFrame(table[1:], columns=table[0])
                            df = df.replace('', pd.NA).dropna(how='all')
                            all_tables.append(df)

                    # Extract text excluding table areas
                    text = page.within_bbox(
                        (middle_section['left'], middle_section['top'],
                         middle_section['right'], middle_section['bottom'])
                    ).extract_text()

                    if text.strip():
                        all_text.append(text.strip())

                return {
                    'text': all_text,
                    'tables': all_tables
                }
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        results[index] = future.result()
                    except Exception as e:
                        logger.error(f"Page {index} failed: {e}")
                        results[index] = (index, None, [])

            all_text: List[str] = []
            all_tables: List[pd.DataFrame] = []
            for index in sorted(results.keys()):
                _, text, tables = results[index]
                if text:
                    all_text.append(text)
                all_tables.extend(tables)

            all_images = self.extract_images()
            self._cache = {"text": all_text, "tables": all_tables, "images": all_images}
            return self._cache

        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            raise

    def get_formatted_text(self) -> str:
        """
        Get well-formatted text content from the PDF

        Returns:
            str: Formatted text content
        """

        content = self.extract_content()
        return "\n\n".join(content["text"])

    def get_tables(self) -> List[pd.DataFrame]:
        """
        Get list of tables from the PDF

        Returns:
            List[pd.DataFrame]: List of pandas DataFrames containing table data
        """

        content = self.extract_content()
        return content["tables"]

    def save_tables_to_excel(self, output_path: str):
        """
        Save extracted tables to an Excel file

        Args:
            output_path (str): Path to save the Excel file
        """

        tables = self.get_tables()
        if not tables:
            logger.warning("No tables found in the PDF")
            return

        with pd.ExcelWriter(output_path) as writer:
            for i, df in enumerate(tables):
                df.to_excel(writer, sheet_name=f"Table_{i + 1}", index=False)

        logger.info(f"Tables saved to {output_path}")
