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
        Check if a page contains handwritten content that would require OCR
        This is a basic implementation that can be enhanced based on specific needs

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

        # Calculate standard deviation of pixel values
        # Handwritten content typically has higher variance in pixel values
        std_dev = np.std(pixels)

        # This threshold can be adjusted based on your specific needs
        return std_dev > 75  # Arbitrary threshold, adjust based on testing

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

            # Keep empty pages so list indices continue to match PDF page numbers.
            all_text.append(page_text.strip())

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

            ocr_error = None
            ocr_content = None
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                # Peek at first page to check if handwritten to determine extraction strategy
                if self._page_is_handwritten(pdf.pages[0]):
                    logger.info(
                        "Handwritten content detected - switching to Document AI OCR."
                    )
                    # TODO: Perhaps switch to a hybrid approach, where the below OCR extraction is only done for singular pages.
                    # Would make it cheaper token and time-wise
                    # If this is implemented, move these ~10 lines of logic into _extract_single_page()
                    try:
                        content = self._extract_with_document_ai()
                    except Exception as error:
                        ocr_error = error
                        logger.warning("OCR failed; trying selectable text and images.", exc_info=True)
                    else:
                        if any(text.strip() for text in content.get("text", [])):
                            content["images"] = self.extract_images()
                            self._cache = content
                            return self._cache
                        ocr_content = content
                        logger.warning("OCR returned no text; trying selectable text and images.")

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
                all_text.append(text or "")
                all_tables.extend(tables)

            all_images = self.extract_images()
            # The pixel-variance heuristic can miss handwriting and scanned pages.
            # Also check text-free pages in mixed documents; ignore truly blank pages.
            has_text = any(text.strip() for text in all_text)
            needs_ocr = not has_text
            if has_text and any(not text.strip() for text in all_text):
                try:
                    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
                        needs_ocr = any(
                            not all_text[index].strip() and (page.get_images() or page.get_drawings())
                            for index, page in enumerate(doc)
                        )
                except Exception:
                    logger.warning("Could not inspect text-free pages for OCR; keeping selectable text.", exc_info=True)
            if needs_ocr:
                logger.info("PDF contains content without selectable text - trying Document AI OCR.")
                try:
                    if ocr_error is not None:
                        raise ocr_error
                    if ocr_content is None:
                        ocr_content = self._extract_with_document_ai()
                    ocr_text = ocr_content["text"]
                    if has_text:
                        all_text = [text if text.strip() else (ocr_text[i] if i < len(ocr_text) else "")
                                    for i, text in enumerate(all_text)]
                    else:
                        all_text = ocr_text
                    all_tables.extend(ocr_content.get("tables", []))
                except Exception:
                    if not has_text and not all_images:
                        raise
                    logger.warning("OCR failed; continuing with available text and images.", exc_info=True)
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
