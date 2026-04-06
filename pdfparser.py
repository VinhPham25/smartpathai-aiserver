from google.cloud import documentai
from google.api_core.client_options import ClientOptions
from langchain_core.runnables import  RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import StrOutputParser
from langchain_community.graphs import Neo4jGraph
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.chat_models import ChatOllama
from langchain_experimental.graph_transformers import LLMGraphTransformer
from neo4j import GraphDatabase
from yfiles_jupyter_graphs import GraphWidget
from langchain_community.vectorstores import Neo4jVector
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores.neo4j_vector import remove_lucene_chars
from langchain_ollama import OllamaEmbeddings
import os
from langchain_experimental.llms.ollama_functions import OllamaFunctions
from neo4j import  Driver
from dotenv import load_dotenv
import os
import openai
ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(ENV_PATH)
import pdfplumber
import pandas as pd
from PIL import Image
import pytesseract
import io
import numpy as np
from typing import Dict, List, Union, Tuple
import logging
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from Neo4jHandler import Neo4jHandler
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFParser:
    def __init__(self, pdf_path: str, header_height: float = 0.1, footer_height: float = 0.1):
        """
        Initialize the PDF parser

        Args:
            pdf_path (str): Path to the PDF file
            header_height (float): Percentage of page height to ignore at top (default: 0.1 or 10%)
            footer_height (float): Percentage of page height to ignore at bottom (default: 0.1 or 10%)
        """
        self.pdf_path = pdf_path
        self.header_height = header_height
        self.footer_height = footer_height
        self.pdf = None

    def is_handwritten(self, page) -> bool:
        """
        Check if a page contains handwritten content that would require OCR
        This is a basic implementation that can be enhanced based on specific needs

        Args:
            page: PDF page object

        Returns:
            bool: True if handwritten content is detected
        """
        # Convert page to image
        img = page.to_image()
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='PNG')
        image = Image.open(img_bytes)

        # Convert to grayscale and analyze pixel distribution
        gray_image = image.convert('L')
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

    def _extract_with_document_ai(self) -> Dict[str, Union[List[str], List[pd.DataFrame]]]:
        """
        Send the entire PDF to Google Document AI and reconstruct page-level text.

        Reads GCP_PROJECT_ID, GCP_LOCATION, and DOCAI_PROCESSOR_ID from env.

        Returns:
            Dict with keys:
                "text"   – list of per-page text strings
                "tables" – empty list (handwritten OCR path does not extract tables)
        """
        project_id  = os.environ.get("GCP_PROJECT_ID")
        location    = os.environ.get("GCP_LOCATION")
        processor_id = os.environ.get("DOCAI_PROCESSOR_ID")

        missing = [v for v, val in [
            ("GCP_PROJECT_ID", project_id),
            ("GCP_LOCATION", location),
            ("DOCAI_PROCESSOR_ID", processor_id),
        ] if not val]

        if missing:
            msg = f"Document AI extraction requires env vars: {', '.join(missing)}"
            logger.error(msg)
            raise ValueError(msg)

        logger.info("Starting Document AI extraction for handwritten PDF: %s", self.pdf_path)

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
        return {"text": all_text, "tables": []}

    # ------------------------------------------------------------------
    # Public extraction API
    # ------------------------------------------------------------------

    def extract_content(self) -> Dict[str, Union[List[str], List[pd.DataFrame]]]:
        """
        Extract content from the PDF while ignoring headers and footers

        Returns:
            Dict containing lists of extracted text and tables
        """
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                self.pdf = pdf
                all_text = []
                all_tables = []

                for page in pdf.pages:
                    # Check for handwritten content
                    if self.is_handwritten(page):
                        logger.info(
                            "Handwritten content detected on page %d – switching to Document AI OCR.",
                            page.page_number,
                        )
                        return self._extract_with_document_ai()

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

        except Exception as e:
            logger.error(f"Error processing PDF: {str(e)}")
            raise

    def get_formatted_text(self) -> str:
        """
        Get well-formatted text content from the PDF

        Returns:
            str: Formatted text content
        """
        content = self.extract_content()
        return '\n\n'.join(content['text'])

    def get_tables(self) -> List[pd.DataFrame]:
        """
        Get list of tables from the PDF

        Returns:
            List[pd.DataFrame]: List of pandas DataFrames containing table data
        """
        content = self.extract_content()
        return content['tables']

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
                df.to_excel(writer, sheet_name=f'Table_{i+1}', index=False)

        logger.info(f"Tables saved to {output_path}")

