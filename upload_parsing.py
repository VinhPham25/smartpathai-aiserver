"""Safe temporary parsing for uploaded sample exam PDFs."""
import asyncio
import base64
import os
import shutil
import tempfile
from fastapi import UploadFile
from pdfparser import PDFParser


async def parse_uploaded_pdf(file: UploadFile, include_page_images=False) -> dict:
    # Caller-controlled names never become filesystem paths.
    with tempfile.TemporaryDirectory(prefix="practice-exam-") as directory:
        path = os.path.join(directory, "sample.pdf")
        await file.seek(0)
        def parse():
            with open(path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            if include_page_images:
                import pymupdf
                with pymupdf.open(path) as pdf:
                    if len(pdf) > 40:
                        raise ValueError('Sample exam exceeds 40 pages; split it before uploading')
                    # Page images already provide the model with scanned text and
                    # diagrams. Do not run a separate OCR pass or require GCP.
                    content = {'text': [f'PDF PAGE {page.number + 1}\n{page.get_text()}' for page in pdf],
                               'tables': [], 'images': []}
                    content['page_images'] = [
                        'data:image/png;base64,' + base64.b64encode(
                            page.get_pixmap(matrix=pymupdf.Matrix(3, 3)).tobytes('png')).decode()
                        for page in pdf]
                    return content
            # Preserve the text-only parser used by existing callers.
            return PDFParser(path, header_height=0, footer_height=0).extract_content()
        return await asyncio.get_running_loop().run_in_executor(None, parse)
