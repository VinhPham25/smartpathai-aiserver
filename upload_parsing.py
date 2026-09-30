"""Safe temporary parsing for uploaded sample exam PDFs."""
import asyncio
import os
import shutil
import tempfile
from fastapi import UploadFile
from pdfparser import PDFParser


async def parse_uploaded_pdf(file: UploadFile) -> dict:
    # Caller-controlled names never become filesystem paths.
    with tempfile.TemporaryDirectory(prefix="practice-exam-") as directory:
        path = os.path.join(directory, "sample.pdf")
        await file.seek(0)
        def parse():
            with open(path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            # Exam titles, instructions and shared stems often sit in page margins.
            return PDFParser(path, header_height=0, footer_height=0).extract_content()
        return await asyncio.get_running_loop().run_in_executor(None, parse)
