"""
One-time script to generate the three fixture PDFs needed by the test suite.
Run from the project root:

    pip install reportlab pillow
    python tests/create_fixtures.py

Produces:
    tests/fixtures/sample_with_images.pdf  — 2-page PDF with 2 embedded PNGs (>100x100)
                                             and one header-zone image (should be excluded)
    tests/fixtures/sample_no_images.pdf    — 1-page text-only PDF
    tests/fixtures/sample_small_images.pdf — 1-page PDF with a single 50x50px PNG
"""
import io
import os
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

FIXTURE_DIR = os.path.join(os.path.dirname(__file__), 'fixtures')
os.makedirs(FIXTURE_DIR, exist_ok=True)


def make_png_bytes(width: int, height: int, color=(100, 150, 200)) -> bytes:
    img = Image.new('RGB', (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


# ── sample_with_images.pdf ──────────────────────────────────────────────────
def create_with_images():
    path = os.path.join(FIXTURE_DIR, 'sample_with_images.pdf')
    c = canvas.Canvas(path, pagesize=A4)
    width, height = A4  # 595 x 842 pts

    # Page 1: one 200x200 image in the middle content zone (~y=350)
    c.drawString(72, 750, "Page 1: academic content with a diagram.")
    img_bytes = make_png_bytes(200, 200, color=(80, 120, 200))
    img_io = io.BytesIO(img_bytes)
    c.drawImage(
        __import__('reportlab.lib.utils', fromlist=['ImageReader']).ImageReader(img_io),
        72, 320, width=200, height=200
    )
    c.drawString(72, 300, "Figure 1: A sample diagram illustrating the concept.")
    c.showPage()

    # Page 2: one 150x150 image in middle + one small header image (y > 758, top 10%)
    header_img_bytes = make_png_bytes(120, 120, color=(200, 80, 80))
    header_io = io.BytesIO(header_img_bytes)
    # Header zone: top 10% of 842pt page = above y=757.8
    c.drawImage(
        __import__('reportlab.lib.utils', fromlist=['ImageReader']).ImageReader(header_io),
        72, 760, width=120, height=60   # placed in header — should be excluded
    )
    c.drawString(72, 700, "Page 2: more content.")
    img2_bytes = make_png_bytes(150, 150, color=(80, 200, 80))
    img2_io = io.BytesIO(img2_bytes)
    c.drawImage(
        __import__('reportlab.lib.utils', fromlist=['ImageReader']).ImageReader(img2_io),
        72, 450, width=150, height=150
    )
    c.showPage()

    c.save()
    print(f"Created: {path}")


# ── sample_no_images.pdf ────────────────────────────────────────────────────
def create_no_images():
    path = os.path.join(FIXTURE_DIR, 'sample_no_images.pdf')
    c = canvas.Canvas(path, pagesize=A4)
    c.drawString(72, 750, "This PDF contains only text, no embedded images.")
    c.drawString(72, 720, "Photosynthesis is the process by which plants convert sunlight.")
    c.showPage()
    c.save()
    print(f"Created: {path}")


# ── sample_small_images.pdf ─────────────────────────────────────────────────
def create_small_images():
    path = os.path.join(FIXTURE_DIR, 'sample_small_images.pdf')
    c = canvas.Canvas(path, pagesize=A4)
    c.drawString(72, 750, "This PDF contains only small decorative images.")
    # Embed a 50x50 image — below the 100x100 threshold
    small_bytes = make_png_bytes(50, 50, color=(150, 150, 150))
    small_io = io.BytesIO(small_bytes)
    c.drawImage(
        __import__('reportlab.lib.utils', fromlist=['ImageReader']).ImageReader(small_io),
        72, 600, width=50, height=50
    )
    c.showPage()
    c.save()
    print(f"Created: {path}")


if __name__ == '__main__':
    create_with_images()
    create_no_images()
    create_small_images()
    print("All fixture PDFs created successfully.")
