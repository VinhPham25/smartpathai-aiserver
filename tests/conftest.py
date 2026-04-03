import os
import base64
import pytest

FIXTURE_DIR = os.path.join(os.path.dirname(__file__), 'fixtures')


@pytest.fixture
def pdf_with_images():
    return os.path.join(FIXTURE_DIR, 'sample_with_images.pdf')


@pytest.fixture
def pdf_no_images():
    return os.path.join(FIXTURE_DIR, 'sample_no_images.pdf')


@pytest.fixture
def pdf_small_images():
    return os.path.join(FIXTURE_DIR, 'sample_small_images.pdf')


@pytest.fixture
def sample_image_dict():
    """Minimal image dict matching the shape returned by extract_images()."""
    # 1x1 white PNG — valid PNG bytes, smallest possible
    png_1x1 = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
        "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    )
    return {
        'page': 1,
        'bbox': (72.0, 100.0, 250.0, 300.0),
        'bytes': png_1x1,
        'ext': 'png',
        'width': 200,
        'height': 200,
    }


@pytest.fixture
def fake_global_schema():
    return {"nodes": {"Topic", "Definition"}, "relationships": {"HAS_DEFINITION"}}
