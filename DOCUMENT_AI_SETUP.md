# Document AI setup

Google Document AI is the **handwritten / scanned PDF** path. Digital (born-digital) PDFs use pdfplumber + PyMuPDF and do **not** need this.

When it runs: `PDFParser._page_is_handwritten()` rasterizes page 0. If pixel standard deviation is `> 75`, the **entire PDF** is sent to Document AI. That path returns text only (`tables` and `images` empty), so the vision pass is skipped.

## 1. Service account key

In Google Cloud Console, download the JSON key for the `docai-backend` service account (or the account your team uses for Document AI).

## 2. Place the key locally

```text
smartpathai-aiserver/keys/<service-account>.json
```

Create `keys/` if needed. **Do not commit this file** (the folder is gitignored).

## 3. `.env`

```bash
GOOGLE_APPLICATION_CREDENTIALS=keys/<service-account>.json
GCP_PROJECT_ID=<your-project-id>
GCP_LOCATION=us
DOCAI_PROCESSOR_ID=<processor-id>
```

`pdfparser.py` reads `GCP_PROJECT_ID`, `GCP_LOCATION`, and `DOCAI_PROCESSOR_ID`. The Google client uses Application Default Credentials, so `GOOGLE_APPLICATION_CREDENTIALS` must point at the JSON key (path relative to the process working directory, usually the repo root).

Missing GCP vars on a handwritten PDF raise `ValueError` and fail `/process-pdf`.

## 4. Dependency

`google-cloud-documentai` is already in `requirements.txt`. If you installed an older subset of deps:

```bash
pip install google-cloud-documentai
```

## Docker

Mount or copy `keys/` into the container and set the same env vars. The default `Dockerfile` does not bake credentials into the image (correct — keep keys out of the build).
