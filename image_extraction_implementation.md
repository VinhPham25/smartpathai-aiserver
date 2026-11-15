# Image Extraction — Implementation Plan

> **Status (Fall 2026):** The two-pass pipeline described here is **implemented**.
> - `pdfparser.py` — `extract_images()` (PyMuPDF)
> - `helpers.py` — `chat_generate_json_for_image()` (GPT-4o vision; JSON, not Cypher)
> - `api.py` — Pass 2 after text chunks, then one Neo4j upsert
>
> Treat this file as historical design notes. Current behavior: [README.md](README.md).
> Open questions below are resolved in code as: skip images smaller than 100×100; no image bytes in Neo4j (JSON only); Document AI path skips images; cancel flag is not checked mid-process.

This document translates the ideas in `image_extraction_ideas.md` into a concrete implementation plan for this codebase.
(this is from claude)

---

## Open Questions (need answers before finalizing)

Several decisions below depend on answers to these questions. They're marked with `[Q#]` throughout.

**[Q1] Which pipeline strategy?**
The ideas doc outlines 5 options. The answer determines how `api.py` and `helpers.py` are restructured:
- **Option 1 (Unified page chunk):** Assemble text + tables + images per page into one GPT-4o call. Best context for the model; riskier for token limits on dense pages.
- **Option 2 (Per-element dispatch):** Each image is a separate GPT-4o call. Simpler to implement and retry; loses spatial context.
- **Option 3 (Two-pass):** Text/tables first (existing flow), then images enrich the already-created graph. Most accurate; most complex orchestration.
- **Option 4 (Vector descriptions):** GPT-4o generates a text description of each image first; that description is embedded and stored as a vector. Best for retrieval; adds an extra round-trip per image.
- **Option 5 (Full-page rendering fallback only):** Only renders pages as images when no embedded images are found. Most conservative change to the existing pipeline.

Recommendation pending your answer — but Option 3 (two-pass) is probably the cleanest fit for the existing architecture since it doesn't break the current text processing loop.

**[Q2] Should image bytes/base64 be stored in Neo4j?**
Neo4j can store large strings, but storing many base64 images on nodes would balloon the DB size and slow queries. The options are:
- Store only the GPT-4o-generated description (text) — no raw bytes in Neo4j
- Store a reference (e.g. filename) to an image saved on disk or object storage
- Store the full base64 string on the node (simplest, but heaviest)

**[Q3] Should small/decorative images be filtered out?**
PDFs often contain tiny icons, logos, and decorative elements that carry no educational content. Should there be a minimum pixel threshold (e.g. skip images smaller than 100×100px) to avoid sending noise to GPT-4o? If yes, what size feels right?

**[Q4] What happens with the Document AI (handwritten) path?**
Currently `_extract_with_document_ai()` returns `{"text": ..., "tables": []}` and skips image extraction entirely. Should images also be extracted from handwritten documents, or is it OK to skip images on that path for now?

**[Q5] Should image processing be cancellable?**
The current text loop checks `cancellation_requested()` between each chunk. Should the image processing loop respect the same cancellation flag, or is it acceptable to always finish image processing once text is done?

---

## What Changes and Where

### 1. `pdfparser.py` — Add `extract_images()`

This is the most self-contained change. Add a new method to `PDFParser` using PyMuPDF alongside the existing `pdfplumber` logic. No existing method needs to be removed or replaced.

```python
# New import at top of file
import fitz  # PyMuPDF

def extract_images(self, min_width: int = 100, min_height: int = 100) -> List[Dict]:
    """
    Extract embedded images from the PDF using PyMuPDF.
    Respects the same header/footer boundaries as extract_content().

    Returns:
        List of dicts, each with:
            page     (int)   — 1-based page number
            bbox     (tuple) — (x0, y0, x1, y1) in PDF points
            bytes    (bytes) — raw image bytes in original encoding
            ext      (str)   — 'png', 'jpeg', etc.
            width    (int)
            height   (int)
    """
    images = []
    doc = fitz.open(self.pdf_path)

    for page_num, page in enumerate(doc):
        page_height = page.rect.height
        header_boundary = page_height * self.header_height
        footer_boundary = page_height * (1 - self.footer_height)

        for img in page.get_images(full=True):
            xref = img[0]
            bbox = page.get_image_bbox(img)

            # Skip header/footer zones (matches existing pdfplumber behavior)
            if bbox.y0 < header_boundary or bbox.y1 > footer_boundary:
                continue

            base_image = doc.extract_image(xref)
            w, h = base_image['width'], base_image['height']

            # [Q3] — skip tiny/decorative images
            if w < min_width or h < min_height:
                continue

            images.append({
                'page': page_num + 1,
                'bbox': (bbox.x0, bbox.y0, bbox.x1, bbox.y1),
                'bytes': base_image['image'],
                'ext': base_image['ext'],
                'width': w,
                'height': h,
            })

    doc.close()
    return images
```

`extract_content()` return shape would be updated to include images:

```python
return {
    'text': all_text,       # List[str] — unchanged
    'tables': all_tables,   # List[pd.DataFrame] — unchanged
    'images': all_images    # List[Dict] — new
}
```

The handwritten path (`_extract_with_document_ai`) would also return `'images': []` for now unless Q4 answer changes this.

---

### 2. `helpers.py` — Add `chat_generate_cypher_for_image()`

The existing `chat_generate_cypher(chunk, global_schema, graph_id, subject)` takes a text chunk. We need a parallel function that accepts an image + context text.

The new function would:
1. Base64-encode the image bytes
2. Build a multimodal OpenAI message (text + `image_url` with `data:` URI)
3. Call GPT-4o with the subject-specific prompt adapted for visual content
4. Return a Cypher string, same as `chat_generate_cypher`

```python
import base64

def chat_generate_cypher_for_image(
    image: Dict,           # dict from extract_images()
    context_text: str,     # nearby text from same page
    global_schema: Dict,
    graph_id: str,
    subject: str = 'default'
) -> Optional[str]:
    b64 = base64.b64encode(image['bytes']).decode('utf-8')
    media_type = f"image/{image['ext']}"

    # Load the same subject prompt used for text, or a separate visual prompt
    prompt_text = load_subject_prompt(subject)  # existing logic, reuse

    messages = [
        {
            "role": "system",
            "content": prompt_text
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"The following image appears on page {image['page']} of the document. "
                        f"Nearby text: {context_text}\n\n"
                        f"Existing graph schema — Nodes: {list(global_schema['nodes'])}, "
                        f"Relationships: {list(global_schema['relationships'])}.\n\n"
                        f"Extract any entities, relationships, or facts visible in this image "
                        f"and return Cypher CREATE/MERGE statements. "
                        f"Tag all nodes with graphId: '{graph_id}'."
                    )
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{b64}"}
                }
            ]
        }
    ]

    # Call OpenAI — same client already used in helpers.py
    response = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        max_completion_tokens=2000
    )
    return response.choices[0].message.content
```

A helper for spatial context (already sketched in the ideas doc) would also live here:

```python
def get_text_near_image(page_text: str, image_bbox: tuple, page_height: float, proximity_ratio: float = 0.1) -> str:
    """
    Returns a substring of page_text that is spatially close to the image.
    Since pdfplumber gives us page text as a flat string (not blocks),
    a simpler approach: return the full page text if the page is short,
    or the first/last N characters as a proxy.

    NOTE: For better spatial precision, pdfplumber's extract_words()
    can give per-word bounding boxes — may be worth upgrading later.
    """
    return page_text[:500] if page_text else ""
```

> **Note:** The quality of context-text-to-image association depends on Q1. If we go with Option 3 (two-pass), the image call gets the full existing graph as context, which is more valuable than nearby text.

---

### 3. `api.py` — Add Image Processing Loop

This depends heavily on Q1, but here is the structure for Option 3 (two-pass), the recommended approach:

**Current flow (unchanged for Pass 1):**
```
extract_content() → get_formatted_text() → split chunks → chat_generate_cypher() × N → neo4j
```

**New Pass 2 (after existing loop completes):**
```python
# After the existing chunk loop and before generate_embeddings()

parser_full = PDFParser(file_path)
content = parser_full.extract_content()
images = content.get('images', [])

if images:
    logger.info(f"Starting image processing pass: {len(images)} images found")

    # Re-read page text for spatial context
    page_texts = {i + 1: text for i, text in enumerate(content['text'])}

    for img in images:
        if cancellation_requested():   # [Q5]
            break

        context = get_text_near_image(
            page_texts.get(img['page'], ''),
            img['bbox'],
            page_height=None   # simplified for now
        )

        try:
            cypher = chat_generate_cypher_for_image(
                img, context, global_schema, graph_id, subject=subject
            )
            if cypher:
                cypher = remove_code_block_markers(cypher)
                neo4j_handler.execute_cypher(cypher)
                logger.info(f"Processed image on page {img['page']}")
        except Exception as e:
            logger.error(f"Error processing image on page {img['page']}: {e}")
            continue
```

The API response would gain an `images_processed` field:

```python
return JSONResponse(content={
    "status": "success",
    "graph_id": graph_id,
    "processed_chunks": processed_chunks,
    "total_chunks": total_chunks,
    "images_processed": images_processed,   # new
    "failed_chunks": failed_chunks
})
```

---

### 4. `requirements.txt` — New Dependencies

```txt
PyMuPDF>=1.23.0       # fitz — image extraction from PDFs
pdf2image>=1.16.0     # full-page raster fallback (needs poppler installed separately)
```

`pdf2image` is only needed if the full-page rendering fallback (Option 5) is also implemented.

---

## Rough File-by-File Change Summary

| File | Change | Size |
|------|--------|------|
| `pdfparser.py` | Add `extract_images()` method; update `extract_content()` return type | ~50 lines added |
| `helpers.py` | Add `chat_generate_cypher_for_image()` and `get_text_near_image()` | ~60 lines added |
| `api.py` | Add image processing loop after text loop; update response schema | ~30 lines added |
| `requirements.txt` | Add `PyMuPDF` (and optionally `pdf2image`) | 1–2 lines |

No existing methods need to be deleted or renamed. The changes are purely additive until Q1–Q5 are resolved.

---

## Suggested Implementation Order

1. Add `PyMuPDF` to `requirements.txt` and verify install
2. Implement and test `extract_images()` in isolation (just log the image count per page)
3. Implement `chat_generate_cypher_for_image()` in `helpers.py`
4. Add the image loop to `api.py` (after text loop, before embeddings)
5. Test end-to-end with a PDF that has known embedded images
6. Tune the `min_width`/`min_height` filter based on Q3 answer
7. (Optional) Implement full-page rendering fallback for pages with no embedded images

---

## What's NOT Covered Here (pending Q1–Q5)

- Image storage strategy (Q2): if images are to be stored on disk or in object storage, a storage utility and cleanup step are needed
- Vector embedding of image descriptions (Option 4): requires a separate embedding call per image and a new Neo4j property schema
- Upgraded spatial context using `pdfplumber.extract_words()` for per-word bboxes
- Prompt engineering for the visual Cypher generation (the existing prompts in `generate_cypher_prompts/` are text-only)
