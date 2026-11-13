# PDF Multimodal Extraction Pipeline
## Enhancing Graph RAG with Images, Tables, and Embedded Visuals

> **Status (Fall 2026):** Image extraction + GPT-4o vision pass **shipped**. Tables are still extracted by pdfplumber but **not** sent into graph generation. Full-page `pdf2image` fallback is **not** implemented.
> Current behavior: [README.md](README.md). This file is the original design discussion.

---

## Overview

The current pipeline extracts text from PDFs using `pdfplumber` and sends it to GPT-4o for Cypher generation. The goal is to extend this to also capture **embedded images**, **tables**, and other visual content, enriching the knowledge graph with multimodal data.

---

## Current Stack

| Component | Tool | Purpose |
|---|---|---|
| Text extraction | `pdfplumber` | Parse and clean page text |
| Table extraction | `pdfplumber` | Detect and parse tabular data |
| LLM | GPT-4o | Generate Cypher for graph RAG |
| Graph DB | Neo4j | Store and query knowledge graph |

---

## Proposed Addition: Image Extraction

### Why Not pdfplumber for Images?

`pdfplumber` can technically retrieve raw image bytes, but has significant limitations:

- No support for JPEG2000, CCITT, or other compressed formats common in PDFs
- No bounding box metadata per image
- Re-compresses images on extraction (lossy for downstream vision models)
- Slow on image-heavy documents

### Recommended Tool: PyMuPDF (`fitz`)

PyMuPDF is the best general-purpose library for image extraction from PDFs:

- Extracts images in their **original encoding** (no recompression)
- Provides **bounding box per image** — critical for spatial context
- Handles all major image formats embedded in PDFs
- Fast, even on large documents
- Works alongside pdfplumber — no need to replace existing logic

### Complementary Role

```
pdfplumber  →  text, tables
PyMuPDF     →  embedded images
pdf2image   →  fallback: render full page as image (for vector graphics, diagrams)
```

---

## Extraction Architecture

### Image Extraction with PyMuPDF

```python
import fitz  # PyMuPDF

def extract_images(self) -> List[Dict]:
    images = []
    doc = fitz.open(self.pdf_path)

    for page_num, page in enumerate(doc):
        page_height = page.rect.height
        header_boundary = page_height * self.header_height
        footer_boundary = page_height * (1 - self.footer_height)

        for img in page.get_images(full=True):
            xref = img[0]
            bbox = page.get_image_bbox(img)

            # Respect same header/footer exclusion zones
            if bbox.y0 < header_boundary or bbox.y1 > footer_boundary:
                continue

            base_image = doc.extract_image(xref)
            images.append({
                'page': page_num + 1,
                'bbox': (bbox.x0, bbox.y0, bbox.x1, bbox.y1),
                'bytes': base_image['image'],
                'ext': base_image['ext'],   # 'png', 'jpeg', etc.
                'width': base_image['width'],
                'height': base_image['height'],
            })

    doc.close()
    return images
```

### Updated `extract_content` Return Shape

```python
return {
    'text': all_text,        # List[str]
    'tables': all_tables,    # List[pd.DataFrame]
    'images': all_images     # List[Dict] — see above
}
```

---

## Spatial Context: Associating Images with Text

The `bbox` from PyMuPDF gives you the image's position on the page. You can use this to find nearby text chunks extracted by pdfplumber, allowing you to pass **image + surrounding context** to GPT-4o together.

```python
def get_text_near_image(self, page_text_blocks, image_bbox, proximity=50) -> str:
    """
    Find text blocks that appear near an image based on bounding box proximity.
    proximity: pixel distance threshold
    """
    nearby = []
    ix0, iy0, ix1, iy1 = image_bbox

    for block in page_text_blocks:
        bx0, by0, bx1, by1, text = block
        vertical_distance = min(abs(by1 - iy0), abs(iy1 - by0))
        if vertical_distance < proximity:
            nearby.append(text)

    return ' '.join(nearby)
```

This is valuable for the graph RAG layer — a chart of sales figures means something very different without the heading "Q3 Revenue by Region" above it.

---

## GPT-4o Dispatch Strategy

GPT-4o accepts both text and images natively. Each extracted image can be sent as base64 alongside its spatial context.

```python
import base64

def build_image_message(image: Dict, context_text: str) -> dict:
    b64 = base64.b64encode(image['bytes']).decode('utf-8')
    media_type = f"image/{image['ext']}"

    return {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": f"The following image was found on page {image['page']}. "
                        f"Nearby text context: {context_text}\n\n"
                        "Extract any entities, relationships, or facts visible in this image "
                        "and return Cypher CREATE statements for a Neo4j knowledge graph."
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{media_type};base64,{b64}"
                }
            }
        ]
    }
```

---

## Implementation Ideas

### 1. Unified Multimodal Chunk

Instead of sending text, tables, and images separately, assemble a **unified chunk per page** before calling GPT-4o. This gives the model the most context for Cypher generation.

```
Page N → {
  text:   "...",
  tables: [df1, df2],      # serialized to markdown
  images: [img1, img2]     # as base64
}
```

Tables can be serialized to markdown for the text portion:
```python
df.to_markdown(index=False)
```

**Pros:** GPT-4o sees the full page in one shot, better spatial reasoning  
**Cons:** Large pages may hit token limits; more expensive per call

---

### 2. Per-Element Dispatch with Type Tagging

Process each extracted element (text chunk, table, image) as a separate GPT-4o call, tagging each with its type and page origin.

```
element = {
  "type": "image" | "table" | "text",
  "page": 3,
  "content": ...,
  "source_pdf": "doc.pdf"
}
```

Each call returns Cypher, which is accumulated and batch-committed to Neo4j.

**Pros:** Easier to retry failed elements; granular logging; cheaper if many pages have no images  
**Cons:** Loses cross-element spatial context; more round trips

---

### 3. Two-Pass Pipeline

**Pass 1 — Structural:** Use GPT-4o on text + tables only to generate the base graph (entities, relationships, properties).

**Pass 2 — Visual enrichment:** For each extracted image, call GPT-4o with the image + the Cypher node IDs already in the graph as context, asking it to enrich or link existing nodes.

```
Pass 1: "Create nodes for all entities in this text."
Pass 2: "Given these existing nodes: [...], what additional 
         properties or relationships does this image imply?"
```

**Pros:** Avoids redundant entity creation; images augment rather than duplicate  
**Cons:** More complex orchestration; Pass 2 depends on Pass 1 completing cleanly

---

### 4. Vector-Embedded Image Descriptions

Rather than sending images directly to the Cypher generation prompt, use GPT-4o Vision first to generate a **text description** of each image, then embed that description and store it in Neo4j alongside the node it relates to.

```
Image → GPT-4o Vision → "A bar chart showing monthly revenue..."
      → Embed description → Store as vector property on :Document node
      → Also generate Cypher to link to relevant entity nodes
```

This makes images **searchable via vector similarity** in your graph RAG retrieval layer, not just present as raw bytes.

---

### 5. Fallback: Full-Page Rendering

For PDFs with vector diagrams, flowcharts, or mixed-content pages where PyMuPDF finds no discrete embedded images, render the entire page as a raster image using `pdf2image`:

```python
from pdf2image import convert_from_path

def render_page_as_image(pdf_path: str, page_num: int) -> Image:
    pages = convert_from_path(pdf_path, first_page=page_num, last_page=page_num, dpi=150)
    return pages[0]
```

Trigger this fallback when `extract_images()` returns an empty list for a given page but the page has non-trivial visual content (detectable via pixel variance, similar to your existing `is_handwritten` heuristic).

---

## Suggested Dependency Additions

```txt
# Add to requirements.txt
PyMuPDF>=1.23.0       # fitz — image extraction
pdf2image>=1.16.0     # full-page raster fallback (requires poppler)
```

No changes needed to existing pdfplumber, pandas, or Neo4j dependencies.

---

## Summary

| Concern | Recommendation |
|---|---|
| Image extraction | PyMuPDF alongside existing pdfplumber |
| Spatial context | Associate images with nearby text via bbox proximity |
| GPT-4o input | base64 image + context text in a single message |
| Vector diagrams | pdf2image fallback for full-page rendering |
| Pipeline strategy | Start with Option 1 (unified page chunk), migrate to Option 3 (two-pass) as graph matures |
| Searchability | Option 4 (vector-embedded descriptions) for production retrieval |