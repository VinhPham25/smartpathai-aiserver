import asyncio
import logging
import hmac
import os
import secrets
import shutil
import threading
import uuid
from typing import Dict, List, Optional

import certifi
from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from helpers import (
    chat_generate_conversation_response,
    chat_generate_json,
    chat_generate_json_for_image,
    classify_document_subject,
    ensure_center_based_structure,
    ensure_unique_named_nodes,
    extract_center_name_from_chunk,
    generate_langchain_questions,
    generate_questions,
    generate_questions_with_answers,
    get_driver,
    quiz_clarify_response,
    showGraph,
    store_graph_metadata,
    verify_user_answer,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from Neo4jHandler import Neo4jHandler
from pdfparser import PDFParser
from practice_exam import (generate_practice_exam, grade_practice_exam as grade_exam_service,
                           GradePracticeExamRequest)
from upload_parsing import parse_uploaded_pdf
from answer_sandbox import SandboxUnavailable, require_sandbox_ready
from pydantic import BaseModel
from typing_extensions import deprecated

# Load logger
logger = logging.getLogger(__name__)

# Neo4j Aura's certificate chains to a root that many local Pythons don't trust: Windows only
# downloads it on demand, and python.org builds on macOS ship with no roots at all. The driver
# then fails with "Unable to retrieve routing information". Python's TLS reads SSL_CERT_FILE,
# so point it at certifi's bundle unless the environment already sets one.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

# Initialize FastAPI app
def require_service_token(request: Request, x_service_token: Optional[str] = Header(None)) -> None:
    """Gate every endpoint behind a shared secret known only to the Express server.

    Opt-in so existing deployments keep working: when AI_SERVICE_TOKEN is unset the
    check is skipped (and a warning is logged at startup). /health stays open for
    platform health checks.
    """
    expected = os.getenv("AI_SERVICE_TOKEN")
    if not expected or request.url.path == "/health":
        return
    if not x_service_token or not hmac.compare_digest(x_service_token, expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


_service_token_enabled = bool(os.getenv("AI_SERVICE_TOKEN"))
if not _service_token_enabled:
    logger.warning(
        "AI_SERVICE_TOKEN is not set: all AI server endpoints are publicly callable. "
        "Set it here and on the Express server to restrict access."
    )

# Interactive docs expose the full API surface, so they are disabled once the token is on.
app = FastAPI(
    dependencies=[Depends(require_service_token)],
    docs_url=None if _service_token_enabled else "/docs",
    redoc_url=None if _service_token_enabled else "/redoc",
    openapi_url=None if _service_token_enabled else "/openapi.json",
)


@app.get('/health')
def health():
    try:
        require_sandbox_ready()
    except SandboxUnavailable as exc:
        logger.error('Practice exam sandbox is unavailable: %s', exc)
        raise HTTPException(status_code=503, detail='Practice exam execution service is unavailable')
    return {'status': 'ok'}

# Configure CORS
cors_allow_origins = [
    "http://localhost:5173",
    "http://localhost:4000",
    "https://smart-path-ai-roan.vercel.app",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Monotonic cancellation generation. Each cancel request increments this.
# Each /process-pdf request snapshots the value at start and cancels only if it changes.
_cancel_generation = 0
_cancel_lock = threading.Lock()


@deprecated(
    "Cancellation functionality currently incompatible with batch processing. Will re-enable once we have a more robust solution in place."
)
def _get_cancel_generation() -> int:
    """
    Get the current cancellation generation number in a thread-safe way.

    Returns:
        int: The current cancellation generation number.
    """
    with _cancel_lock:
        return _cancel_generation


@deprecated(
    "Cancellation functionality currently incompatible with batch processing. Will re-enable once we have a more robust solution in place."
)
def _increment_cancel_generation() -> int:
    """
    Increment the cancellation generation number to signal cancellation to any in-progress /process-pdf requests.

    Returns:
        int: The new cancellation generation number.
    """
    global _cancel_generation
    with _cancel_lock:
        _cancel_generation += 1
        return _cancel_generation


def _internal_error(public_message: str) -> JSONResponse:
    """500 response with a fixed message. Details are logged by the caller, never returned."""
    return JSONResponse(status_code=500, content={"status": "error", "detail": public_message})


@app.post("/process-pdf")
async def process_pdf(
    file: UploadFile,
    graph_id: Optional[str] = Query(
        None,
        description="Optional graph ID to update. If not provided, a new graph will be created.",
    ),
    subject: Optional[str] = Query(
        None,
        description="Optional subject type: 'math', 'science', 'english', 'history'. If not provided, will be classified from text.",
    ),
) -> JSONResponse:
    """
    /process-pdf endpoint - handles the entire flow of receiving a PDF, extracting text, generating Cypher queries, and updating/creating a graph in Neo4j.

    Args:
        file (UploadFile): The PDF file uploaded by the user.
        graph_id (str, optional): The ID of the graph to update. If not provided, a new graph will be created.
        subject (str, optional): The subject type: 'math', 'science', 'english', 'history'. If not provided, will be classified from text.

    Raises:
        ValueError: Missing Neo4j credentials in environment variables
        ValueError: Error checking existing graph
        ValueError: Error generating Cypher queries

    Returns:
        JSONResponse: A JSON response containing the results of the PDF processing as structured below:
        {
            "graph_id": str,
            "subject": str,
            "questions": List[Dict[str, str]]
        }
    """

    loop = asyncio.get_event_loop()
    request_cancel_generation = _get_cancel_generation()

    # TODO: Add periodic checks for cancellation_requested() throughout the processing flow (like between chunk processing) to allow for more responsive cancellation of long-running requests.
    @deprecated(
        "Cancellation functionality currently incompatible with batch processing. Will re-enable once we have a more robust solution in place."
    )
    def cancellation_requested() -> bool:
        """
        Check if a cancellation has been requested by comparing the current generation with the request's snapshot.

        Returns:
            bool: True if cancellation has been requested, False otherwise.
        """
        return _get_cancel_generation() > request_cancel_generation

    # Main processing logic wrapped in try-except to handle errors gracefully and ensure cleanup
    try:
        # Initialize Neo4j connection first
        uri = os.getenv("NEO4J_URI")
        username = os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")

        if not all([uri, username, password]):
            raise ValueError("Missing Neo4j credentials in environment variables")

        neo4j_handler = Neo4jHandler(uri, username, password)
        logger.info("Neo4j connection initialized")

        # Initialize global schema
        global_schema = {"nodes": set(), "relationships": set()}

        # If updating existing graph, verify it exists and get its schema
        if graph_id:
            logger.info(f"Using existing graph_id: {graph_id}")
            try:
                with neo4j_handler.driver.session() as session:
                    record = session.run(
                        """
                        MATCH (n) 
                        WHERE n.graphId = $graph_id 
                        RETURN count(n) as node_count
                    """,
                        {"graph_id": graph_id},
                    ).single()

                    if not record or record["node_count"] == 0:
                        raise ValueError(f"Graph with ID {graph_id} not found")
                    logger.info(
                        f"Found existing graph with {record['node_count']} nodes"
                    )

                    # Get existing schema
                    schema_record = session.run(
                        """
                        MATCH (n)
                        WHERE n.graphId = $graph_id
                        WITH DISTINCT labels(n) as nodeLabels
                        UNWIND nodeLabels as label
                        WITH COLLECT(DISTINCT label) as allLabels
                        MATCH (a)-[r]->(b)
                        WHERE a.graphId = $graph_id AND b.graphId = $graph_id
                        WITH allLabels, COLLECT(DISTINCT type(r)) as relTypes
                        RETURN allLabels, relTypes
                    """,
                        {"graph_id": graph_id},
                    ).single()

                    if schema_record:
                        global_schema["nodes"].update(schema_record["allLabels"])
                        global_schema["relationships"].update(schema_record["relTypes"])
                        logger.info(f"Retrieved existing schema: {global_schema}")
                        # TODO: This schema is no longer being used in the prompt since we switched to structured JSON output, but we can enhance the prompt later by providing a summary of the existing schema to help the model generate compatible updates.
            except Exception as e:
                logger.error(f"Error checking existing graph: {str(e)}")
                raise ValueError(f"Error checking existing graph: {str(e)}")
        else:
            # Generate a new graph ID
            graph_id = str(uuid.uuid4())
            logger.info(f"Generated new graph_id: {graph_id}")

        # Handle subject classification and storage (after graph_id is determined)
        valid_subjects = ["math", "science", "english", "history", "default"]

        if subject:
            # Normalize subject to lowercase
            subject = subject.lower()
            # Validate subject
            if subject not in valid_subjects:
                subject = None
                logger.warning(f"Invalid subject '{subject}', will classify from text")

        # Process PDF to extract text for Cypher query generation
        try:
            # Temporarily save uploaded file for processing/extraction
            UPLOAD_DIR = "uploads"
            os.makedirs(UPLOAD_DIR, exist_ok=True)  # Ensure uploads directory exists
            file_path = os.path.join(UPLOAD_DIR, file.filename)

            logger.info(f"Saving file to: {file_path}")
            await file.seek(0)  # Ensure we're at the start of the file
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            logger.info("File saved successfully")

            parser = PDFParser(file_path)
            # Run blocking PDF parsing in a thread to avoid blocking the async event loop.
            pdf_content = await loop.run_in_executor(None, parser.extract_content)
            text_content = '\n\n'.join(pdf_content['text'])
            extracted_images = pdf_content.get('images', [])
            page_texts = {i + 1: t for i, t in enumerate(pdf_content['text'])}
            logger.info(
                f"PDF parsed successfully: {len(pdf_content['text'])} page(s), "
                f"{len(extracted_images)} image(s)"
            )
        except Exception as e:
            logger.error(f"Error parsing PDF: {str(e)}")
            raise ValueError(f"Error parsing PDF: {str(e)}")
        finally:
            # Remove uploaded file after processing
            try:
                if file_path and os.path.exists(file_path):
                    os.remove(file_path)
                    logger.info("Uploaded file removed successfully")
            except Exception as cleanup_error:
                logger.warning(f"Error during file cleanup: {str(cleanup_error)}")

        # If subject not provided, classify from text
        if not subject:
            logger.info("Classifying subject from text content")
            subject = await loop.run_in_executor(
                None, classify_document_subject, text_content
            )

        # Store subject metadata if we have a subject
        if subject:
            try:
                await loop.run_in_executor(
                    None, store_graph_metadata, graph_id, subject
                )
                logger.info(f"Stored subject metadata: {subject} for graph {graph_id}")
            except Exception as e:
                logger.warning(f"Could not store subject metadata: {str(e)}")

        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=150
        )
        chunks = text_splitter.split_text(text_content)
        total_chunks = len(chunks)
        logger.info(f"Split text into {len(chunks)} chunks")

        # Extract center name from first chunk so all chunks can MERGE the same center Topic
        center_name = None
        if chunks:
            center_name = extract_center_name_from_chunk(chunks[0])
            if center_name:
                logger.info(f"Center name from first chunk: {center_name}")

        # Process chunks in batches
        CHUNKS_PER_BATCH = 1
        processed_chunks = 0
        failed_chunks = []  # TODO: Implement error handling in chat_generate_json to populate this list with any chunks that fail processing

        images_processed = 0
        failed_images = []

        # Build batches
        logger.info(f"Building batches with up to {CHUNKS_PER_BATCH} chunks each")
        batches = [
            chunks[i : i + CHUNKS_PER_BATCH]
            for i in range(0, len(chunks), CHUNKS_PER_BATCH)
        ]

        # Run parallel JSON extractions
        logger.info(
            f"Processing {len(batches)} batches with up to {CHUNKS_PER_BATCH} chunks each"
        )
        tasks = [
            chat_generate_json(batch, global_schema, graph_id, subject, num)
            for num, batch in enumerate(batches)
        ]
        batch_results = await asyncio.gather(*tasks)
        logger.info("Completed processing all batches")

        #  Flatten and merge results
        logger.info(
            "Extracting and merging nodes and relationships from batch json results"
        )
        all_nodes = []
        all_rels = []
        for res in batch_results:
            all_nodes.extend(res.get("nodes", []))
            all_rels.extend(res.get("relationships", []))

        # TODO: LLM output sanitization and validation to ensure we don't send malformed data to Neo4j that could cause crashes. This could include checks for required fields, data types, and value ranges in the generated nodes and relationships, as well as checking for duplicate node generation.

        processed_chunks = len(chunks) - len(failed_chunks)

        # --- Pass 2: Image processing ---
        if extracted_images:
            logger.info(f"Starting image processing pass: {len(extracted_images)} image(s)")
            image_tasks = [
                chat_generate_json_for_image(
                    image=img,
                    context_text=page_texts.get(img["page"], ""),
                    graph_id=graph_id,
                    subject=subject,
                    center_name=center_name,
                )
                for img in extracted_images
            ]
            image_results = await asyncio.gather(*image_tasks, return_exceptions=True)
            for img, res in zip(extracted_images, image_results):
                if isinstance(res, asyncio.CancelledError):
                    raise res
                if isinstance(res, Exception):
                    logger.error("Image processing failed on page %s", img['page'],
                                 exc_info=(type(res), res, res.__traceback__))
                    failed_images.append({"page": img['page'], "error": f"Could not process image on page {img['page']}."})
                    continue
                img_nodes = res.get("nodes", [])
                img_rels = res.get("relationships", [])
                if img_nodes or img_rels:
                    all_nodes.extend(img_nodes)
                    all_rels.extend(img_rels)
                    images_processed += 1
                    logger.info(
                        f"Processed image on page {img['page']} "
                        f"({img['width']}x{img['height']}px): "
                        f"{len(img_nodes)} nodes, {len(img_rels)} relationships"
                    )
                else:
                    logger.info(f"No educational content in image on page {img['page']}")
        else:
            logger.info("No images found in PDF, skipping image processing pass")

        # Single bulk write/upsert to Neo4j (after both text and image results)
        logger.info(
            f"Upserting {len(all_nodes)} nodes and {len(all_rels)} relationships into Neo4j"
        )
        neo4j_handler.bulk_upsert_graph(all_nodes, all_rels, graph_id)
        logger.info(
            f"Bulk upsert completed for graph {graph_id}. "
            f"Processed chunks: {processed_chunks}, Failed chunks: {len(failed_chunks)}, "
            f"Images processed: {images_processed}, Failed images: {len(failed_images)}"
        )

        # Post-process once after all chunks:
        # 1) merge duplicate named nodes regardless of label
        # 2) enforce one center and connect orphans
        try:
            merged_groups = ensure_unique_named_nodes(graph_id, neo4j_handler)
            logger.info(
                f"Merged {merged_groups} duplicate-name groups for graph {graph_id}"
            )

            ensure_center_based_structure(graph_id, neo4j_handler)
            logger.info(f"Ensured center-based structure for graph {graph_id}")

            # Lightweight verification (single query, no retry) to reduce overhead
            with neo4j_handler.driver.session() as session:
                verify_row = session.run(
                    """
                    CALL {
                        MATCH (c:Topic)
                        WHERE c.graphId = $gid AND c.isCenter = true
                        RETURN count(c) AS centerCount
                    }
                    CALL {
                        MATCH (c:Topic)
                        WHERE c.graphId = $gid AND c.isCenter = true
                        WITH c LIMIT 1
                        MATCH (n)
                        WHERE n.graphId = $gid AND n <> c
                        OPTIONAL MATCH p = shortestPath((c)-[*..15]-(n))
                        WITH n, p WHERE p IS NULL
                        RETURN count(n) AS orphanCount
                    }
                    RETURN centerCount, orphanCount
                """,
                    {"gid": graph_id},
                ).single()
                center_count = verify_row["centerCount"] if verify_row else 0
                orphan_count = verify_row["orphanCount"] if verify_row else 0

            if center_count != 1 or orphan_count > 0:
                logger.warning(
                    f"Postprocess verification: center_count={center_count}, orphan_count={orphan_count}"
                )
        except Exception as e:
            logger.error(f"Error ensuring center-based structure: {str(e)}")

        # Clean up Neo4J
        neo4j_handler.close()
        logger.info("Cleanup completed")

        # Generate embeddings for the processed graph
        try:
            from helpers import store_node_embeddings

            logger.info(f"Generating embeddings for graph {graph_id}")
            store_node_embeddings(graph_id)
            logger.info(f"Embeddings generated successfully for graph {graph_id}")
        except Exception as embedding_error:
            logger.error(f"Error generating embeddings: {str(embedding_error)}")
            # Don't fail the whole request if embedding generation fails

        action_type = "updated" if graph_id else "created"
        response_data = {
            "status": "success",
            "message": (
                f"PDF processed successfully. Graph {action_type}. "
                f"{processed_chunks} chunks and {images_processed} image(s) processed."
            ),
            "total_chunks": total_chunks,
            "processed_chunks": processed_chunks,
            "total_images": len(extracted_images),
            "images_processed": images_processed,
            "graph_id": graph_id,
        }

        if failed_chunks or failed_images:
            response_data["failed_chunks"] = failed_chunks
            response_data["failed_images"] = failed_images
            response_data["status"] = "partial_success"

        return JSONResponse(response_data)

    except Exception as e:
        error_msg = f"Error processing PDF: {e}"
        logger.error(error_msg, exc_info=True)
        # Try to clean up the file if it exists
        try:
            if file_path and os.path.exists(file_path):
                os.remove(file_path)
        except Exception as cleanup_error:
            logger.error(f"Error during cleanup: {str(cleanup_error)}")

        # The exception text can contain internal hosts or provider details; keep it in the logs.
        return _internal_error("Failed to process the PDF.")


@app.post("/cancel-processing")
async def cancel_processing() -> JSONResponse:
    """
    /cancel-processing endpoint - allows the frontend to signal cancellation of any in-progress /process-pdf requests.

    The frontend calls this when the user cancels an upload.
    It sets a flag that the /process-pdf loop checks between chunks.

    Returns:
        JSONResponse: A JSON response indicating that the cancellation signal was sent, along with the new generation  number as structured below:
        {
            "status": "ok",
            "message": "Cancellation signal sent",
            "generation": int
        }
    """

    new_generation = _increment_cancel_generation()
    logger.info(f"Cancel-processing endpoint called (generation={new_generation})")
    return JSONResponse(
        {
            "status": "ok",
            "message": "Cancellation signal sent",
            "generation": new_generation,
        }
    )


@app.post("/generate-conversation-response")
async def generate_conversation_response(
    user_input: str = Query(
        ..., description="The user's question or prompt for the assistant."
    ),
    graph_id: str = Query(
        ..., description="The unique identifier of the graph to use for context."
    ),
    focused_concept: str | None = Query(
        None, description="Concept node the student has selected in the graph, if any."
    ),
) -> JSONResponse:
    """
    /generate-conversation-response endpoint - generates a response to a user's question using the knowledge graph as context.
    This is the main endpoint for the chat assistant functionality.

    Args:
        user_input (str): The user's question or prompt for the assistant.
        graph_id (str): The unique identifier of the graph to use for context.

    Raises:
        ValueError: Missing Neo4j credentials in environment variables
        ValueError: Graph with the specified ID not found
        Exception: Error generating conversation response

    Returns:
        JSONResponse: A JSON response containing the assistant's response to the user's input, along with the graph ID used for context, as structured below:
        {
            "status": "success",
            "message": str,
            "graph_id": str
        }
    """

    try:
        # Validate graph_id exists
        uri = os.getenv("NEO4J_URI")
        username = os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")
        if not all([uri, username, password]):
            raise ValueError("Missing Neo4j credentials in environment variables")
        neo4j_handler = Neo4jHandler(uri, username, password)
        with neo4j_handler.driver.session() as session:
            result = session.run(
                """
                MATCH (n) WHERE n.graphId = $graph_id RETURN count(n) as node_count
                """,
                {"graph_id": graph_id},
            )
            record = result.single()
            if not record or record["node_count"] == 0:
                raise ValueError(f"Graph with ID {graph_id} not found")
        neo4j_handler.close()

        # Prepare a fresh schema (not strictly needed for chat_generate_conversation_response, but for consistency)

        # Call the LLM-powered conversation response generator
        response = chat_generate_conversation_response(
            user_input, graph_id, focused_concept=focused_concept
        )
        return JSONResponse(
            {"status": "success", "message": response, "graph_id": graph_id}
        )
    except Exception as e:
        logger.error(f"Error generating conversation response: {str(e)}", exc_info=True)
        return _internal_error("Failed to generate a response.")


@app.post("/chat")
async def chat(
    user_input: str = Query(
        ..., description="The user's question or prompt for the assistant."
    ),
    graph_id: str = Query(
        ..., description="The unique identifier of the graph to use for context."
    ),
) -> JSONResponse:
    """
    /chat endpoint - an alias for /generate-conversation-response to provide a simpler URL for the frontend chat interface.
    This endpoint generates a response to a user's question using the knowledge graph as context.

    Args:
        user_input (str): The user's question or prompt for the assistant.
        graph_id (str): The unique identifier of the graph to use for context.

    Returns:
        JSONResponse: A JSON response containing the assistant's response to the user's input, along with the graph ID used for context, as structured below:
        {
            "status": "success",
            "message": str,
            "graph_id": str
        }
    """

    try:
        # Validate graph_id exists
        uri = os.getenv("NEO4J_URI")
        username = os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")
        if not all([uri, username, password]):
            raise ValueError("Missing Neo4j credentials in environment variables")
        neo4j_handler = Neo4jHandler(uri, username, password)
        with neo4j_handler.driver.session() as session:
            result = session.run(
                """
                MATCH (n) WHERE n.graphId = $graph_id RETURN count(n) as node_count
                """,
                {"graph_id": graph_id},
            )
            record = result.single()
            if not record or record["node_count"] == 0:
                raise ValueError(f"Graph with ID {graph_id} not found")
        neo4j_handler.close()

        # Call the LLM-powered conversation response generator
        response = chat_generate_conversation_response(user_input, graph_id)
        return JSONResponse(
            {"status": "success", "message": response, "graph_id": graph_id}
        )
    except Exception as e:
        logger.error(f"Error generating chat response: {str(e)}", exc_info=True)
        return _internal_error("Failed to generate a response.")


@app.get("/view-graph")
async def view_graph(
    graph_id: str = Query(
        ..., description="The unique identifier of the graph to view"
    ),
) -> JSONResponse:
    """
    /view-graph endpoint - retrieves the graph data for a given graph ID to be visualized on the frontend.

    Args:
        graph_id (str, optional): The unique identifier of the graph to retrieve for visualization.

    Raises:
        HTTPException: If the graph with the specified ID is not found or if there is an error retrieving the graph data.

    Returns:
        JSONResponse: A JSON response containing the graph data for visualization, along with the graph ID and subject metadata, as structured below:
        {
            "status": "success",
            "graph": {
                "nodes": [...],
                "relationships": [...]
            },
            "graph_id": str,
            "subject": str
        }
    """

    try:
        graph = showGraph(graph_id)
        # Get subject metadata for the graph
        from helpers import get_graph_subject

        subject = get_graph_subject(graph_id) or "default"

        return JSONResponse(
            {
                "status": "success",
                "graph": graph,
                "graph_id": graph_id,
                "subject": subject,
            }
        )
    except Exception as e:
        logger.error(f"Error viewing graph: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to load the graph.")


@app.get("/graph-subject")
async def get_graph_subject_endpoint(
    graph_id: str = Query(..., description="The unique identifier of the graph"),
) -> JSONResponse:
    """
    /graph-subject endpoint - retrieves the subject type (math, science, english, history, or default) for a given graph ID to help the frontend determine node color mappings.
    Get the subject type for a graph.

    Args:
        graph_id (str): The unique identifier of the graph to retrieve the subject for.

    Raises:
        HTTPException: If there is an error retrieving the subject for the graph.

    Returns:
        JSONResponse: A JSON response containing the subject type for the graph, along with the graph ID, as structured below:
        {
            "status": "success",
            "graph_id": str,
            "subject": str
        }
    """

    try:
        from helpers import get_graph_subject

        subject = get_graph_subject(graph_id) or "default"

        return JSONResponse(
            {"status": "success", "graph_id": graph_id, "subject": subject}
        )
    except Exception as e:
        logger.error(f"Error getting graph subject: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to get the graph subject.")


@app.get("/search-graph")
async def search_graph(
    graph_id: str = Query(
        ..., description="The unique identifier of the graph to search"
    ),
    query: str = Query(..., description="Search query string"),
) -> JSONResponse:
    """
    /search-graph endpoint - performs a keyword search on the graph's nodes and relationships to find matches for the user's query.
    This is a simple search that looks for keyword matches in node names and relationship types.

    Args:
        graph_id (str): The unique identifier of the graph to search.
        query (str): The search query string.

    Raises:
        HTTPException: If there is an error performing the search on the graph.

    Returns:
        JSONResponse: A JSON response containing the search results, including a list of matching node IDs and the count of matches, as structured below:
        {
            "status": "success",
            "query": str,
            "node_ids": List[str],
            "count": int
        }
    """

    try:
        from helpers import search_graph_nodes

        results = search_graph_nodes(graph_id, query)

        return JSONResponse(
            {
                "status": "success",
                "query": query,
                "node_ids": results,
                "count": len(results),
            }
        )
    except Exception as e:
        logger.error(f"Error searching graph: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Graph search failed.")


@app.get("/semantic-search-graph")
async def semantic_search_graph(
    graph_id: str = Query(
        ..., description="The unique identifier of the graph to search"
    ),
    query: str = Query(..., description="Search query string"),
    top_k: int = Query(10, description="Number of top results to return"),
) -> JSONResponse:
    """
    /semantic-search-graph endpoint - performs a semantic search on the graph's nodes using embeddings to find matches for the user's query based on meaning similarity rather than just keyword matching.

    Args:
        graph_id (str): The unique identifier of the graph to search.
        query (str): The search query string.
        top_k (int): The number of top results to return based on similarity scores.

    Raises:
        HTTPException: If there is an error performing the semantic search on the graph.

    Returns:
        JSONResponse: A JSON response containing the semantic search results, including a list of matching node IDs with their similarity scores and the count of matches, as structured below:
        {
            "status": "success",
            "query": str,
            "node_ids": List[str],
            "detailed_results": List[Dict[str, Any]],  # Includes node_id and similarity score
            "count": int
        }
    """

    try:
        from helpers import semantic_search_graph_nodes

        results = semantic_search_graph_nodes(graph_id, query, top_k)

        # Extract just the node IDs for frontend highlighting
        node_ids = [node_id for node_id, _ in results]

        # Include similarity scores for debugging/ranking
        detailed_results = [
            {"node_id": node_id, "similarity": similarity}
            for node_id, similarity in results
        ]

        return JSONResponse(
            {
                "status": "success",
                "query": query,
                "node_ids": node_ids,
                "detailed_results": detailed_results,
                "count": len(node_ids),
            }
        )
    except Exception as e:
        logger.error(f"Error in semantic search: {e}")
        logger.exception("Full traceback:")
        raise HTTPException(status_code=500, detail="Semantic search failed.")


@app.post("/generate-embeddings")
async def generate_embeddings_endpoint(
    graph_id: str = Query(..., description="The graph ID to generate embeddings for"),
) -> JSONResponse:
    """
    /generate-embeddings endpoint - Generates and stores embeddings for all nodes in a graph. This should be called after PDF processing or periodically to ensure that the semantic search functionality has up-to-date embeddings for the graph's nodes.

    Args:
        graph_id (str): The unique identifier of the graph to generate embeddings for.

    Raises:
        HTTPException: If there is an error generating embeddings for the graph.

    Returns:
        JSONResponse: A JSON response indicating the success of the embedding generation process, along with the graph ID as structured below:
        {
            "status": "success",
            "message": str,
        }
    """

    try:
        from helpers import store_node_embeddings

        store_node_embeddings(graph_id)

        return JSONResponse(
            {
                "status": "success",
                "message": f"Embeddings generated for graph {graph_id}",
            }
        )
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to generate embeddings.")


@app.get("/generate-questions")
async def gen_questions(
    graph_id: str = Query(
        ..., description="The unique identifier of the graph to generate questions from"
    ),
) -> JSONResponse:
    """
    /generate-questions endpoint - generates questions based on the content of the graph. This is a simple question generator that can be used for testing or as a fallback if the LangChain-based generator is not used.

    Args:
        graph_id (str, optional): The unique identifier of the graph to generate questions from.

    Raises:
        HTTPException: If there is an error generating questions from the graph.

    Returns:
        JSONResponse: A JSON response containing the generated questions, along with the graph ID, as structured below:
        {
            "status": "success",
            "questions": List[Dict[str, str]],
            "graph_id": str
        }
    """

    try:
        # Generate questions (function handles its own connection)
        questions = generate_questions(graph_id)
        return JSONResponse(
            {"status": "success", "questions": questions, "graph_id": graph_id}
        )
    except Exception as e:
        logger.error(f"Error generating questions: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to generate questions.")


@app.post("/questions/{graph_id}")
def get_questions(
    graph_id: str,
    user_id: Optional[str] = Query(
        None, description="Optional user ID to tailor questions to their progress."
    ),
    mongo_progress: Optional[Dict[str, float]] = Body(
        None, embed=True, description="MongoDB confidence scores keyed by concept ID."
    ),
    length: int = Query(
        5, enum=[5, 10, 15], description="Number of questions to generate."
    ),
    use_langchain: bool = Query(True, description="Use LangChain-backed generator."),
    question_type: Optional[str] = Query(
        None,
        description="Filter by question type: 'mcq', 'tf', 'open_ended', or None for random mix.",
    ),
    format: Optional[str] = Query(
        None,
        description="Alternative parameter name for question_type (same as question_type).",
    ),
) -> JSONResponse:
    """
        /questions/{graph_id} endpoint - generates questions based on the content of the graph, with support for user progress tailoring, question type filtering, and using either a legacy generator or a LangChain-based generator.

        Args:
            graph_id (str): The unique identifier of the graph to generate questions from.
            user_id (str, optional): An optional user ID to tailor the questions to their progress.
            length (int): The number of questions to generate (default is 5, max is 15).
            use_langchain (bool): Whether to use the LangChain-backed question generator (default is True).
            question_type (str, optional): Filter by question type: 'mcq', 'tf
    ', 'open_ended', or None for random mix.
            format (str, optional): Alternative parameter name for question_type (same as question_type).

        Raises:
            HTTPException: If there is an error generating questions from the graph.

        Returns:
            JSONResponse: A JSON response containing the generated questions, along with the graph ID, as structured below:
            {
                "status": "success",
                "questions": List[Dict[str, str]],
                "graph_id": str
            }
    """

    driver = None
    try:
        # First verify the graph exists - use same method as showGraph for consistency
        driver = get_driver()
        with driver.session() as session:
            # Use a more robust check that matches showGraph's approach
            result = session.run(
                """
                MATCH (n) 
                WHERE n.graphId = $graph_id 
                RETURN count(n) as node_count
            """,
                {"graph_id": graph_id},
            )
            record = result.single()
            if not record or record["node_count"] == 0:
                logger.error(f"Graph {graph_id} not found (0 nodes with this graphId)")
                raise HTTPException(
                    status_code=404, detail=f"Graph {graph_id} not found"
                )

            logger.info(f"Found graph {graph_id} with {record['node_count']} nodes")

        # Close the driver before generating questions (they create their own connections)
        if driver:
            driver.close()
            driver = None

        # Confidence is supplied by the Node service from MongoDB; Neo4j remains the graph source.
        progress = mongo_progress or {}
        logger.info(f"Received MongoDB progress for {len(progress)} concepts")

        # Generate questions (these functions handle their own driver connections)
        if use_langchain:
            # Support both 'question_type' and 'format' parameters (format is alias from frontend)
            question_type_value = question_type or format
            logger.info(
                f"Received question_type='{question_type}', format='{format}', combined value='{question_type_value}'"
            )

            question_type_filter = (
                question_type_value.lower().strip() if question_type_value else None
            )

            # Map common frontend values to backend values
            if question_type_filter:
                # Normalize the question type - handle all possible variations
                # Mixed/Random variations (should result in None for random mix)
                if question_type_filter in [
                    "mixed",
                    "random",
                    "all",
                    "any",
                    "none",
                    "",
                ]:
                    question_type_filter = None  # Random mix of all types
                # True/False variations
                elif question_type_filter in [
                    "true_false",
                    "truefalse",
                    "true-false",
                    "true/false",
                    "true false",
                    "tf",
                    "t/f",
                ]:
                    question_type_filter = "tf"
                # Multiple Choice variations
                elif question_type_filter in [
                    "multiple_choice",
                    "multiplechoice",
                    "multiple-choice",
                    "multiple/choice",
                    "multiple choice",
                    "mcq",
                    "mc",
                ]:
                    question_type_filter = "mcq"
                # Open-ended variations
                elif question_type_filter in [
                    "open_ended",
                    "openended",
                    "open-ended",
                    "open/ended",
                    "open ended",
                    "oe",
                ]:
                    question_type_filter = "open_ended"
                # If it's already one of the standard values, keep it
                elif question_type_filter in ["tf", "mcq", "open_ended"]:
                    pass  # Already correct
                else:
                    logger.warning(
                        f"Unknown question type '{question_type_filter}', defaulting to random mix"
                    )
                    question_type_filter = None

            if question_type_filter:
                logger.info(
                    f"Using LangChain to generate {question_type_filter} questions for graph {graph_id}"
                )
            else:
                logger.info(
                    f"Using LangChain to generate random mix of questions for graph {graph_id}"
                )
            questions = generate_langchain_questions(
                graph_id,
                progress_dict=progress,
                num_questions=length,
                question_type=question_type_filter,
            )
        else:
            logger.info(
                f"Using legacy method to generate questions for graph {graph_id}"
            )
            questions = generate_questions_with_answers(graph_id)

        if not questions:
            logger.warning(f"No questions generated for graph {graph_id}")
            return {"questions": [], "warning": "No questions could be generated"}

        logger.info(f"Successfully generated {len(questions)} questions")
        return {"questions": questions}

    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error generating questions for graph {graph_id}: {str(e)}")
        logger.exception("Full traceback:")
        raise HTTPException(
            status_code=500, detail="Failed to generate questions."
        )
    finally:
        # Only close if we still have a driver (not closed earlier)
        if driver:
            try:
                driver.close()
            except Exception as e:
                logger.warning(f"Error closing driver: {str(e)}")


@app.get("/list-graphs")
async def list_graphs() -> JSONResponse:
    """
    /list-graphs endpoint - retrieves a list of all existing graphs with their metadata (graph ID, node count, topic count, etc.) to display on the frontend dashboard.

    Returns:
        JSONResponse: A JSON response containing the list of graphs and their metadata as structured below:
    {
        "status": "success",
        "graphs": [
            {
                "graph_id": str,
                "node_count": int,
                "topic_count": int,
                "queried_at": str (timestamp)
            },
            ...
        ],
        "count": int
    }
    """

    try:
        driver = get_driver()

        with driver.session() as session:
            # Query to get all distinct graph IDs with some metadata
            result = session.run("""
                MATCH (n)
                WHERE n.graphId IS NOT NULL
                WITH DISTINCT n.graphId AS graph_id, count(n) AS node_count
                OPTIONAL MATCH (t:Topic)
                WHERE t.graphId = graph_id
                WITH graph_id, node_count, count(t) AS topic_count
                RETURN graph_id, node_count, topic_count, datetime() AS queried_at
                ORDER BY node_count DESC
            """)

            graphs = []
            for record in result:
                graphs.append(
                    {
                        "graph_id": record["graph_id"],
                        "node_count": record["node_count"],
                        "topic_count": record["topic_count"],
                        "queried_at": str(record["queried_at"]),
                    }
                )

        driver.close()

        return JSONResponse(
            {"status": "success", "graphs": graphs, "count": len(graphs)}
        )

    except Exception as e:
        logger.error(f"Error listing graphs: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to list graphs.")


@app.delete("/delete-graph")
async def delete_graph(
    graph_id: str = Query(
        ..., description="The unique identifier of the graph to delete"
    ),
) -> JSONResponse:
    """
    /delete-graph endpoint - deletes all nodes and relationships associated with a given graph ID. This allows users to remove old or unwanted graphs from the system.

    Args:
        graph_id (str): The unique identifier of the graph to delete.

    Raises:
        HTTPException: If there is an error deleting the graph.

    Returns:
        JSONResponse: A JSON response indicating the success of the deletion process, along with the graph ID and the count of deleted nodes, as structured below:
        {
            "status": "success",
            "message": str,
            "deleted_nodes": int
        }

    """

    try:
        driver = get_driver()

        with driver.session() as session:
            # Delete all nodes and relationships for the specified graph_id
            result = session.run(
                """
                MATCH (n)
                WHERE n.graphId = $graph_id
                DETACH DELETE n
                RETURN count(n) as deleted_count
            """,
                {"graph_id": graph_id},
            )

            record = result.single()
            deleted_count = record["deleted_count"] if record else 0

        driver.close()

        return JSONResponse(
            {
                "status": "success",
                "message": f"Graph {graph_id} deleted successfully",
                "deleted_nodes": deleted_count,
            }
        )

    except Exception as e:
        logger.error(f"Error deleting graph: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to delete the graph.")


class VerifyAnswerRequest(BaseModel):
    """
    Request model for the /verify-answer endpoint, which verifies a user's answer to a question and updates their confidence score for the related concept.

    Args:
        BaseModel: The base model from Pydantic used for request validation and parsing.
    """

    userId: str
    conceptId: str
    isRetry: bool
    question: str
    userAnswer: str
    correctAnswer: str


@app.post("/verify-answer")
async def verify_answer(request: VerifyAnswerRequest) -> JSONResponse:
    """
    /verify-answer endpoint - verifies a user's answer to a question and updates their confidence score for the related concept. This is used in the quiz functionality to provide feedback and track user progress.

    Args:
        request (VerifyAnswerRequest): The request body containing the user ID, concept ID, whether it's a retry, the question, the user's answer, and the correct answer.

    Raises:
        HTTPException: If there is an error verifying the answer or updating the confidence score.

    Returns:
        JSONResponse: A JSON response indicating whether the user's answer is correct, along with feedback and a follow-up question if applicable, as structured below:
        {
            "status": "success",
            "isCorrect": bool,
            "feedback": str,
            "followUpQuestion": Optional[str]
        }
    """

    try:
        # This will be implemented in the next steps
        is_correct, feedback, follow_up_question = await verify_user_answer(
            request.question, request.userAnswer, request.correctAnswer
        )

        return JSONResponse({
            "status": "success",
            "isCorrect": is_correct,
            "feedback": feedback,
            "followUpQuestion": follow_up_question
        })
    except Exception as e:
        logger.error(f"Error verifying answer: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to verify the answer.")


def require_exam_service(x_practice_exam_token: Optional[str] = Header(None)):
    """Only the authenticated Express service should access private exam keys."""
    expected = os.getenv("PRACTICE_EXAM_SERVICE_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="Practice exam service token is not configured")
    if not x_practice_exam_token or not hmac.compare_digest(x_practice_exam_token, expected):
        raise HTTPException(status_code=401, detail="Invalid practice exam service token")


@app.post("/practice-exam/generate", dependencies=[Depends(require_exam_service)])
async def generate_practice_exam_endpoint(
    graph_id: str = Form(..., min_length=1),
    practice_exam: UploadFile = File(...),
) -> JSONResponse:
    """Generate an ordered parallel exam from an existing graph and a sample PDF.

    Express authenticates the caller, resolves the owned chat graph, and persists
    the private result. No notes uploads or knowledge-graph writes occur here.
    """
    if not (practice_exam.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Sample exam must be a PDF")
    if practice_exam.size is not None and practice_exam.size > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Sample PDF must be at most 10 MB")
    try:
        content = await parse_uploaded_pdf(practice_exam, include_page_images=True)
        loop = asyncio.get_running_loop()
        graph = await loop.run_in_executor(None, showGraph, graph_id)
        if not graph.get("nodes"):
            raise HTTPException(status_code=404, detail="Study graph not found")
        result = await loop.run_in_executor(None, generate_practice_exam,
            graph, "\n\n".join(content["text"]), content.get('page_images'))
        return JSONResponse({"status": "success", **result})
    except HTTPException:
        raise
    except SandboxUnavailable as exc:
        logger.error('Practice exam sandbox is unavailable: %s', exc)
        raise HTTPException(status_code=503, detail='Practice exam execution service is unavailable')
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("Error generating practice exam")
        raise HTTPException(status_code=502, detail="Practice exam generation service failed")


@app.post("/practice-exam/grade", dependencies=[Depends(require_exam_service)])
async def grade_practice_exam_endpoint(request: GradePracticeExamRequest) -> JSONResponse:
    """Internal service: Express supplies the persisted exam key and user answers."""
    try:
        return JSONResponse(await grade_exam_service(request))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("Error grading practice exam")
        raise HTTPException(status_code=502, detail="Practice exam grading service failed")


class QuizClarifyRequest(BaseModel):
    """
    Request model for the /clarify-quiz-question endpoint.

    Args:
        BaseModel: The base model from Pydantic used for request validation and parsing.
    """

    question: str
    student_question: str
    correct_answer: str


@app.post("/clarify-quiz-question")
async def clarify_quiz_question(
    request: QuizClarifyRequest,
    x_quiz_clarify_token: Optional[str] = Header(None),
) -> JSONResponse:
    """
    /clarify-quiz-question endpoint - answers a student's clarifying question during a quiz without revealing the answer.
    Separate from /generate-conversation-response because the chat prompt answers directly and pulls in graph facts.

    Returns:
        JSONResponse: { "status": "success", "message": str }
    """

    expected_token = os.getenv("QUIZ_CLARIFY_SERVICE_TOKEN")
    if not expected_token:
        logger.error("QUIZ_CLARIFY_SERVICE_TOKEN is not configured")
        raise HTTPException(status_code=503, detail="Quiz clarification service is not configured")
    if not x_quiz_clarify_token or not secrets.compare_digest(x_quiz_clarify_token, expected_token):
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not request.student_question.strip():
        raise HTTPException(status_code=400, detail="student_question is required")
    try:
        message = await asyncio.to_thread(
            quiz_clarify_response,
            request.question,
            request.student_question,
            request.correct_answer,
        )
        return JSONResponse({"status": "success", "message": message})
    except Exception as e:
        logger.error(f"Error clarifying quiz question: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to answer the quiz question.")


@app.get("/")
async def root() -> RedirectResponse:
    """
    Root endpoint - redirects to the API documentation page for easy access.

    Returns:
        RedirectResponse: A RedirectResponse that redirects the user to the /docs page where the API documentation is available.
    """
    return RedirectResponse(url="/docs")
