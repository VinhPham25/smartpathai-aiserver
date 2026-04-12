from fastapi import FastAPI, UploadFile, HTTPException, Query, Body
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Optional
import shutil
import os
import uuid
import time
import threading
from neo4j import GraphDatabase
from pdfparser import PDFParser
from Neo4jHandler import Neo4jHandler
from helpers import (chat_generate_cypher, chat_generate_conversation_response, generate_questions, 
                  generate_questions_with_answers, generate_langchain_questions, remove_code_block_markers, 
                  showGraph, get_driver, verify_user_answer, update_confidence_score, get_user_progress,
                  extract_center_name_from_chunk, ensure_center_based_structure, ensure_unique_named_nodes)
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging
from dotenv import load_dotenv
from pydantic import BaseModel

# Load environment variables
ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(ENV_PATH)


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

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

# Ensure uploads directory exists
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Monotonic cancellation generation. Each cancel request increments this.
# Each /process-pdf request snapshots the value at start and cancels only if it changes.
_cancel_generation = 0
_cancel_lock = threading.Lock()


def _get_cancel_generation() -> int:
    with _cancel_lock:
        return _cancel_generation


def _increment_cancel_generation() -> int:
    global _cancel_generation
    with _cancel_lock:
        _cancel_generation += 1
        return _cancel_generation

import os
@app.get("/debug-key")
def debug_key():
    key = os.environ.get("OPENAI_API_KEY", "NOT FOUND")
    return {"key_prefix": key[:10] if key else "NOT FOUND"}

@app.post("/process-pdf")
def process_pdf(
    file: UploadFile,
    graph_id: str = Query(None, description="Optional graph ID to update. If not provided, a new graph will be created."),
    subject: Optional[str] = Query(None, description="Optional subject type: 'math', 'science', 'english', 'history'. If not provided, will be classified from text.")
):
    file_path = None
    request_cancel_generation = _get_cancel_generation()

    def cancellation_requested() -> bool:
        return _get_cancel_generation() > request_cancel_generation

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
        global_schema = {
            "nodes": set(),
            "relationships": set()
        }

        # If updating existing graph, verify it exists and get its schema
        if graph_id:
            logger.info(f"Using existing graph_id: {graph_id}")
            try:
                with neo4j_handler.driver.session() as session:
                    result = session.run("""
                        MATCH (n) 
                        WHERE n.graphId = $graph_id 
                        RETURN count(n) as node_count
                    """, {"graph_id": graph_id})
                    record = result.single()
                    if not record or record["node_count"] == 0:
                        raise ValueError(f"Graph with ID {graph_id} not found")
                    logger.info(f"Found existing graph with {record['node_count']} nodes")
                    
                    # Get existing schema
                    schema_result = session.run("""
                        MATCH (n)
                        WHERE n.graphId = $graph_id
                        WITH DISTINCT labels(n) as nodeLabels
                        UNWIND nodeLabels as label
                        WITH COLLECT(DISTINCT label) as allLabels
                        MATCH (a)-[r]->(b)
                        WHERE a.graphId = $graph_id AND b.graphId = $graph_id
                        WITH allLabels, COLLECT(DISTINCT type(r)) as relTypes
                        RETURN allLabels, relTypes
                    """, {"graph_id": graph_id})
                    
                    schema_record = schema_result.single()
                    if schema_record:
                        global_schema["nodes"].update(schema_record["allLabels"])
                        global_schema["relationships"].update(schema_record["relTypes"])
                        logger.info(f"Retrieved existing schema: {global_schema}")
            except Exception as e:
                logger.error(f"Error checking existing graph: {str(e)}")
                raise ValueError(f"Error checking existing graph: {str(e)}")
        else:
            # Generate a new graph ID
            graph_id = str(uuid.uuid4())
            logger.info(f"Generated new graph_id: {graph_id}")
        
        # Handle subject classification and storage (after graph_id is determined)
        from helpers import classify_document_subject, store_graph_metadata
        if subject:
            # Normalize subject to lowercase
            subject = subject.lower()
            # Validate subject
            valid_subjects = ['math', 'science', 'english', 'history', 'default']
            if subject not in valid_subjects:
                logger.warning(f"Invalid subject '{subject}', will classify from text")
                subject = None
        
        # Save uploaded file
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        logger.info(f"Saving file to: {file_path}")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info("File saved successfully")

        # Process PDF
        try:
            parser = PDFParser(file_path)
            text_content = parser.get_formatted_text()
            logger.info("PDF parsed successfully")
        except Exception as e:
            logger.error(f"Error parsing PDF: {str(e)}")
            raise ValueError(f"Error parsing PDF: {str(e)}")

        # If subject not provided, classify from text
        if not subject:
            logger.info("Classifying subject from text content")
            subject = classify_document_subject(text_content)
        
        # Store subject metadata if we have a subject
        if subject:
            try:
                store_graph_metadata(graph_id, subject)
                logger.info(f"Stored subject metadata: {subject} for graph {graph_id}")
            except Exception as e:
                logger.warning(f"Could not store subject metadata: {str(e)}")

        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        refined_chunks = text_splitter.split_text(text_content)
        logger.info(f"Split text into {len(refined_chunks)} chunks")

        # Extract center name from first chunk so all chunks can MERGE the same center Topic
        center_name = None
        if refined_chunks:
            center_name = extract_center_name_from_chunk(refined_chunks[0])
            if center_name:
                logger.info(f"Center name from first chunk: {center_name}")

        # Process chunks in batches
        batch_size = 10
        total_chunks = len(refined_chunks)
        processed_chunks = 0
        failed_chunks = []

        cancelled = False
        for i in range(0, total_chunks, batch_size):
            # Check cancellation flag before each batch
            if cancellation_requested():
                logger.info(f"Processing cancelled for graph {graph_id}")
                cancelled = True
                break

            batch = refined_chunks[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1} of {(total_chunks + batch_size - 1)//batch_size}")

            for chunk_idx, chunk in enumerate(batch, start=i):
                # Check cancellation flag before each chunk
                if cancellation_requested():
                    logger.info(f"Processing cancelled for graph {graph_id} at chunk {chunk_idx}")
                    cancelled = True
                    break

                try:
                    # Generate and execute Cypher query with graph_id and subject
                    cypher_query = chat_generate_cypher(
                        chunk,
                        global_schema,
                        graph_id,
                        subject=subject,
                        center_name=center_name,
                    )
                    if cypher_query:
                        cypher_query = remove_code_block_markers(cypher_query)
                        neo4j_handler.execute_cypher(cypher_query)
                        processed_chunks += 1
                        logger.info(f"Processed chunk {processed_chunks} successfully")
                except Exception as e:
                    error_msg = f"Error processing chunk {chunk_idx}: {str(e)}"
                    logger.error(error_msg)
                    logger.error(f"Chunk content: {chunk[:200]}...")
                    failed_chunks.append({"chunk_idx": chunk_idx, "error": str(e)})
                    continue


        # Post-process once after all chunks:
        # 1) merge duplicate named nodes regardless of label
        # 2) enforce one center and connect orphans
        try:
            merged_groups = ensure_unique_named_nodes(graph_id, neo4j_handler)
            logger.info(f"Merged {merged_groups} duplicate-name groups for graph {graph_id}")

            ensure_center_based_structure(graph_id, neo4j_handler)
            logger.info(f"Ensured center-based structure for graph {graph_id}")

            # Lightweight verification (single query, no retry) to reduce overhead
            with neo4j_handler.driver.session() as session:
                verify_row = session.run("""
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
                        WHERE n.graphId = $gid AND n <> c AND NOT (c)-[*..15]-(n)
                        RETURN count(n) AS orphanCount
                    }
                    RETURN centerCount, orphanCount
                """, {"gid": graph_id}).single()
                center_count = verify_row["centerCount"] if verify_row else 0
                orphan_count = verify_row["orphanCount"] if verify_row else 0

            if center_count != 1 or orphan_count > 0:
                logger.warning(
                    f"Postprocess verification: center_count={center_count}, orphan_count={orphan_count}"
                )
        except Exception as e:
            logger.error(f"Error ensuring center-based structure: {str(e)}")

        if cancelled:
            # Clean up and return early
            neo4j_handler.close()
            if file_path and os.path.exists(file_path):
                os.remove(file_path)
            logger.info(f"Processing cancelled — {processed_chunks} chunks were processed before cancellation")
            return JSONResponse(
                status_code=499,
                content={
                    "status": "cancelled",
                    "message": f"Processing was cancelled. {processed_chunks}/{total_chunks} chunks were processed.",
                    "graph_id": graph_id,
                    "processed_chunks": processed_chunks,
                    "total_chunks": total_chunks
                }
            )

        # Clean up
        neo4j_handler.close()
        if file_path and os.path.exists(file_path):
            os.remove(file_path)  # Remove uploaded file after processing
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
            "message": f"PDF processed successfully. Graph {action_type}. {processed_chunks} chunks processed.",
            "total_chunks": total_chunks,
            "processed_chunks": processed_chunks,
            "graph_id": graph_id
        }
        
        if failed_chunks:
            response_data["failed_chunks"] = failed_chunks
            response_data["status"] = "partial_success"
            
        return JSONResponse(response_data)

    except Exception as e:
        error_msg = f"Error processing PDF: {str(e)}"
        logger.error(error_msg)
        # Try to clean up the file if it exists
        try:
            if file_path and os.path.exists(file_path):
                os.remove(file_path)
        except Exception as cleanup_error:
            logger.error(f"Error during cleanup: {str(cleanup_error)}")
            
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "detail": error_msg,
                "type": type(e).__name__
            }
        )


@app.post("/cancel-processing")
async def cancel_processing():
    """Cancel any in-progress PDF processing.
    
    The frontend calls this when the user cancels an upload.
    It sets a flag that the /process-pdf loop checks between chunks.
    """
    new_generation = _increment_cancel_generation()
    logger.info(f"Cancel-processing endpoint called (generation={new_generation})")
    return JSONResponse({
        "status": "ok",
        "message": "Cancellation signal sent",
        "generation": new_generation
    })


@app.post("/generate-conversation-response")
async def generate_conversation_response(
    user_input: str = Query(..., description="The user's question or prompt for the assistant."),
    graph_id: str = Query(..., description="The unique identifier of the graph to use for context.")
):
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
                """, {"graph_id": graph_id}
            )
            record = result.single()
            if not record or record["node_count"] == 0:
                raise ValueError(f"Graph with ID {graph_id} not found")
        neo4j_handler.close()

        # Prepare a fresh schema (not strictly needed for chat_generate_conversation_response, but for consistency)

        # Call the LLM-powered conversation response generator
        response = chat_generate_conversation_response(user_input, graph_id)
        return JSONResponse({
            "status": "success",
            "message": response,
            "graph_id": graph_id
        })
    except Exception as e:
        logger.error(f"Error generating conversation response: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "detail": str(e),
                "type": type(e).__name__
            }
        )

@app.post("/chat")
async def chat(
    user_input: str = Query(..., description="The user's question or prompt for the assistant."),
    graph_id: str = Query(..., description="The unique identifier of the graph to use for context.")
):
    """
    Chat endpoint - alias for /generate-conversation-response
    This endpoint is provided for frontend compatibility.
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
                """, {"graph_id": graph_id}
            )
            record = result.single()
            if not record or record["node_count"] == 0:
                raise ValueError(f"Graph with ID {graph_id} not found")
        neo4j_handler.close()

        # Call the LLM-powered conversation response generator
        response = chat_generate_conversation_response(user_input, graph_id)
        return JSONResponse({
            "status": "success",
            "message": response,
            "graph_id": graph_id
        })
    except Exception as e:
        logger.error(f"Error generating chat response: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "detail": str(e),
                "type": type(e).__name__
            }
        )


@app.get("/view-graph")
async def view_graph(graph_id: str = Query(..., description="The unique identifier of the graph to view")):
    try:
        graph = showGraph(graph_id)
        # Get subject metadata for the graph
        from helpers import get_graph_subject
        subject = get_graph_subject(graph_id) or 'default'
        
        return JSONResponse({
            "status": "success",
            "graph": graph,
            "graph_id": graph_id,
            "subject": subject
        })
    except Exception as e:
        logger.error(f"Error viewing graph: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/graph-subject")
async def get_graph_subject_endpoint(graph_id: str = Query(..., description="The unique identifier of the graph")):
    """
    Get the subject type for a graph.
    Returns the subject (math, science, english, history, or default) which can be used
    by the frontend to determine node color mappings.
    """
    try:
        from helpers import get_graph_subject
        subject = get_graph_subject(graph_id) or 'default'
        
        return JSONResponse({
            "status": "success",
            "graph_id": graph_id,
            "subject": subject
        })
    except Exception as e:
        logger.error(f"Error getting graph subject: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search-graph")
async def search_graph(
    graph_id: str = Query(..., description="The unique identifier of the graph to search"),
    query: str = Query(..., description="Search query string")
):
    """
    Basic keyword search in the knowledge graph.
    Searches node names and descriptions for matching terms.
    """
    try:
        from helpers import search_graph_nodes
        
        results = search_graph_nodes(graph_id, query)
        
        return JSONResponse({
            "status": "success",
            "query": query,
            "node_ids": results,
            "count": len(results)
        })
    except Exception as e:
        logger.error(f"Error searching graph: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/semantic-search-graph")
async def semantic_search_graph(
    graph_id: str = Query(..., description="The unique identifier of the graph to search"),
    query: str = Query(..., description="Search query string"),
    top_k: int = Query(10, description="Number of top results to return")
):
    """
    Semantic search in the knowledge graph using embeddings.
    Finds nodes by meaning similarity, not just keyword matching.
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
        
        return JSONResponse({
            "status": "success",
            "query": query,
            "node_ids": node_ids,
            "detailed_results": detailed_results,
            "count": len(node_ids)
        })
    except Exception as e:
        logger.error(f"Error in semantic search: {e}")
        logger.exception("Full traceback:")
        raise HTTPException(status_code=500, detail=f"Semantic search failed: {str(e)}")


@app.post("/generate-embeddings")
async def generate_embeddings_endpoint(
    graph_id: str = Query(..., description="The graph ID to generate embeddings for")
):
    """
    Generate and store embeddings for all nodes in a graph.
    This should be called after PDF processing or periodically.
    """
    try:
        from helpers import store_node_embeddings
        
        store_node_embeddings(graph_id)
        
        return JSONResponse({
            "status": "success",
            "message": f"Embeddings generated for graph {graph_id}"
        })
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/generate-questions")
async def get_questions(graph_id: str = Query(..., description="The unique identifier of the graph to generate questions from")):
    try:
        # Generate questions (function handles its own connection)
        questions = generate_questions(graph_id)
        return JSONResponse({
            "status": "success",
            "questions": questions,
            "graph_id": graph_id
        })
    except Exception as e:
        logger.error(f"Error generating questions: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/questions/{graph_id}")
def get_questions(
    graph_id: str,
    user_id: Optional[str] = Query(None, description="Optional user ID to tailor questions to their progress."),
    length: int = Query(5, enum=[5, 10, 15], description="Number of questions to generate."),
    use_langchain: bool = Query(True, description="Use LangChain-backed generator."),
    question_type: Optional[str] = Query(None, description="Filter by question type: 'mcq', 'tf', 'open_ended', or None for random mix."),
    format: Optional[str] = Query(None, description="Alternative parameter name for question_type (same as question_type)."),
):
    """Get all questions with answers for a given graph"""
    driver = None
    try:
        # First verify the graph exists - use same method as showGraph for consistency
        driver = get_driver()
        with driver.session() as session:
            # Use a more robust check that matches showGraph's approach
            result = session.run("""
                MATCH (n) 
                WHERE n.graphId = $graph_id 
                RETURN count(n) as node_count
            """, {"graph_id": graph_id})
            record = result.single()
            if not record or record["node_count"] == 0:
                logger.error(f"Graph {graph_id} not found (0 nodes with this graphId)")
                raise HTTPException(status_code=404, detail=f"Graph {graph_id} not found")

            logger.info(f"Found graph {graph_id} with {record['node_count']} nodes")

        # Close the driver before generating questions (they create their own connections)
        if driver:
            driver.close()
            driver = None

        # Fetch user progress if user_id is provided (this creates its own driver)
        progress = {}
        if user_id:
            logger.info(f"Fetching progress for user {user_id}")
            progress = get_user_progress(user_id, graph_id)

        # Generate questions (these functions handle their own driver connections)
        if use_langchain:
            # Support both 'question_type' and 'format' parameters (format is alias from frontend)
            question_type_value = question_type or format
            logger.info(f"Received question_type='{question_type}', format='{format}', combined value='{question_type_value}'")
            
            question_type_filter = question_type_value.lower().strip() if question_type_value else None
            
            # Map common frontend values to backend values
            if question_type_filter:
                # Normalize the question type - handle all possible variations
                # Mixed/Random variations (should result in None for random mix)
                if question_type_filter in ["mixed", "random", "all", "any", "none", ""]:
                    question_type_filter = None  # Random mix of all types
                # True/False variations
                elif question_type_filter in ["true_false", "truefalse", "true-false", "true/false", "true false", "tf", "t/f"]:
                    question_type_filter = "tf"
                # Multiple Choice variations
                elif question_type_filter in ["multiple_choice", "multiplechoice", "multiple-choice", "multiple/choice", "multiple choice", "mcq", "mc"]:
                    question_type_filter = "mcq"
                # Open-ended variations
                elif question_type_filter in ["open_ended", "openended", "open-ended", "open/ended", "open ended", "oe"]:
                    question_type_filter = "open_ended"
                # If it's already one of the standard values, keep it
                elif question_type_filter in ["tf", "mcq", "open_ended"]:
                    pass  # Already correct
                else:
                    logger.warning(f"Unknown question type '{question_type_filter}', defaulting to random mix")
                    question_type_filter = None
            
            if question_type_filter:
                logger.info(f"Using LangChain to generate {question_type_filter} questions for graph {graph_id}")
            else:
                logger.info(f"Using LangChain to generate random mix of questions for graph {graph_id}")
            questions = generate_langchain_questions(graph_id, progress_dict=progress, num_questions=length, question_type=question_type_filter)
        else:
            logger.info(f"Using legacy method to generate questions for graph {graph_id}")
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
        raise HTTPException(status_code=500, detail=f"Failed to generate questions: {str(e)}")
    finally:
        # Only close if we still have a driver (not closed earlier)
        if driver:
            try:
                driver.close()
            except Exception as e:
                logger.warning(f"Error closing driver: {str(e)}")

@app.get("/list-graphs")
async def list_graphs():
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
                graphs.append({
                    "graph_id": record["graph_id"],
                    "node_count": record["node_count"],
                    "topic_count": record["topic_count"],
                    "queried_at": str(record["queried_at"])
                })
                
        driver.close()
        
        return JSONResponse({
            "status": "success",
            "graphs": graphs,
            "count": len(graphs)
        })
        
    except Exception as e:
        logger.error(f"Error listing graphs: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/delete-graph")
async def delete_graph(graph_id: str = Query(..., description="The unique identifier of the graph to delete")):
    try:
        driver = get_driver()
        
        with driver.session() as session:
            # Delete all nodes and relationships for the specified graph_id
            result = session.run("""
                MATCH (n)
                WHERE n.graphId = $graph_id
                DETACH DELETE n
                RETURN count(n) as deleted_count
            """, {"graph_id": graph_id})
            
            record = result.single()
            deleted_count = record["deleted_count"] if record else 0
                
        driver.close()
        
        return JSONResponse({
            "status": "success",
            "message": f"Graph {graph_id} deleted successfully",
            "deleted_nodes": deleted_count
        })
        
    except Exception as e:
        logger.error(f"Error deleting graph: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class VerifyAnswerRequest(BaseModel):
    userId: str
    conceptId: str
    isRetry: bool
    question: str
    userAnswer: str
    correctAnswer: str

@app.post("/verify-answer")
async def verify_answer(request: VerifyAnswerRequest):
    try:
        # This will be implemented in the next steps
        is_correct, feedback, follow_up_question = await verify_user_answer(
            request.question, request.userAnswer, request.correctAnswer
        )

        # Update confidence score
        await update_confidence_score(request.userId, request.conceptId, is_correct, request.isRetry)

        return JSONResponse({
            "status": "success",
            "isCorrect": is_correct,
            "feedback": feedback,
            "followUpQuestion": follow_up_question
        })
    except Exception as e:
        logger.error(f"Error verifying answer: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return RedirectResponse(url="/docs")
