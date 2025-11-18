from fastapi import FastAPI, UploadFile, HTTPException, Query, Body
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Optional, Literal
import shutil
import os
import uuid
import time
from neo4j import GraphDatabase
from pdfparser import PDFParser
from Neo4jHandler import Neo4jHandler
from helpers import (chat_generate_cypher, classify_document_subject, chat_generate_conversation_response, generate_questions, 
                  generate_questions_with_answers, generate_langchain_questions, remove_code_block_markers, 
                  showGraph, get_driver, verify_user_answer, update_confidence_score, get_user_progress, store_graph_metadata, get_graph_subject,
                  get_user_profile_data)
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging
from dotenv import load_dotenv
from pydantic import BaseModel

# Load environment variables
load_dotenv(".env")


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Ensure uploads directory exists
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/process-pdf")
async def process_pdf(
    file: UploadFile,
    graph_id: str = Query(None, description="Optional graph ID to update. If not provided, a new graph will be created.")
):
    file_path = None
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

        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        refined_chunks = text_splitter.split_text(text_content)
        logger.info(f"Split text into {len(refined_chunks)} chunks")

        try:
            subject = classify_document_subject(refined_chunks, max_chunks=3)
            logger.info(f"Document classified as subject: {subject}")
        except Exception as e:
            logger.error(f"Error classifying subject: {str(e)}")
            subject = "other"
            logger.info("Falling back to 'other' subject")

        store_graph_metadata(graph_id, subject)

        # Process chunks in batches
        batch_size = 10
        total_chunks = len(refined_chunks)
        processed_chunks = 0
        failed_chunks = []

        for i in range(0, total_chunks, batch_size):
            batch = refined_chunks[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1} of {(total_chunks + batch_size - 1)//batch_size}")

            for chunk_idx, chunk in enumerate(batch, start=i):
                try:
                    cypher_query = chat_generate_cypher(chunk, global_schema, graph_id, subject)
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

        # Clean up
        neo4j_handler.close()
        if file_path and os.path.exists(file_path):
            os.remove(file_path)  # Remove uploaded file after processing
        logger.info("Cleanup completed")

        action_type = "updated" if graph_id else "created"
        response_data = {
            "status": "success",
            "message": f"PDF processed successfully. Graph {action_type}. {processed_chunks} chunks processed.",
            "total_chunks": total_chunks,
            "processed_chunks": processed_chunks,
            "graph_id": graph_id,
            "subject": subject  # Include subject in response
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


@app.get("/view-graph")
async def view_graph(graph_id: str = Query(..., description="The unique identifier of the graph to view")):
    requested_graph_id = None
    try:
        # Validate graph_id is provided and not empty
        if not graph_id or not graph_id.strip():
            logger.error("view-graph called with empty or missing graph_id")
            raise HTTPException(status_code=400, detail="graph_id is required and cannot be empty")
        
        requested_graph_id = graph_id.strip()
        logger.info(f"Viewing graph with graph_id: {requested_graph_id}")
        
        # Verify graph exists before retrieving
        driver = get_driver()
        try:
            with driver.session() as session:
                result = session.run("""
                    MATCH (n) 
                    WHERE n.graphId = $graph_id 
                    RETURN count(n) as node_count
                """, {"graph_id": requested_graph_id})
                record = result.single()
                if not record or record["node_count"] == 0:
                    logger.warning(f"Graph with ID {requested_graph_id} not found (0 nodes)")
                    raise HTTPException(status_code=404, detail=f"Graph with ID {requested_graph_id} not found")
                logger.info(f"Graph {requested_graph_id} exists with {record['node_count']} nodes")
        finally:
            driver.close()
        
        # Retrieve the graph data
        graph = showGraph(requested_graph_id)
        subject = get_graph_subject(requested_graph_id)
        
        # Validate that all nodes have labels - this should never happen but double-check
        nodes_without_labels = []
        for node in graph.get('nodes', []):
            if not node.get('labels') or len(node.get('labels', [])) == 0:
                nodes_without_labels.append(node.get('id', 'unknown'))
                # Force a label if somehow we still have empty labels
                node['labels'] = ['Unknown']
                logger.error(f"CRITICAL: Node {node.get('id')} in response has no labels! Forcing 'Unknown' label.")
        
        if nodes_without_labels:
            logger.error(f"Found {len(nodes_without_labels)} nodes without labels in response: {nodes_without_labels}")
        
        # Log what we're returning
        logger.info(f"Returning graph for graph_id: {requested_graph_id} with {len(graph.get('nodes', []))} nodes and {len(graph.get('relationships', []))} relationships")
        
        return JSONResponse({
            "status": "success",
            "graph": graph,
            "graph_id": requested_graph_id,  # Always include graph_id in response for verification
            "subject": subject,
            "node_count": len(graph.get('nodes', [])),
            "relationship_count": len(graph.get('relationships', []))
        })
    except HTTPException:
        raise
    except Exception as e:
        graph_id_str = requested_graph_id if requested_graph_id else "unknown"
        logger.error(f"Error viewing graph for graph_id {graph_id_str}: {e}")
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
            logger.info(f"Using LangChain to generate questions for graph {graph_id}")
            questions = generate_langchain_questions(graph_id, progress_dict=progress, length=length)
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
    graphId: str  # required now to ensure progress is linked to a graph

@app.post("/verify-answer")
async def verify_answer(request: VerifyAnswerRequest):
    try:
        is_correct, feedback, follow_up_question = await verify_user_answer(
            request.question, request.userAnswer, request.correctAnswer
        )

        # Validate graphId present and update confidence score with graph context
        if not request.graphId:
            raise HTTPException(status_code=400, detail="graphId is required in verify-answer payload")

        await update_confidence_score(
            request.userId,
            request.conceptId,
            is_correct,
            request.isRetry,
            request.graphId
        )

        return JSONResponse({
            "status": "success",
            "isCorrect": is_correct,
            "feedback": feedback,
            "followUpQuestion": follow_up_question
        })
    except Exception as e:
        logger.error(f"Error verifying answer: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/fix-nodes-without-labels")
async def fix_nodes_without_labels(graph_id: str = Query(..., description="The unique identifier of the graph to fix")):
    """
    Fix all nodes in a graph that don't have labels by inferring and adding appropriate labels.
    """
    try:
        if not graph_id or not graph_id.strip():
            raise HTTPException(status_code=400, detail="graph_id is required and cannot be empty")
        
        graph_id = graph_id.strip()
        logger.info(f"Fixing nodes without labels for graph_id: {graph_id}")
        
        driver = get_driver()
        fixed_count = 0
        failed_count = 0
        
        try:
            with driver.session() as session:
                # Find all nodes without labels
                result = session.run("""
                    MATCH (n)
                    WHERE n.graphId = $graph_id AND size(labels(n)) = 0
                    RETURN elementId(n) as elementId, n
                """, {"graph_id": graph_id})
                
                nodes_to_fix = []
                for record in result:
                    nodes_to_fix.append({
                        'element_id': record['elementId'],
                        'node': record['n'],
                        'props': dict(record['n'])
                    })
                
                logger.info(f"Found {len(nodes_to_fix)} nodes without labels")
                
                for node_info in nodes_to_fix:
                    element_id = node_info['element_id']
                    node_props = node_info['props']
                    inferred_label = None
                    
                    # Infer label using same logic as showGraph
                    if 'topicID' in node_props:
                        inferred_label = 'Topic'
                    elif 'name' in node_props:
                        # Check relationships
                        rel_check = session.run("""
                            MATCH (n)
                            WHERE elementId(n) = $element_id
                            OPTIONAL MATCH (n)-[r]->(other)
                            WHERE other.graphId = $graph_id
                            WITH collect(DISTINCT type(r)) as out_rel_types
                            OPTIONAL MATCH (other)-[r2]->(n)
                            WHERE other.graphId = $graph_id
                            WITH out_rel_types, collect(DISTINCT type(r2)) as in_rel_types
                            RETURN out_rel_types, in_rel_types
                        """, {"element_id": element_id, "graph_id": graph_id})
                        
                        rel_record = rel_check.single()
                        out_rels = rel_record["out_rel_types"] if rel_record else []
                        in_rels = rel_record["in_rel_types"] if rel_record else []
                        all_rels = out_rels + in_rels
                        
                        if 'HAS_DEFINITION' in all_rels or 'HAS_EXAMPLE' in all_rels or 'HAS_SUBTOPIC' in all_rels:
                            inferred_label = 'Topic'
                        else:
                            inferred_label = 'Topic'  # Default
                    elif 'text' in node_props:
                        # Check incoming relationships
                        rel_check = session.run("""
                            MATCH (n)
                            WHERE elementId(n) = $element_id
                            OPTIONAL MATCH (other)-[r]->(n)
                            WHERE other.graphId = $graph_id
                            RETURN collect(DISTINCT type(r)) as in_rel_types
                        """, {"element_id": element_id, "graph_id": graph_id})
                        
                        rel_record = rel_check.single()
                        in_rels = rel_record["in_rel_types"] if rel_record else []
                        
                        if 'HAS_DEFINITION' in in_rels:
                            inferred_label = 'Definition'
                        elif 'HAS_EXAMPLE' in in_rels:
                            inferred_label = 'Example'
                        elif 'SOURCED_FROM' in in_rels:
                            inferred_label = 'Source'
                        elif 'APPLICATION_OF' in in_rels:
                            inferred_label = 'Application'
                        else:
                            inferred_label = 'Definition'
                    else:
                        inferred_label = 'Unknown'
                    
                    if inferred_label and inferred_label != 'Unknown':
                        try:
                            safe_label = ''.join(c for c in inferred_label if c.isalnum() or c == '_')
                            fix_query = f"""
                                MATCH (n)
                                WHERE elementId(n) = $element_id AND n.graphId = $graph_id
                                SET n:{safe_label}
                                RETURN n
                            """
                            fix_result = session.run(fix_query, {"element_id": element_id, "graph_id": graph_id})
                            
                            if fix_result.single():
                                fixed_count += 1
                                logger.info(f"Fixed node {element_id} with label '{safe_label}'")
                            else:
                                failed_count += 1
                                logger.warning(f"Could not fix node {element_id}")
                        except Exception as e:
                            failed_count += 1
                            logger.error(f"Error fixing node {element_id}: {str(e)}")
                    else:
                        failed_count += 1
                        logger.warning(f"Could not infer label for node {element_id}")
        
        finally:
            driver.close()
        
        return JSONResponse({
            "status": "success",
            "message": f"Fixed {fixed_count} nodes, {failed_count} failed",
            "fixed_count": fixed_count,
            "failed_count": failed_count,
            "graph_id": graph_id
        })
        
    except Exception as e:
        logger.error(f"Error fixing nodes without labels: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return RedirectResponse(url="/docs")

@app.get("/user/{user_id}/profile")
async def get_user_profile(
    user_id: str,
    graph_id: str = Query(..., description="The unique identifier of the graph for which to fetch progress.")
):
    """
    Retrieves a user's profile, including their progress on all topics
    and a list of topics recommended for review.
    """
    try:
        profile_data = await get_user_profile_data(user_id, graph_id)
        return JSONResponse(status_code=200, content=profile_data)
    except Exception as e:
        logger.error(f"Error fetching user profile for {user_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))