from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os

from neo4j import GraphDatabase
from pdfparser import PDFParser
from Neo4jHandler import Neo4jHandler
from helpers import chat_generate_cypher, generate_questions, generate_questions_with_answers, remove_code_block_markers, showGraph
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging
from dotenv import load_dotenv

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
async def process_pdf(file: UploadFile):
    try:
        # Save uploaded file
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Initialize global schema
        global_schema = {
            "nodes": set(),
            "relationships": set()
        }

        # Initialize Neo4j connection
        uri = os.getenv("NEO4J_URI")
        username = os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")
        
        if not all([uri, username, password]):
            raise HTTPException(status_code=500, detail="Missing Neo4j credentials in environment variables")
            
        neo4j_handler = Neo4jHandler(uri, username, password)

        # Process PDF
        parser = PDFParser(file_path)
        text_content = parser.get_formatted_text()

        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        refined_chunks = text_splitter.split_text(text_content)

        # Process chunks in batches
        batch_size = 10
        total_chunks = len(refined_chunks)
        processed_chunks = 0

        for i in range(0, total_chunks, batch_size):
            batch = refined_chunks[i:i + batch_size]
            
            for chunk in batch:
                # Generate and execute Cypher query
                cypher_query = chat_generate_cypher(chunk, global_schema)
                if cypher_query:
                    cypher_query = remove_code_block_markers(cypher_query)
                    try:
                        neo4j_handler.execute_cypher(cypher_query)
                        processed_chunks += 1
                    except Exception as e:
                        logger.error(f"Error executing Cypher query: {e}")

        # Clean up
        neo4j_handler.close()
        os.remove(file_path)  # Remove uploaded file after processing

        return JSONResponse({
            "status": "success",
            "message": f"PDF processed successfully. {processed_chunks} chunks processed.",
            "total_chunks": total_chunks,
            "processed_chunks": processed_chunks
        })

    except Exception as e:
        logger.error(f"Error processing PDF: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/view-graph")
async def view_graph():
    try:
        graph = showGraph()
        return JSONResponse({
            "status": "success",
            "graph": graph
        })
    except Exception as e:
        logger.error(f"Error viewing graph: {e}")
        raise HTTPException(status_code=500, detail=str(e)) 

@app.get("/generate-questions")
async def get_questions():
    try:
        # Initialize Neo4j connection
        uri = os.getenv("NEO4J_URI")
        username = os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")
        if not all([uri, username, password]):
            raise HTTPException(status_code=500, detail="Missing Neo4j credentials in environment variables")
        driver = GraphDatabase.driver(uri, auth=(username, password))
        # Generate questions
        questions = generate_questions()
        # Close the driver
        driver.close()
        return JSONResponse({
            "status": "success",
            "questions": questions
        })
    except Exception as e:
        logger.error(f"Error generating questions: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/generate-questions-with-answers")
async def get_questions_with_answers():
    try:
        # Initialize Neo4j connection
        uri = os.getenv("NEO4J_URI")
        username = os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")
        
        if not all([uri, username, password]):
            raise HTTPException(status_code=500, detail="Missing Neo4j credentials in environment variables")
        
        # Initialize Neo4jHandler
        neo4j_handler = Neo4jHandler(uri, username, password)

        # Generate questions with answers
        logger.info("Generating questions with answers...")
        qa_pairs = generate_questions_with_answers()
        logger.info(f"Questions with answers generated: {qa_pairs}")

        # Format the response
        formatted_qa = [{"question": q, "answer": a} for q, a in qa_pairs]

        # Clear the graph after generating questions
        logger.info("Clearing the Neo4j graph...")
        neo4j_handler.clear_graph()

        # Close Neo4j connection
        neo4j_handler.close()

        return JSONResponse({
            "status": "success",
            "qa_pairs": formatted_qa
        })

    except Exception as e:
        logger.error(f"Error generating questions with answers: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    

@app.get("/")
async def root():
    return RedirectResponse(url="/docs")