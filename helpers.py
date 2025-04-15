import random
from langchain_core.runnables import  RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import StrOutputParser
from langchain_community.graphs import Neo4jGraph
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.chat_models import ChatOllama
from langchain_experimental.graph_transformers import LLMGraphTransformer
from neo4j import GraphDatabase
from yfiles_jupyter_graphs import GraphWidget
from langchain_community.vectorstores import Neo4jVector
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores.neo4j_vector import remove_lucene_chars
from langchain_ollama import OllamaEmbeddings
import os
from langchain_experimental.llms.ollama_functions import OllamaFunctions
from neo4j import  Driver
from dotenv import load_dotenv
from pdfparser import PDFParser
import os
import openai
load_dotenv(".env")
import pdfplumber
import pandas as pd
from PIL import Image
import pytesseract
import io
import numpy as np
from typing import Dict, List, Union, Tuple
import logging
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from Neo4jHandler import Neo4jHandler
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
def update_schema(cypher_query, global_schema):
    """ Extracts node labels and relationship types from a Cypher query to update the schema. """
    # Extract node labels
    node_labels = {label.strip(":()") for label in cypher_query.split() if label.startswith(":")}
    global_schema["nodes"].update(node_labels)

    # Extract relationships
    rel_types = {rel.strip("[]") for rel in cypher_query.split() if rel.startswith("[") and ":" in rel}
    global_schema["relationships"].update(rel_types)

def get_schema_summary(global_schema):
    """ Generates a summary of the discovered schema to provide to GPT. """
    nodes = ", ".join(global_schema["nodes"]) if global_schema["nodes"] else "None"
    relationships = ", ".join(global_schema["relationships"]) if global_schema["relationships"] else "None"

    return f"""
    Current known schema:
    - Nodes: {nodes}
    - Relationships: {relationships}
    """

def chat_generate_cypher(text, global_schema, graph_id):
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables")
        
    openai.api_key = api_key
    schema_summary = get_schema_summary(global_schema)

    prompt = f"""
    You are a helpful assistant. Generate a valid Cypher query for a Neo4j database
    from the following academic textbook text. Extract key topics from the academic
    textbook text and structure them as follows:
      - A Topic node for primary subjects that appear as independent concepts.
      - A Definition node containing key explanations, directly linked to the relevant topic.
      - An Example node illustrating the concept.
      - When applicable, Subtopic nodes only if the concept is explicitly a subset (ex. method) of a main topic

    Use these standardized property names for each node type:
      - For Topic and Subtopic nodes: use 'name' property for the concept name
      - For Definition nodes: use 'text' property for the explanation text
      - For Example nodes: use 'text' property for the example text

    Connect them using the below when applicable:
      - HAS_DEFINITION should link the main topic or subtopics to their definitions.
      - HAS_SUBTOPIC should link the main topic to any relevant subtopics.
      - HAS_EXAMPLE should link main topic or subtopics to their relevant examples.
    
    IMPORTANT: Add a property 'graphId: "{graph_id}"' to EVERY node and relationship you create.
    This is critical for separating different graphs in the database.

    Output only the raw Cypher query and make sure to have the metadata in each node
    based on the given text as flat text properties. Do not create duplicate nodes—if a concept already exists as a Topic,
    do not create it again as a Subtopic.

    Previous generated cypher queries:
    {schema_summary}

    Note: Do not include any explanations or apologies in your responses. Also do
    not duplicate any existing nodes.

    Text: {text}
    """

    try:
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        )

        cypher_query = response.choices[0].message.content.strip()
        update_schema(cypher_query, global_schema)
        return cypher_query

    except Exception as e:
        logger.error(f"Error generating Cypher query: {str(e)}")
        raise  # Re-raise the exception to handle it in the API

def remove_code_block_markers(text, language='cypher'):
    lines = text.strip().split('\n')
    if lines and lines[0].startswith(f'```{language}'):
        lines = lines[1:]
    else:
        logging.warning("The input does not start with the expected code block marker.")
    if lines and lines[-1].strip() == '```':
        lines = lines[:-1]
    else:
        logging.warning("The input does not end with the expected code block marker.")
    cleaned_text = '\n'.join(lines)
    return cleaned_text

def showGraph(graph_id):
    driver = GraphDatabase.driver(
        uri=os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"],
        os.environ["NEO4J_PASSWORD"]))
    session = driver.session()
    
    try:
        # First, get all nodes with their properties for the specific graph_id
        nodes_result = session.run("""
            MATCH (n) 
            WHERE n.graphId = $graph_id 
            RETURN n, ID(n) as id
        """, {"graph_id": graph_id})
        
        nodes = []
        node_id_map = {}  # To keep track of node IDs for relationships
        
        for record in nodes_result:
            node = record['n']
            node_id = record['id']
            node_data = {
                'id': str(node_id),  # Convert ID to string for JSON compatibility
                'labels': list(node.labels),  # Get node labels (Topic, Definition, etc.)
                'properties': dict(node),  # All node properties
            }
            nodes.append(node_data)
            node_id_map[node_id] = len(nodes) - 1  # Store index for relationship mapping
        
        # Then get all relationships for the specific graph_id
        rel_result = session.run("""
            MATCH (source)-[r]->(target)
            WHERE source.graphId = $graph_id AND target.graphId = $graph_id
            RETURN ID(source) as source_id, ID(target) as target_id, 
                   type(r) as type, properties(r) as properties
        """, {"graph_id": graph_id})
        
        relationships = []
        for record in rel_result:
            rel_data = {
                'source': str(record['source_id']),
                'target': str(record['target_id']),
                'type': record['type'],
                'properties': record['properties']
            }
            relationships.append(rel_data)
        
        return {
            'nodes': nodes,
            'relationships': relationships
        }
        
    except Exception as e:
        logger.error(f"Error fetching graph data: {str(e)}")
        raise
    
    finally:
        session.close()
        driver.close()


driver = GraphDatabase.driver(
    os.environ["NEO4J_URI"],
    auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"])
)

# Define known relationship types and corresponding question templates
RELATION_QUESTIONS = {
    "HAS_DEFINITION": lambda t, d: f"What is {t}?",
    "HAS_EXAMPLE": lambda t, e: f"Can you give an example of {t}?",
    "HAS_SUBTOPIC": lambda t, st: f"What are the subtopics of {t}? (e.g., {st})"
}

# Generate a random question based on a specific relationship type
def get_random_question(session, existing_questions, graph_id):
    rel_types = list(RELATION_QUESTIONS.keys())
    random.shuffle(rel_types)

    for rel in rel_types:
        if rel == "HAS_DEFINITION":
            query = """
            MATCH (t:Topic)-[:HAS_DEFINITION]->(d:Definition)
            WHERE t.graphId = $graph_id AND d.graphId = $graph_id
            WITH t.name AS topic, d.text AS definition, rand() AS r
            ORDER BY r LIMIT 1
            RETURN topic, definition
            """
        elif rel == "HAS_EXAMPLE":
            query = """
            MATCH (t:Topic)-[:HAS_EXAMPLE]->(e:Example)
            WHERE t.graphId = $graph_id AND e.graphId = $graph_id
            WITH t.name AS topic, e.text AS example, rand() AS r
            ORDER BY r LIMIT 1
            RETURN topic, example
            """
        elif rel == "HAS_SUBTOPIC":
            query = """
            MATCH (t:Topic)-[:HAS_SUBTOPIC]->(st:Subtopic)
            WHERE t.graphId = $graph_id AND st.graphId = $graph_id
            WITH t.name AS topic, st.name AS subtopic, rand() AS r
            ORDER BY r LIMIT 1
            RETURN topic, subtopic
            """
        else:
            continue

        result = session.run(query, {"graph_id": graph_id}).values()
        if result:
            topic, detail = result[0]
            question = RELATION_QUESTIONS[rel](topic, detail)
            if question not in existing_questions:
                return question

    return None

# Generate 5 unique natural language questions from the graph
def generate_questions(graph_id):
    with driver.session() as session:
        unique_questions = set()
        while len(unique_questions) < 5:
            question = get_random_question(session, unique_questions, graph_id)
            if question:
                unique_questions.add(question)
            else:
                break  # Stop if nothing new is found

        return list(unique_questions)

# Run and print the generated questions
# Removed immediate function call that would fail without graph_id

def get_random_question_with_answer(session, existing_questions, graph_id):
    rel_types = list(RELATION_QUESTIONS.keys())
    random.shuffle(rel_types)

    for rel in rel_types:
        if rel == "HAS_DEFINITION":
            query = """
            MATCH (t:Topic)-[:HAS_DEFINITION]->(d:Definition)
            WHERE t.graphId = $graph_id AND d.graphId = $graph_id
            WITH t.name AS topic, d.text AS definition, rand() AS r
            ORDER BY r LIMIT 1
            RETURN topic, definition
            """
        elif rel == "HAS_EXAMPLE":
            query = """
            MATCH (t:Topic)-[:HAS_EXAMPLE]->(e:Example)
            WHERE t.graphId = $graph_id AND e.graphId = $graph_id
            WITH t.name AS topic, e.text AS example, rand() AS r
            ORDER BY r LIMIT 1
            RETURN topic, example
            """
        elif rel == "HAS_SUBTOPIC":
            query = """
            MATCH (t:Topic)-[:HAS_SUBTOPIC]->(st:Subtopic)
            WHERE t.graphId = $graph_id AND st.graphId = $graph_id
            WITH t.name AS topic, st.name AS subtopic, rand() AS r
            ORDER BY r LIMIT 1
            RETURN topic, subtopic
            """
        else:
            continue

        result = session.run(query, {"graph_id": graph_id}).values()
        if result:
            topic, detail = result[0]
            question = RELATION_QUESTIONS[rel](topic, detail)
            if question not in existing_questions:
                return (question, detail)  # include answer

    return None

def generate_questions_with_answers(graph_id):
    with driver.session() as session:
        qa_pairs = set()
        while len(qa_pairs) < 5:
            pair = get_random_question_with_answer(session, {q for q, _ in qa_pairs}, graph_id)
            if pair:
                qa_pairs.add(pair)
            else:
                break
        return list(qa_pairs)

# Removed immediate function call that would fail without graph_id
