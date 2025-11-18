import random
import os
import json
import openai
import logging
from typing import Dict, List, Union, Tuple, Optional
from uuid import uuid4
from neo4j import GraphDatabase, READ_ACCESS
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from typing import Literal

from Neo4jHandler import Neo4jHandler

load_dotenv(".env")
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

def store_graph_metadata(graph_id: str, subject: str):
    """Store graph metadata including subject"""
    driver = get_driver()
    try:
        with driver.session() as session:
            # Use timestamp() instead of datetime() to avoid serialization issues
            session.run("""
                MERGE (m:GraphMetadata {graphId: $graph_id})
                SET m.subject = $subject, m.updated_at = timestamp()
            """, {"graph_id": graph_id, "subject": subject})
            logger.info(f"Stored metadata for graph {graph_id}: subject={subject}")
    except Exception as e:
        logger.error(f"Error storing metadata for graph {graph_id}: {str(e)}")
        raise
    finally:
        driver.close()

def get_graph_subject(graph_id: str) -> str:
    """Retrieve the subject for a given graph"""
    driver = get_driver()
    try:
        with driver.session() as session:
            result = session.run("""
                MATCH (m:GraphMetadata {graphId: $graph_id})
                RETURN m.subject as subject
            """, {"graph_id": graph_id})
            record = result.single()
            if record and record["subject"]:
                logger.info(f"Retrieved subject for graph {graph_id}: {record['subject']}")
                return record["subject"]
            # Fallback to 'default' if no metadata found
            logger.warning(f"No subject metadata found for graph {graph_id}, using 'default'")
            return "default"
    except Exception as e:
        logger.error(f"Error retrieving subject for graph {graph_id}: {str(e)}")
        # Return default on error to avoid breaking the application
        return "default"
    finally:
        driver.close()



def get_schema_summary(global_schema):
    """ Generates a summary of the discovered schema to provide to GPT. """
    nodes = ", ".join(global_schema["nodes"]) if global_schema["nodes"] else "None"
    relationships = ", ".join(global_schema["relationships"]) if global_schema["relationships"] else "None"

    return f"""
    Current known schema:
    - Nodes: {nodes}
    - Relationships: {relationships}
    """


def chat_generate_cypher(text, global_schema, graph_id, subject):
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables")

    openai.api_key = api_key
    schema_summary = get_schema_summary(global_schema)

    prompt_files = {
        "math": "mathPrompt.txt",
        "english": "englishPrompt.txt",
        "history": "historyPrompt.txt",
        "science": "sciencePrompt.txt",
        "other": "basePrompt.txt"
    }
    
    # Get the prompt file, default to basePrompt.txt if subject not found
    prompt_filename = prompt_files.get(subject, "basePrompt.txt")
    
    prompt_file_path = os.path.join("generate_cypher_prompts", prompt_filename)

    with open(prompt_file_path, "r") as f:
        prompt_template = f.read()

    prompt = prompt_template.format(
        graph_id=graph_id,
        schema_summary=schema_summary,
        text=text
    )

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


SubjectType = Literal["math", "english", "history", "science", "other"]

def classify_document_subject(text_chunks: list[str], max_chunks: int = 3) -> SubjectType:
    """
    Classify the subject of a document based on its first few chunks.
    
    Args:
        text_chunks: List of text chunks from the document
        max_chunks: Number of chunks to analyze (default: 3, ~3000 chars)
    
    Returns:
        Subject classification: "math", "english", "history", "science", or "other"
    """
    # Take first N chunks for analysis
    sample_text = "\n\n".join(text_chunks[:max_chunks])
    
    # Truncate if still too long (safety measure)
    if len(sample_text) > 4000:
        sample_text = sample_text[:4000]
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables")

    openai.api_key = api_key
    
    prompt = f"""Analyze the following text excerpt from a college-level document and classify it into exactly ONE of these subjects:

    - math: Mathematics, statistics, calculus, algebra, geometry, mathematical proofs, equations
    - english: Literature, writing, linguistics, poetry, prose, literary analysis, composition
    - history: Historical events, timelines, civilizations, wars, political history, historical figures
    - science: Biology, chemistry, physics, astronomy, earth science, scientific methods, experiments
    - other: Any subject that doesn't fit the above (business, art, philosophy, computer science, etc.)

    Text excerpt:
    {sample_text}

    Respond with ONLY one of these words: math, english, history, science, or other. No explanation."""

    try:
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10
        )
        
        # Extract subject from response
        subject = response.choices[0].message.content.strip().lower()
        
        # Remove any punctuation or extra whitespace
        subject = subject.replace(".", "").replace(",", "").strip()
        
        # Validate response is one of the expected subjects
        valid_subjects = {"math", "english", "history", "science", "other"}
        
        if subject not in valid_subjects:
            logger.warning(f"Invalid subject classification received: '{subject}'. Defaulting to 'other'.")
            return "other"
        
        return subject
        #return "other"

    except Exception as e:
        logger.error(f"Error calling OpenAI API for subject classification. Defaulting to \"other\": {str(e)}")
        return "other"

def chat_generate_conversation_response(user_prompt, graph_id):
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables")
        
    openai.api_key = api_key
    graph_status = showGraph(graph_id)

    prompt = f"""
    You are a helpful learning assistant. 
    
    Goal: Generate a natural language text response valid to a user's question or statement referring to an academic subject. Analyze the current graph database
    for nodes that are relevant to the user's input. From these nodes, scan the graph to find relationships that lead into and out of these nodes.
    Extract key concepts, summaries, and topics to best answer the user's prompt. Formulate your response based on the graph status and the user's input.
    
    Structure: structure the output as one or multiple paragraphs of text that directly address the user's prompt.
      - Answer the question directly in one or more paragraphs.
      - Use examples or definitions from the graph to support your answer when applicable.
      - Explain further by connecting relevant topics from the graph database.
      - If the user's prompt is vague or unrelated to the graph content, politely ask for clarification or more specific questions.
      - End the response with an open-ended question to encourage further discussion.
    
    IMPORTANT: If the user doesn't ask a relevant question and just makes a statement, respond with a reasonable answer that would abide by natural
    language and normal conversation to keep the conversation going. Answer as if you are a human tutor talking to another human student.
      
    Output: Output only the paragraphs that directly answer the user's question. Format the output in conversational english to help the user understand.
    
    Rules:
    - The output paragraphs must be relevant to the user's prompt and based on the graph content.
    - Use information only from the graph status provided.
    - Ensure clarity and coherence in the response.

    Current Graph Status: {graph_status}

    User Prompt: {user_prompt}
    """

    try:
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        )

        chatbot_response = response.choices[0].message.content.strip()
        return chatbot_response

    except Exception as e:
        logger.error(f"Error generating Chatbot Response: {str(e)}")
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


def validate_cypher_has_node_labels(cypher_query: str) -> tuple[bool, list[str]]:
    """
    Validate that all CREATE/MERGE statements in the Cypher query include node labels.
    Returns (is_valid, list_of_issues)
    """
    import re
    issues = []
    
    # Find all CREATE or MERGE statements that create nodes
    # Pattern: CREATE/MERGE (variable:Label {...}) or CREATE/MERGE (variable {...})
    node_patterns = [
        r'(?:CREATE|MERGE)\s*\(([^)]+)\)',
    ]
    
    for pattern in node_patterns:
        matches = re.finditer(pattern, cypher_query, re.IGNORECASE | re.MULTILINE)
        for match in matches:
            node_content = match.group(1)
            # Check if node has a label (format: var:Label or :Label)
            # Labels are indicated by a colon followed by alphanumeric characters
            if not re.search(r':\w+', node_content):
                # Check if it's a relationship pattern (has -> or <-)
                if '->' not in node_content and '<-' not in node_content:
                    issues.append(f"Node without label found: ({node_content})")
    
    return len(issues) == 0, issues


def showGraph(graph_id):
    """
    Retrieve graph data for a specific graph_id.
    This function ensures that only nodes and relationships belonging to the specified graph_id are returned.
    """
    if not graph_id or not graph_id.strip():
        raise ValueError("graph_id is required and cannot be empty")
    
    graph_id = graph_id.strip()
    logger.info(f"showGraph called with graph_id: {graph_id}")
    
    driver = get_driver()
    session = driver.session()

    try:
        # First, get all nodes with their properties for the specific graph_id
        nodes_result = session.run("""
            MATCH (n) 
            WHERE n.graphId = $graph_id 
            RETURN n, elementId(n) as elementId
        """, {"graph_id": graph_id})

        nodes = []
        node_id_map = {}  # To keep track of node IDs for relationships

        for record in nodes_result:
            node = record['n']
            element_id = record['elementId']
            node_labels = list(node.labels)
            
            # Check if node has no labels - fix it in the database
            if not node_labels:
                node_props = dict(node)
                inferred_label = None
                
                # Better inference logic based on properties and relationships
                if 'topicID' in node_props:
                    inferred_label = 'Topic'
                elif 'name' in node_props:
                    # Check relationships to better infer label
                    rel_check = session.run("""
                        MATCH (n)
                        WHERE elementId(n) = $element_id
                        OPTIONAL MATCH (n)-[r]->(other)
                        WHERE other.graphId = $graph_id
                        WITH n, collect(DISTINCT type(r)) as out_rel_types
                        OPTIONAL MATCH (other)-[r2]->(n)
                        WHERE other.graphId = $graph_id
                        WITH n, out_rel_types, collect(DISTINCT type(r2)) as in_rel_types
                        RETURN out_rel_types, in_rel_types
                    """, {"element_id": element_id, "graph_id": graph_id})
                    
                    rel_record = rel_check.single()
                    out_rels = rel_record["out_rel_types"] if rel_record else []
                    in_rels = rel_record["in_rel_types"] if rel_record else []
                    all_rels = out_rels + in_rels
                    
                    # Infer based on relationship types
                    if 'HAS_DEFINITION' in all_rels or 'HAS_EXAMPLE' in all_rels:
                        inferred_label = 'Topic'  # Topics have definitions/examples
                    elif 'HAS_SUBTOPIC' in all_rels:
                        inferred_label = 'Topic'  # Topics have subtopics
                    elif any('HAS_' in rel for rel in all_rels):
                        inferred_label = 'Topic'  # Topics have various HAS_ relationships
                    else:
                        inferred_label = 'Topic'  # Default for nodes with name
                elif 'text' in node_props:
                    # Check relationships to determine if it's Definition, Example, etc.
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
                        inferred_label = 'Definition'  # Default for text-only nodes
                else:
                    inferred_label = 'Unknown'
                
                if inferred_label:
                    logger.warning(f"Node {element_id} has no labels! Properties: {list(node_props.keys())}. Fixing by adding label: {inferred_label}")
                    
                    # Actually fix the node in the database by adding the label
                    # Note: We need to use string formatting for the label since Cypher doesn't support parameterized labels
                    try:
                        # Sanitize label to prevent injection (only allow alphanumeric and underscore)
                        safe_label = ''.join(c for c in inferred_label if c.isalnum() or c == '_')
                        if safe_label != inferred_label:
                            logger.warning(f"Sanitized label from '{inferred_label}' to '{safe_label}'")
                        
                        fix_query = f"""
                            MATCH (n)
                            WHERE elementId(n) = $element_id AND n.graphId = $graph_id
                            SET n:{safe_label}
                            RETURN n
                        """
                        fix_result = session.run(fix_query, {"element_id": element_id, "graph_id": graph_id})
                        
                        if fix_result.single():
                            logger.info(f"Successfully added label '{safe_label}' to node {element_id}")
                            # Re-fetch the node to get updated labels
                            refresh_result = session.run("""
                                MATCH (n)
                                WHERE elementId(n) = $element_id AND n.graphId = $graph_id
                                RETURN labels(n) as labels
                            """, {"element_id": element_id, "graph_id": graph_id})
                            refresh_record = refresh_result.single()
                            if refresh_record and refresh_record["labels"]:
                                node_labels = list(refresh_record["labels"])
                            else:
                                node_labels = [safe_label]  # Fallback to what we set
                        else:
                            logger.warning(f"Could not fix node {element_id} - node not found or wrong graphId")
                            node_labels = [inferred_label]  # Use inferred label for display even if fix failed
                    except Exception as e:
                        logger.error(f"Error fixing node {element_id}: {str(e)}")
                        node_labels = [inferred_label]  # Use inferred label for display even if fix failed
                else:
                    node_labels = ['Unknown']
                    logger.error(f"Could not infer label for node {element_id} with properties: {list(node_props.keys())}")
            
            # Ensure we always have at least one label - never return empty labels
            if not node_labels or len(node_labels) == 0:
                logger.error(f"Node {element_id} still has no labels after fix attempt! Using 'Unknown' as fallback")
                node_labels = ['Unknown']
            
            # Use topicID if it exists (for Topic nodes), otherwise use elementId
            # This ensures consistency with question generation
            node_id = dict(node).get('topicID', str(element_id))
            
            node_data = {
                'id': node_id,  # Use topicID for Topic nodes, elementId for others
                'labels': node_labels,  # Get node labels (Topic, Definition, etc.) - NEVER empty
                'properties': dict(node),  # All node properties
            }
            nodes.append(node_data)
            node_id_map[element_id] = node_id  # Map elementId to our chosen ID

        # Then get all relationships for the specific graph_id
        rel_result = session.run("""
            MATCH (source)-[r]->(target)
            WHERE source.graphId = $graph_id AND target.graphId = $graph_id
            RETURN elementId(source) as source_element_id, 
                   elementId(target) as target_element_id,
                   source.topicID as source_topic_id,
                   target.topicID as target_topic_id,
                   type(r) as type, 
                   properties(r) as properties
        """, {"graph_id": graph_id})

        relationships = []
        for record in rel_result:
            # Use topicID if available, otherwise use elementId
            source_id = record['source_topic_id'] or str(record['source_element_id'])
            target_id = record['target_topic_id'] or str(record['target_element_id'])
            
            rel_data = {
                'source': source_id,
                'target': target_id,
                'type': record['type'],
                'properties': record['properties']
            }
            relationships.append(rel_data)

        # Count nodes without labels for reporting
        nodes_without_labels = [n for n in nodes if not n.get('labels') or len(n.get('labels', [])) == 0]
        if nodes_without_labels:
            logger.warning(f"Found {len(nodes_without_labels)} nodes without labels in graph {graph_id}")
            for node in nodes_without_labels:
                logger.warning(f"  - Node ID: {node.get('id')}, Properties: {list(node.get('properties', {}).keys())}")
        
        logger.info(f"Retrieved graph for graph_id {graph_id} with {len(nodes)} nodes and {len(relationships)} relationships")
        logger.info(f"Sample node IDs: {[n['id'] for n in nodes[:3]]}")
        
        # Verify all nodes belong to the correct graph_id
        for node in nodes:
            node_graph_id = node.get('properties', {}).get('graphId')
            if node_graph_id != graph_id:
                logger.warning(f"Node {node.get('id')} has graphId {node_graph_id} but expected {graph_id}")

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


# Create driver function to get fresh connection
def get_driver():
    load_dotenv(".env")  # Reload environment variables
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"])
    )


async def verify_user_answer(question: str, user_answer: str, correct_answer: str) -> Tuple[bool, str, Optional[str]]:
    """
    Verifies a user's answer using OpenAI's GPT model, providing a score, feedback, and a potential follow-up question.
    """
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables")

    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=api_key)

    prompt = f"""
    You are an AI grader. Your task is to evaluate a user's answer to a question based on a provided correct answer.
    Provide a score from 0 to 100, where 100 is perfectly correct.
    Also, provide constructive feedback for the user.
    If the score is below 70, generate a follow-up question to help the user better understand the concept.

    The response MUST be in this exact JSON format:
    {{
        "score": <score_integer>,
        "feedback": "...",
        "followUpQuestion": "..."
    }}

    Question: {question}
    Correct Answer: {correct_answer}
    User's Answer: {user_answer}
    """

    try:
        completion = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )

        response_content = completion.choices[0].message.content
        if not response_content:
            raise ValueError("No content in OpenAI response")

        result = json.loads(response_content)
        is_correct = result.get("score", 0) >= 70
        feedback = result.get("feedback", "No feedback provided.")
        follow_up_question = result.get("followUpQuestion") if not is_correct else None

        return is_correct, feedback, follow_up_question

    except Exception as e:
        logger.error(f"Error verifying answer with OpenAI: {str(e)}")
        raise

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
    driver = get_driver()
    try:
        # Use a read-only session so we don't need a WRITE server for profile queries
        with driver.session(default_access_mode=READ_ACCESS) as session:
            unique_questions = set()
            while len(unique_questions) < 5:
                question = get_random_question(session, unique_questions, graph_id)
                if question:
                    unique_questions.add(question)
                else:
                    break  # Stop if nothing new is found

            return list(unique_questions)
    finally:
        driver.close()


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
    driver = get_driver()
    try:
        with driver.session() as session:
            qa_pairs = set()
            while len(qa_pairs) < 5:
                pair = get_random_question_with_answer(session, {q for q, _ in qa_pairs}, graph_id)
                if pair:
                    qa_pairs.add(pair)
                else:
                    break
            return list(qa_pairs)
    finally:
        driver.close()


def get_user_progress(user_id: str, graph_id: str) -> Dict[str, float]:
    """
    Fetches a user's confidence scores for all topics in a given graph.
    """
    if not user_id:
        return {}

    driver = get_driver()
    try:
        with driver.session() as session:
            result = session.run("""
                MATCH (u:User {id: $user_id})-[r:HAS_PROGRESS]->(t:Topic)
                WHERE t.graphId = $graph_id
                RETURN t.topicID as topicId, r.confidenceScore as score
            """, {"user_id": user_id, "graph_id": graph_id})

            progress_dict = {record["topicId"]: record["score"] for record in result}
            logger.info(f"Fetched progress for user {user_id} on graph {graph_id}: {len(progress_dict)} topics found.")
            return progress_dict
    except Exception as e:
        logger.error(f"Error fetching user progress: {str(e)}")
        return {}
    finally:
        driver.close()


async def update_confidence_score(user_id: str, concept_id: str, is_correct: bool, is_retry: bool, graph_id: str):
    """Update a user's confidence score for a concept (Topic).

    Adds graphId to the Topic if provided and missing, preventing orphan Topic nodes
    that don't appear in profile queries filtered by graphId.
    """
    if not user_id or not concept_id:
        logger.warning("Skipping confidence score update: missing user_id or concept_id.")
        return

    driver = get_driver()
    try:
        with driver.session() as session:
            # Merge user/topic and ensure graphId is set on topic
            result = session.run("""
                MERGE (u:User {id: $user_id})
                MERGE (t:Topic {topicID: $concept_id})
                ON CREATE SET t.graphId = $graph_id
                ON MATCH SET t.graphId = COALESCE(t.graphId, $graph_id)
                MERGE (u)-[r:HAS_PROGRESS]->(t)
                ON CREATE SET r.confidenceScore = 0.5, r.createdAt = timestamp()
                ON MATCH SET r.updatedAt = timestamp()
                RETURN r.confidenceScore as score, t.graphId as topicGraphId
            """, {"user_id": user_id, "concept_id": concept_id, "graph_id": graph_id})

            record = result.single()
            current_score = record["score"]
            topic_graph_id = record["topicGraphId"]

            # Adjust score
            if is_correct:
                current_score += 0.1 if not is_retry else 0.05
            else:
                current_score -= 0.1

            new_score = max(0, min(1, current_score))

            session.run("""
                MATCH (:User {id: $user_id})-[r:HAS_PROGRESS]->(:Topic {topicID: $concept_id})
                SET r.confidenceScore = $new_score
            """, {"user_id": user_id, "concept_id": concept_id, "new_score": new_score})

            logger.info(
                f"Updated confidence for user {user_id} on concept {concept_id} to {new_score} (graphId={topic_graph_id or graph_id})"
            )

    except Exception as e:
        logger.error(f"Error updating confidence score: {str(e)}")
        raise
    finally:
        driver.close()


def get_single_topic_context(session, graph_id: str, used_topics: set, confidence_dict: Dict[str, float] = None) -> dict:
    """
    Fetch a single rich topic with all its context and confidence score.
    Prioritizes topics with low confidence scores (< 0.5) if confidence_dict is provided.
    """
    # Query to get all available topics with their properties
    query = """
        MATCH (t:Topic)
        WHERE t.graphId = $graph_id
        AND NOT t.name IN $used_topics
        OPTIONAL MATCH (t)-[:HAS_DEFINITION]->(d:Definition)
        WHERE d.graphId = $graph_id
        WITH t, collect(DISTINCT d.text) as definitions
        OPTIONAL MATCH (t)-[:HAS_EXAMPLE]->(e:Example)
        WHERE e.graphId = $graph_id
        WITH t, definitions, collect(DISTINCT e.text) as examples
        OPTIONAL MATCH (t)-[:HAS_SUBTOPIC]->(s:Subtopic)
        WHERE s.graphId = $graph_id
        WITH t, definitions, examples, collect(DISTINCT s.name) as subtopics
        RETURN {
            topic: t.name,
            topicID: t.topicID,
            definitions: definitions,
            examples: examples,
            subtopics: subtopics,
            exposure_count: COALESCE(t.exposure_count, 0)
        } as topicInfo
    """

    result = session.run(query, {"graph_id": graph_id, "used_topics": list(used_topics)})
    topics = list(result)

    if not topics:
        return None

    # If we have confidence data, prioritize low-confidence topics
    if confidence_dict:
        # Separate topics into low confidence (< 0.5) and others
        low_confidence_topics = []
        other_topics = []

        for record in topics:
            info = record["topicInfo"]
            topic_id = info["topicID"]
            confidence = confidence_dict.get(topic_id, 0.5)  # Default to 0.0 for new topics

            if confidence <= 0.5:
                low_confidence_topics.append((record, confidence))
            else:
                other_topics.append((record, confidence))

        # 80% chance to pick from low confidence topics if available
        if low_confidence_topics and random.random() < 0.8:
            # Pick from low confidence topics, weighted by how low the confidence is
            # Lower confidence = higher priority
            weights = [1.0 - conf for _, conf in low_confidence_topics]
            selected_record = random.choices([rec for rec, _ in low_confidence_topics], weights=weights, k=1)[0]
        elif other_topics:
            # Pick randomly from other topics
            selected_record = random.choice([rec for rec, _ in other_topics])
        elif low_confidence_topics:
            # Fallback to low confidence if no other topics
            selected_record = random.choice([rec for rec, _ in low_confidence_topics])
        else:
            return None
    else:
        # No confidence data, pick randomly with richness scoring
        topics_with_richness = []
        for record in topics:
            info = record["topicInfo"]
            richness = len(info["definitions"]) + len(info["examples"]) + len(info["subtopics"])
            topics_with_richness.append((record, richness))

        # Sort by richness and add some randomness
        topics_with_richness.sort(key=lambda x: x[1], reverse=True)
        # Pick from top 50% with randomness
        top_half = max(1, len(topics_with_richness) // 2)
        selected_record = random.choice(topics_with_richness[:top_half])[0]

    info = selected_record["topicInfo"]

    # Get confidence score for this topic
    topic_id = info["topicID"]
    confidence = confidence_dict.get(topic_id, 0.5) if confidence_dict else 0.5

    # Format the context
    section = [f"Topic: {info['topic']}"]

    if info["definitions"]:
        section.append("Definitions:")
        section.extend(f"- {d}" for d in info["definitions"])

    if info["examples"]:
        section.append("Examples:")
        section.extend(f"- {e}" for e in info["examples"])

    if info["subtopics"]:
        section.append("Subtopics:")
        section.extend(f"- {s}" for s in info["subtopics"])

    return {
        "topic_name": info["topic"],
        "topic_id": info["topicID"],
        "context": "\n".join(section) if any([info["definitions"], info["examples"], info["subtopics"]]) else None,
        "exposure_count": info["exposure_count"],
        "confidence_score": confidence
    }


def select_question_type_by_confidence(confidence_score: float) -> Tuple[str, str]:
    """
    Select question type and difficulty based on confidence score:
    - Low confidence (0.0 - 0.4): True/False or basic MCQ
    - Medium confidence (0.4 - 0.7): More complex MCQ
    - High confidence (0.7 - 1.0): Complex MCQ

    Returns:
        Tuple of (question_type, difficulty_level)
    """
    if confidence_score < 0.4:
        # Low confidence: mostly TF (70%) or basic MCQ (30%)
        if random.random() < 0.7:
            return ("tf", "basic")
        else:
            return ("mcq", "basic")
    elif confidence_score < 0.7:
        # Medium confidence: complex MCQ
        return ("mcq", "medium")
    else:
        # High confidence: complex MCQ
        return ("mcq", "complex")


def update_topic_exposure(session, graph_id: str, topic_name: str):
    """Increment exposure count for a topic"""
    query = """
        MATCH (t:Topic {name: $topic_name, graphId: $graph_id})
        SET t.exposure_count = COALESCE(t.exposure_count, 0) + 1
        RETURN t.exposure_count as new_count
    """
    result = session.run(query, {"topic_name": topic_name, "graph_id": graph_id})
    record = result.single()
    if record:
        logger.info(f"Updated exposure count for '{topic_name}' to {record['new_count']}")


def generate_langchain_questions(graph_id: str, length: int = 5, progress_dict: Dict = None) -> List[dict]:
    """
    Generate mixed questions using LangChain with confidence-based topic selection and difficulty.

    Args:
        graph_id: The graph to generate questions from
        length: Number of questions to generate
        progress_dict: Dict mapping topicID to confidence score (0.0-1.0)
    """
    driver = get_driver()
    try:
        with driver.session() as session:
            llm = ChatOpenAI(temperature=0.7, model="gpt-4o-mini")
            used_topics = set()
            questions = []
            attempts = 0
            max_attempts = length * 2  # Allow some extra attempts in case of failures

            # Convert progress_dict keys from conceptId to topicID if needed
            # Assuming progress_dict already uses topicID as keys
            confidence_dict = progress_dict if progress_dict else {}

            logger.info(f"Starting question generation with confidence data for {len(confidence_dict)} topics")

            # Get all available topics first
            topic_result = session.run("""
                MATCH (t:Topic)
                WHERE t.graphId = $graph_id
                RETURN t.name as topic
            """, {"graph_id": graph_id})
            available_topics = [record["topic"] for record in topic_result]

            if not available_topics:
                logger.warning("No topics found in graph")
                return []

            while len(questions) < length and attempts < max_attempts:
                attempts += 1

                # Reset used_topics if we've used all topics but still need questions
                if len(used_topics) == len(available_topics):
                    logger.info("Resetting used topics to generate more questions")
                    used_topics.clear()

                # Get topic with confidence-based prioritization
                topic_data = get_single_topic_context(session, graph_id, used_topics, confidence_dict)
                if not topic_data or not topic_data["context"]:
                    logger.info("Skipping iteration due to no topic data")
                    continue  # Try again with a fresh topic
                used_topics.add(topic_data["topic_name"])

                # Select question type and difficulty based on confidence score
                question_type, difficulty = select_question_type_by_confidence(topic_data["confidence_score"])

                logger.info(f"Topic: {topic_data['topic_name']}, Confidence: {topic_data['confidence_score']:.2f}, Type: {question_type}, Difficulty: {difficulty}")

                if question_type == "mcq":
                    if difficulty == "basic":
                        template = """Generate ONE BASIC multiple choice question based on this academic content.

                                    Content:
                                    {context}

                                    Difficulty: BASIC - Test recall and basic understanding
                                    Requirements:
                                    - Exactly 4 options labeled A) B) C) D)
                                    - Focus on definitions, key terms, or straightforward concepts
                                    - One clearly correct answer
                                    - Distractors should be clearly wrong to someone who understood the material
                                    - Options similar in length and style
                                    - One-sentence explanation of the correct answer
                                    - Keep academic tone

                                    Return the question in this exact JSON format (no other text):
                                    {{
                                        "type": "mcq",
                                        "question": "question text",
                                        "correct_answer": "A/B/C/D",
                                        "explanation": "one sentence explanation",
                                        "options": ["A) ...", "B) ...", "C) ...", "D) ..."]
                                    }}
                                    """
                    elif difficulty == "medium":
                        template = """Generate ONE MEDIUM difficulty multiple choice question based on this academic content.

                                    Content:
                                    {context}

                                    Difficulty: MEDIUM - Test application and comprehension
                                    Requirements:
                                    - Exactly 4 options labeled A) B) C) D)
                                    - Require applying concepts or analyzing relationships
                                    - One clearly correct answer
                                    - Plausible but incorrect distractors that test deeper understanding
                                    - Options similar in length and style
                                    - One-sentence explanation of the correct answer
                                    - Keep academic tone

                                    Return the question in this exact JSON format (no other text):
                                    {{
                                        "type": "mcq",
                                        "question": "question text",
                                        "correct_answer": "A/B/C/D",
                                        "explanation": "one sentence explanation",
                                        "options": ["A) ...", "B) ...", "C) ...", "D) ..."]
                                    }}
                                    """
                    else:  # complex
                        template = """Generate ONE COMPLEX multiple choice question based on this academic content.

                                    Content:
                                    {context}

                                    Difficulty: COMPLEX - Test synthesis, evaluation, and mastery
                                    Requirements:
                                    - Exactly 4 options labeled A) B) C) D)
                                    - Require synthesizing multiple concepts or evaluating scenarios
                                    - Test edge cases, exceptions, or nuanced understanding
                                    - One clearly correct answer
                                    - Very plausible distractors that might seem correct without deep knowledge
                                    - Options similar in length and style
                                    - One-sentence explanation of the correct answer
                                    - Keep academic tone

                                    Return the question in this exact JSON format (no other text):
                                    {{
                                        "type": "mcq",
                                        "question": "question text",
                                        "correct_answer": "A/B/C/D",
                                        "explanation": "one sentence explanation",
                                        "options": ["A) ...", "B) ...", "C) ...", "D) ..."]
                                    }}
                                    """
                else:  # tf
                    template = """Generate ONE true/false question based on this academic content.

                                Content:
                                {context}

                                Difficulty: BASIC - Test fundamental understanding
                                Requirements:
                                - Clear, unambiguous statement
                                - Target specific concepts from the content
                                - Test basic recall and comprehension
                                - One-sentence explanation of the correct answer
                                - Keep academic tone

                                Return the question in this exact JSON format (no other text):
                                {{
                                    "type": "tf",
                                    "question": "statement to evaluate",
                                    "correct_answer": "T or F",
                                    "explanation": "one sentence explanation",
                                    "options": []
                                }}
                                """
                prompt = ChatPromptTemplate.from_template(template)
                messages = prompt.format_messages(context=topic_data["context"])
                try:
                    response = llm.invoke(messages)
                    # Get and clean up the response text
                    response_text = response.content.strip()
                    if response_text.startswith('```json'):
                        response_text = response_text[7:]
                    if response_text.endswith('```'):
                        response_text = response_text[:-3]
                    response_text = response_text.strip()

                    logger.info(f"Generated {question_type} question for topic: {topic_data['topic_name']}")

                    # Parse JSON
                    q = json.loads(response_text)

                    # Update exposure count only after a successful generation
                    update_topic_exposure(session, graph_id, topic_data["topic_name"])

                    # Add ID
                    q["id"] = str(uuid4())

                    # Format question text
                    question_text = q["question"]
                    if q["type"] == "tf":
                        question_text = f"True or False: {question_text}"
                    elif q["type"] == "mcq":
                        if not q.get("options"):
                            q["options"] = [
                                "A) Missing option",
                                "B) Missing option",
                                "C) Missing option",
                                "D) Missing option"
                            ]
                        question_text = question_text + "\n" + "\n".join(q["options"])

                    questions.append({
                        "kind": "question",
                        "format": q["type"],
                        "id": q["id"],
                        "text": question_text,
                        "correct_answer": q["correct_answer"],
                        "explanation": q["explanation"],
                        "topic_id": topic_data["topic_id"],
                        "difficulty": difficulty
                    })

                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse JSON after {len(questions)} questions: {str(e)}")
                    logger.error(f"Raw response: {response_text}")
                    continue
                except Exception as e:
                    logger.error(f"Error generating question for topic '{topic_data['topic_name']}': {str(e)}")
                    continue

            return questions

    except Exception as e:
        logger.error(f"Error in generate_langchain_questions: {str(e)}")
        raise
    finally:
        driver.close()


async def get_user_profile_data(user_id: str, graph_id: str, review_threshold: float = 0.6, max_topics_to_review: int = 10) -> Dict:
    """
    Returns a user's profile based on Neo4j data.

    - progress: all topics in the graph with confidence scores (defaults to 0.5 if none exists)
    - topicsToReview: topics with confidence below the review_threshold, sorted ascending, limited to max_topics_to_review
    """
    logger.info(f"Generating profile data for user {user_id} and graph {graph_id}")

    driver = get_driver()
    try:
        with driver.session() as session:
            # Fetch all topics and optional user progress
            result = session.run(
                """
                MATCH (t:Topic)
                WHERE t.graphId = $graph_id
                OPTIONAL MATCH (u:User {id: $user_id})-[r:HAS_PROGRESS]->(t)
                RETURN t.topicID AS topicId,
                       t.name AS topicName,
                       COALESCE(r.confidenceScore, 0.5) AS confidenceScore
                ORDER BY topicName
                """,
                {"graph_id": graph_id, "user_id": user_id}
            )

            progress = [
                {
                    "topicId": record["topicId"],
                    "topicName": record["topicName"],
                    "confidenceScore": float(record["confidenceScore"]) if record["confidenceScore"] is not None else 0.5,
                }
                for record in result
            ]

            # Compute topics to review
            topics_to_review = [p for p in progress if p["confidenceScore"] < review_threshold]
            topics_to_review.sort(key=lambda p: p["confidenceScore"])  # lowest confidence first
            if max_topics_to_review:
                topics_to_review = topics_to_review[:max_topics_to_review]

            profile = {
                "userId": user_id,
                "graphId": graph_id,
                "progress": progress,
                "topicsToReview": topics_to_review,
            }

            logger.info(
                f"Profile generated: {len(progress)} topics, {len(topics_to_review)} to review (threshold={review_threshold})."
            )

            return profile

    except Exception as e:
        logger.error(f"Error fetching user profile from Neo4j: {str(e)}")
        # Re-raise to be handled by API layer
        raise
    finally:
        try:
            driver.close()
        except Exception:
            pass
