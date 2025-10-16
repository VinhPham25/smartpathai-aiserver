import random
import os
import json
import openai
import logging
from typing import Dict, List, Union, Tuple
from uuid import uuid4
from neo4j import GraphDatabase
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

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
    driver = get_driver()
    session = driver.session()

    try:
        # First, get all nodes with their properties for the specific graph_id
        nodes_result = session.run("""
            MATCH (n) 
            WHERE n.graphId = $graph_id 
            RETURN n, elementId(n) as id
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
            RETURN elementId(source) as source_id, elementId(target) as target_id, 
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


# Create driver function to get fresh connection
def get_driver():
    load_dotenv(".env")  # Reload environment variables
    return GraphDatabase.driver(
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
    driver = get_driver()
    try:
        with driver.session() as session:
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


def get_single_topic_context(session, graph_id: str, used_topics: set) -> dict:
    """Fetch a single rich topic with all its context"""
    # Query to get one topic with richness scoring, excluding already used topics
    query = """
        MATCH (t:Topic)
        WHERE t.graphId = $graph_id
        AND NOT t.name IN $used_topics
        WITH t,
             COUNT { (t)-[:HAS_DEFINITION]->() } +
             COUNT { (t)-[:HAS_EXAMPLE]->() } +
             COUNT { (t)-[:HAS_SUBTOPIC]->() } AS richness,
             rand() AS r
        ORDER BY richness DESC, r
        LIMIT 1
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
            definitions: definitions,
            examples: examples,
            subtopics: subtopics
        } as topicInfo
    """

    result = session.run(query, {"graph_id": graph_id, "used_topics": list(used_topics)})
    record = result.single()

    if not record:
        return None

    info = record["topicInfo"]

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
        "context": "\n".join(section) if any([info["definitions"], info["examples"], info["subtopics"]]) else None
    }


def generate_langchain_questions(graph_id: str, num_questions: int = 5) -> List[dict]:
    """Generate mixed MCQ and True/False questions using LangChain with on-demand RAG"""
    driver = get_driver()
    try:
        with driver.session() as session:
            llm = ChatOpenAI(temperature=0.7, model="gpt-4o-mini")
            used_topics = set()
            questions = []
            attempts = 0
            max_attempts = num_questions * 2  # Allow some extra attempts in case of failures
            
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
            
            while len(questions) < num_questions and attempts < max_attempts:
                attempts += 1
                question_type = random.choice(["mcq", "tf"])
                
                # Reset used_topics if we've used all topics but still need questions
                if len(used_topics) == len(available_topics):
                    logger.info("Resetting used topics to generate more questions")
                    used_topics.clear()
                
                topic_data = get_single_topic_context(session, graph_id, used_topics)
                if not topic_data or not topic_data["context"]:
                    logger.info("Skipping iteration due to no topic data")
                    continue  # Try again with a fresh topic
                used_topics.add(topic_data["topic_name"])

                if question_type == "mcq":
                    template = """Generate ONE multiple choice question based on this academic content.
                    
                                Content:
                                {context}
                                
                                Requirements:
                                - Exactly 4 options labeled A) B) C) D)
                                - One clearly correct answer
                                - Plausible but incorrect distractors
                                - Options similar in length and style
                                - One-sentence explanation of the correct answer
                                - Test understanding rather than just recall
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
                                
                                Requirements:
                                - Clear, unambiguous statement
                                - Target specific concepts from the content
                                - One-sentence explanation of the correct answer
                                - Test understanding rather than just recall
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
                        "explanation": q["explanation"]
                    })

                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse JSON after {len(questions)} questions: {str(e)}")
                    logger.error(f"Raw response: {response_text}")
                    continue
                except Exception as e:
                    logger.error(f"Error generating question after {len(questions)} questions: {str(e)}")
                    continue

            return questions

    except Exception as e:
        logger.error(f"Error in generate_langchain_questions: {str(e)}")
        raise
    finally:
        driver.close()
