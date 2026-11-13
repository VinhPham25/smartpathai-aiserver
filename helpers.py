import base64
import json
import logging
import os
import random
import re
import time
from typing import Dict, List, Optional, Tuple
from uuid import uuid4

import neo4j
import numpy as np
import openai
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from neo4j import GraphDatabase
from Neo4jHandler import Neo4jHandler
from openai import AsyncOpenAI
from typing_extensions import deprecated

# Load environment variables
ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(ENV_PATH)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    force=True,
    format="%(levelname)-10s[%(asctime)s] (%(name)s.py): %(message)s",
)
logger = logging.getLogger(__name__)
logger.propagate = True

# Initialize OpenAI client
openai.api_key = os.getenv("OPENAI_API_KEY")
openai.base_url = os.getenv("OPENAI_API_BASE_URL", "https://api.openai.com/v1/")
async_client = AsyncOpenAI(api_key=openai.api_key, base_url=openai.base_url)


def update_schema(json_output: dict, global_schema: dict):
    """
    Extracts node labels and relationship types from a Cypher query to update the schema.

    Args:
        json_output (dict): The JSON output containing node and relationship information.
        global_schema (dict): The global schema dictionary to update with discovered node labels and relationship types.
    """

    # Extract node labels
    node_labels = {node["label"] for node in json_output.get("nodes", [])}
    global_schema["nodes"].update(node_labels)

    # Extract relationships
    rel_types = {
        rel.strip("[]")
        for rel in json_output.get("relationships", [])
        if rel.get("type")
    }
    global_schema["relationships"].update(rel_types)


def get_schema_summary(global_schema: dict) -> str:
    """
    Generates a summary of the discovered schema to provide to GPT.

    Args:
        global_schema (dict): The global schema dictionary containing sets of node labels and relationship types.

    Returns:
        str: A concise summary of the current known schema to include in the prompt for GPT.
    """

    nodes = ", ".join(global_schema["nodes"]) if global_schema["nodes"] else "None"
    relationships = (
        ", ".join(global_schema["relationships"])
        if global_schema["relationships"]
        else "None"
    )

    return f"""
    Current known schema:
    - Nodes: {nodes}
    - Relationships: {relationships}
    """


def get_graph_subject(graph_id: str) -> Optional[str]:
    """
    Retrieve the subject type for a graph from Neo4j metadata.

    Args:
        graph_id (str): The unique identifier for the graph to retrieve metadata for.

    Returns:
        Optional[str]: The subject type for the graph (e.g., 'math', 'science', 'english', 'history') or None if not found.
    """

    driver = get_driver()
    try:
        with driver.session() as session:
            result = session.run(
                """
                MATCH (m:GraphMetadata {graphId: $graph_id})
                RETURN m.subject as subject
            """,
                {"graph_id": graph_id},
            )

            record = result.single()
            if record and record["subject"]:
                subject = record["subject"].lower()
                logger.info(f"Retrieved subject for graph {graph_id}: {subject}")
                return subject
            else:
                logger.warning(
                    f"No subject metadata found for graph {graph_id}, using 'default'"
                )
                return None
    except Exception as e:
        logger.warning(
            f"Error retrieving subject for graph {graph_id}: {str(e)}, using 'default'"
        )
        return None
    finally:
        driver.close()


def store_graph_metadata(graph_id: str, subject: str):
    """
    Store graph metadata (subject type) in Neo4j.
    Creates or updates a GraphMetadata node for the graph.

    Args:
        graph_id (str): The unique identifier for the graph to store metadata for.
        subject (str): The subject type for the graph.
    """

    driver = get_driver()
    try:
        with driver.session() as session:
            session.run(
                """
                MERGE (m:GraphMetadata {graphId: $graph_id})
                SET m.subject = $subject
            """,
                {"graph_id": graph_id, "subject": subject.lower()},
            )
            logger.info(f"Stored metadata for graph {graph_id}: subject={subject}")
    except Exception as e:
        logger.error(f"Error storing metadata for graph {graph_id}: {str(e)}")
        raise
    finally:
        driver.close()


def ensure_center_based_structure(graph_id: str, neo4j_handler: Neo4jHandler):
    """
    Light post-processing (run once after all chunks): one center and connect orphans.
    No size manipulation is performed.

    Args:
        graph_id (str): The unique identifier for the graph to ensure center-based structure for.
        neo4j_handler (Neo4jHandler): The Neo4j handler for managing the database connection.
    """

    with neo4j_handler.driver.session() as session:
        r = session.run(
            """
            MATCH (c:Topic) WHERE c.graphId = $graph_id AND c.isCenter = true
            WITH count(c) AS cnt, collect(c)[0] AS one
            RETURN cnt, CASE WHEN cnt = 1 THEN elementId(one) ELSE null END AS center_id
        """,
            {"graph_id": graph_id},
        )
        row = r.single()
        count = row["cnt"] if row else 0
        center_id = row["center_id"] if row and row["center_id"] else None

        if count != 1:
            session.run(
                "MATCH (n) WHERE n.graphId = $graph_id SET n.isCenter = false",
                {"graph_id": graph_id},
            )
            pick = session.run(
                """
                MATCH (t:Topic) WHERE t.graphId = $graph_id
                WITH t ORDER BY size([(t)-[]-() | 1]) DESC LIMIT 1
                RETURN elementId(t) AS center_id
            """,
                {"graph_id": graph_id},
            ).single()
            if pick and pick["center_id"]:
                center_id = pick["center_id"]
                session.run(
                    "MATCH (c) WHERE elementId(c) = $cid SET c.isCenter = true",
                    {"cid": center_id},
                )

        if center_id:
            session.run(
                "MATCH (t:Topic) WHERE t.graphId = $gid AND elementId(t) <> $cid SET t.isCenter = false",
                {"gid": graph_id, "cid": center_id},
            )

        if center_id:
            reachable = session.run(
                """
                MATCH (center) WHERE elementId(center) = $cid
                OPTIONAL MATCH (center)-[*..15]-(r)
                WITH collect(DISTINCT elementId(r)) AS ids
                RETURN ids
            """,
                {"cid": center_id},
            ).single()
            ids = (
                {x for x in (reachable.get("ids") or []) if x} | {center_id}
                if reachable
                else {center_id}
            )
            session.run(
                """
                MATCH (center) WHERE elementId(center) = $cid
                MATCH (n) WHERE n.graphId = $gid AND n <> center AND NOT elementId(n) IN $ids
                MERGE (center)-[r:RELATED_TO]->(n) SET r.graphId = $gid
            """,
                {"cid": center_id, "gid": graph_id, "ids": list(ids)},
            )


def ensure_unique_named_nodes(graph_id: str, neo4j_handler: Neo4jHandler) -> int:
    """
    Merge duplicate named nodes across labels within a graph.
    Identity key: normalized(name) + graphId, regardless of label.
    Requires APOC (apoc.refactor.mergeNodes).

    Args:
        graph_id (str): The unique identifier for the graph to ensure unique named nodes for.
        neo4j_handler (Neo4jHandler): The Neo4j handler for managing the database connection.

    Returns:
        int: The number of groups of duplicate nodes that were merged.
    """

    with neo4j_handler.driver.session() as session:
        row = session.run(
            """
            MATCH (n)
            WHERE n.graphId = $gid
              AND n.name IS NOT NULL
              AND trim(toString(n.name)) <> ''
              AND NOT n:GraphMetadata
            WITH toLower(trim(toString(n.name))) AS norm, n
            ORDER BY elementId(n)
            WITH norm, collect(n) AS nodes
            WHERE size(nodes) > 1
            WITH norm, nodes, head([x IN nodes WHERE x.name IS NOT NULL | x.name]) AS canonical_name
            CALL apoc.refactor.mergeNodes(
                nodes,
                {mergeRels: true, properties: 'discard', produceSelfRel: false}
            ) YIELD node
            SET node.name = canonical_name, node.graphId = $gid
            RETURN count(*) AS mergedGroups
        """,
            {"gid": graph_id},
        ).single()
        return row["mergedGroups"] if row and row["mergedGroups"] is not None else 0


def classify_document_subject(text: str) -> str:
    """
    Classify the subject type of a document based on its content.

    Args:
        text (str): The text content of the document to classify.

    Returns:
        str: The classification of the text. One of 'math', 'science', 'english', 'history', or 'default' if classification is unclear.
    """

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OpenAI API key not found, defaulting to 'default' subject")
        return "default"

    openai.api_key = api_key

    # Use a small sample of text for classification (first 2000 chars)
    sample_text = text[:2000] if len(text) > 2000 else text

    prompt = f"""
    Analyze the following academic text and classify it into one of these subject categories:
    - math: Mathematics, algebra, calculus, geometry, statistics, formulas, theorems, proofs
    - science: Physics, chemistry, biology, natural sciences, experiments, theories, principles
    - english: Literature, language arts, writing, poetry, novels, literary devices, authors
    - history: Historical events, historical figures, past events, historical periods, historical documents
    
    Respond with ONLY one word: math, science, english, history, or default (if unclear).
    
    Text sample:
    {sample_text}
    """

    try:
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=10,
        )

        subject = response.choices[0].message.content.strip().lower()
        # Validate the response
        valid_subjects = ["math", "science", "english", "history", "default"]
        if subject not in valid_subjects:
            logger.warning(
                f"Invalid subject classification '{subject}', defaulting to 'default'"
            )
            return "default"

        logger.info(f"Document classified as subject: {subject}")
        return subject
    except Exception as e:
        logger.error(f"Error classifying document subject: {str(e)}")
        return "default"


def load_prompt_file(subject: str) -> str:
    """
    Load the appropriate prompt file based on subject type.

    Args:
        subject (str): The subject type to determine which prompt template to load (math, science, english, history, or default).

    Returns:
        str: The content of the prompt template file.
    """

    # Map subject to filename
    subject_map = {
        "math": "mathPrompt.txt",
        "science": "sciencePrompt.txt",
        "english": "englishPrompt.txt",
        "history": "historyPrompt.txt",
        "default": "basePrompt.txt",
    }

    filename = subject_map.get(subject.lower(), "basePrompt.txt")
    prompt_dir = os.path.join(os.path.dirname(__file__), "generate_cypher_prompts")
    filepath = os.path.join(prompt_dir, filename)

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            prompt_template = f.read()
        logger.info(f"Loaded prompt file: {filename} for subject: {subject}")
        return prompt_template
    except FileNotFoundError:
        logger.warning(f"Prompt file not found: {filepath}, using basePrompt.txt")
        # Fallback to basePrompt
        base_path = os.path.join(prompt_dir, "basePrompt.txt")
        try:
            with open(base_path, "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            logger.error(f"Base prompt file not found: {base_path}")
            raise ValueError(f"Could not load prompt file for subject: {subject}")
    except Exception as e:
        logger.error(f"Error loading prompt file {filepath}: {str(e)}")
        raise


def extract_center_name_from_chunk(first_chunk: str) -> Optional[str]:
    """
    Extract a single main-topic phrase from the first chunk of a document.
    Used so all chunks can MERGE the same center Topic.


    Args:
        first_chunk (str): The text of the first chunk of the document to analyze for center name extraction.

    Returns:
        Optional[str]: A short phrase representing the main topic or title of the document, or None if it cannot be determined.
    """

    if not first_chunk or not first_chunk.strip():
        return None
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OpenAI API key not found, cannot extract center name")
        return None
    openai.api_key = api_key
    sample = (first_chunk[:3000] + "...") if len(first_chunk) > 3000 else first_chunk
    try:
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "From the following text (first section of a document), output a single short phrase "
                        "that is the main topic or document title (e.g. 'Introduction to Artificial Intelligence' or 'Linear Algebra'). "
                        "Output only that phrase, no quotes or explanation.\n\n"
                        + sample
                    ),
                }
            ],
        )
        name = (response.choices[0].message.content or "").strip().strip("\"'")
        return name if name else None
    except Exception as e:
        logger.warning(f"Could not extract center name from first chunk: {e}")
        return None


async def chat_generate_json(
    chunks: List[str],
    global_schema: dict,
    graph_id: str,
    subject: str,
    batch_num: int,
    center_name: Optional[str] = None,
) -> Dict[str, List[Dict]]:
    """
    Generate structured JSON output from text chunks using subject-specific prompts.
    This function is designed to replace chat_generate_cypher for better structured output and more robust handling of LLM responses.

    Args:
        chunks (List[str]): List of text chunks to process
        global_schema (dict): The global schema to update with new labels and types
        graph_id (str): The graph ID
        subject (str): The subject type (math, science, english, history, or default) to determine which prompt template to use
        batch_num (int): The batch number for logging purposes
        center_name (Optional[str]): The name of the center topic to reuse.

    Returns:
        Dict: A dictionary with 'nodes' and 'relationships' keys containing lists of generated nodes and relationships:
        {
            "nodes": [
                {
                    "label": str,
                    "name": str,
                    "properties": dict
                }
            ],
            "relationships": [
                {
                    "source": str,
                    "target": str,
                    "type": str,
                    "properties": dict
                }
            ]
        }

    """

    # 1. Map the subject to your specific prompt files
    prompt_mapping = {
        "english": "generate_cypher_prompts/englishPrompt.txt",
        "history": "generate_cypher_prompts/historyPrompt.txt",
        "math": "generate_cypher_prompts/mathPrompt.txt",
        "science": "generate_cypher_prompts/sciencePrompt.txt",
        "default": "generate_cypher_prompts/basePrompt.txt",
    }

    filename = prompt_mapping.get(
        subject.lower(), "generate_cypher_prompts/basePrompt.txt"
    )

    # 2. Load the content of your existing prompt file
    try:
        with open(
            os.path.join(os.path.dirname(__file__), filename),
            "r",
            encoding="utf-8",
            errors="replace",
        ) as f:
            base_prompt_content = f.read()
    except FileNotFoundError:
        filename = prompt_mapping["default"]
        with open(
            os.path.join(os.path.dirname(__file__), filename),
            "r",
            encoding="utf-8",
            errors="replace",
        ) as f:
            base_prompt_content = f.read()

    combined_text = "\n\n".join(chunks)
    min_nodes = max(len(chunks), 10) * 10
    logger.info(
        f"Batch {batch_num + 1}: Generating JSON for {len(chunks)} chunks of text with subject '{subject}' and minimum expected nodes: {min_nodes}"
    )

    # 3. Inject the JSON requirement while keeping your structural rules
    # We strip the "Output: only raw cypher" part of your text files mentally
    # by appending a strong override at the end.
    instructions = base_prompt_content.replace("{graph_id}", graph_id)
    instructions = instructions.replace(
        "{schema_summary}", get_schema_summary(global_schema)
    )
    instructions = instructions.replace("{text}", "")

    # 3.5 Build center instruction: reuse one center by name (from first chunk) or define it in this chunk.
    if center_name and center_name.strip():
        center_instruction = (
            f"The center Topic is already defined. Use exactly this so the SAME node is reused: "
            f'MERGE (center:Topic {{name: "{center_name.strip()}", graphId: "{graph_id}"}}) '
            "ON CREATE SET center.topicID = apoc.create.uuid(), center.confidence = 0.5, center.isCenter = true "
            "ON MATCH SET center.isCenter = true. "
            "Then connect every new node in this chunk to center (directly or via nodes already linked to center)."
        )
    else:
        center_instruction = (
            "Define the single center Topic from the text (e.g. chapter or document title). "
            f'Use MERGE (center:Topic {{name: <your choice>, graphId: "{graph_id}"}}) '
            "ON CREATE SET center.topicID = apoc.create.uuid(), center.confidence = 0.5, center.isCenter = true "
            "ON MATCH SET center.isCenter = true. "
            "Match only on name and graphId so the same center is reused in later chunks. "
            "Connect all nodes in this chunk to center."
        )

    # Format the prompt template with graph_id, schema_summary, text, and center instruction
    instructions = instructions.replace("center_instruction", center_instruction)

    full_prompt = f"""
        OVERRIDE: Ignore any instruction to output Cypher. Output EXACTLY one JSON object that conforms to the following schema (no extra text, no markdown fences):

        Schema:
        {{
        "nodes": [ 
            {{
            "label": string,              // e.g. "Topic","Event","Figure","Concept","Location","Document","Definition","Cause","Consequence","Source"
            "name": string,               // REQUIRED for node types that need displayable text (Topic, Event, Figure, Concept, Location, Document). 1-6 words for names.
            "properties": {{              // flat dict of additional properties. MUST include "graphId": "{graph_id}"
                ...                        
            }}
            }}
        ],
        "relationships": [
            {{
            "source": string,            // name (string) of the source node
            "target": string,            // name (string) of the target node
            "type": string,              // relationship type (e.g., HAS_DEFINITION, INVOLVES_FIGURE)
            "properties": {{             // optional, must include "graphId": "{graph_id}"
                ...
            }}
            }}
        ],
        "metadata": {{
            "batch_num": {batch_num},
            "min_nodes_expected": {min_nodes}
        }}
        }}

        Rules:
        1) Output ONLY JSON (one top-level object). No explanation, no backticks, no extra keys.
        2) Every node and relationship MUST include 'graphId': "{graph_id}" in their properties.
        3) Do NOT include 'topicID' (the server assigns it); include 'confidence' numeric 0.0-1.0 when available.
        4) Do NOT deduplicate or prune: include EVERYTHING you can identify in the text. 
        5) ABSOLUTE RULE, MOST IMPORTANT:Aim for at least {min_nodes} nodes in this batch. Each node MUST have a valid relationship to at least one other node (no orphans).
        6) Ensure connectivity: prefer links to the center Topic where possible. If you can identify the center name, use it; otherwise set isCenter:true for the detected center.
        7) Names must be 1-6 words; if a node has only descriptive text use 'text' in properties and provide a short 'name' when possible.
        8) If uncertain about fields, prefer to include them rather than omit.

        Now, based on the template below (which preserves the original prompt details), produce the JSON object required above.

        Template (contextual instructions from file):
        {instructions}

        Text to analyze:
        {combined_text}
        """

    # 4. Send the prompt to GPT and parse the JSON response
    response = await async_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": full_prompt}],
        response_format={"type": "json_object"},
    )
    try:
        json_output = response.choices[0].message.content.strip()
        data = json.loads(json_output)
        logger.info(
            f"Batch {batch_num + 1}: Successfully received JSON output from LLM with {len(data.get('nodes', []))} nodes and {len(data.get('relationships', []))} relationships."
        )
        return data
    except json.JSONDecodeError as e:
        logger.error(f"Batch {batch_num + 1}: Failed to parse JSON output: {str(e)}")
        logger.debug(f"Batch {batch_num + 1}: Raw GPT output: {json_output}")
        # Return empty results on failure to parse
        return {"nodes": [], "relationships": []}


async def chat_generate_json_for_image(
    image: Dict,
    context_text: str,
    graph_id: str,
    subject: str,
    center_name: Optional[str] = None,
) -> Dict[str, List[Dict]]:
    """
    Generate structured JSON output from an embedded PDF image using GPT-4o vision.

    Sends the image as a base64 data-URI alongside nearby page text.
    Returns the same {"nodes": [...], "relationships": [...]} format as
    chat_generate_json() so results can be merged before a single bulk upsert.

    Args:
        image:        Dict from PDFParser.extract_images() — must have keys
                      'bytes' (bytes), 'ext' (str), 'page' (int).
        context_text: Page text near the image (used for spatial context).
        graph_id:     Target graph ID; tagged on every generated node.
        subject:      Subject type ('math', 'science', etc.) or 'default'.
        center_name:  The name of the center topic to reuse.

    Returns:
        Dict with 'nodes' and 'relationships' lists.
    """

    # 1. Load the image prompt template
    prompt_dir = os.path.join(os.path.dirname(__file__), "generate_cypher_prompts")
    image_prompt_path = os.path.join(prompt_dir, "imagePrompt.txt")
    try:
        with open(image_prompt_path, "r", encoding="utf-8") as f:
            instructions = f.read().replace("{graph_id}", graph_id)
    except FileNotFoundError:
        raise ValueError(f"imagePrompt.txt not found at {image_prompt_path}")

    # 2. Build center instruction (same pattern as chat_generate_json)
    if center_name:
        center_instruction = (
            f"The center Topic is already defined. Use exactly this so the SAME node is reused: "
            f'MERGE (center:Topic {{name: "{center_name.strip()}", graphId: "{graph_id}"}}) '
            "ON CREATE SET center.topicID = apoc.create.uuid(), center.confidence = 0.5, center.isCenter = true "
            "ON MATCH SET center.isCenter = true. "
            "Then connect every new node in this chunk to center (directly or via nodes already linked to center)."
        )
    else:
        center_instruction = (
            "Define the single center Topic from the image context (e.g. chapter or document title). "
            f'Use MERGE (center:Topic {{name: <your choice>, graphId: "{graph_id}"}}) '
            "ON CREATE SET center.topicID = apoc.create.uuid(), center.confidence = 0.5, center.isCenter = true "
            "ON MATCH SET center.isCenter = true. "
            "Match only on name and graphId so the same center is reused in later chunks. "
            "Connect all nodes in this chunk to center."
        )

    instructions = instructions.replace("center_instruction", center_instruction)

    # 3. Build the full prompt with JSON override instructions
    truncated_context = context_text[:800] if context_text else ""

    full_prompt = f"""
        {instructions}

        ---
        STRICT JSON OUTPUT INSTRUCTIONS:
        1. Ignore the instruction to "Output only raw Cypher". Output ONLY a JSON object.
        2. EVERY node must have a 'name' property.
        3. Ensure 'label' matches types (e.g., Topic, Event, Formula).
        4. Include 'properties' as a flat dictionary.

        JSON Structure:
        {{
        "nodes": [
            {{ "label": "Topic", "name": "...", "properties": {{ "confidence": 0.5, "description": "..." }} }}
        ],
        "relationships": [
            {{ "source": "Name A", "target": "Name B", "type": "CONNECTED_TO" }}
        ]
        }}

        Nearby page text for context:
        {truncated_context}
        """

    # 4. Encode the image as a base64 data-URI
    b64 = base64.b64encode(image["bytes"]).decode("utf-8")
    ext = image.get("ext", "png")
    media_type = f"image/{ext}"

    # 5. Send multimodal request to GPT-4o (vision-capable model)
    response = await async_client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": full_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{b64}"},
                    },
                ],
            }
        ],
        response_format={"type": "json_object"},
        max_tokens=2000,
    )

    try:
        json_output = response.choices[0].message.content.strip()
        data = json.loads(json_output)
        logger.info(
            f"Image page {image['page']}: Successfully received JSON with "
            f"{len(data.get('nodes', []))} nodes and {len(data.get('relationships', []))} relationships."
        )
        return data
    except json.JSONDecodeError as e:
        logger.error(
            f"Image page {image['page']}: Failed to parse JSON output: {str(e)}"
        )
        logger.debug(f"Image page {image['page']}: Raw GPT output: {json_output}")
        return {"nodes": [], "relationships": []}


@deprecated(
    "This function is being replaced by chat_generate_json which provides structured JSON output instead of raw Cypher."
)
def chat_generate_cypher(
    text: str,
    global_schema: dict,
    graph_id: str,
    subject: Optional[str] = None,
    center_name: Optional[str] = None,
) -> str:
    """
    Generate a Cypher query from text using subject-specific prompts.

    Args:
        text (str): The text content to process
        global_schema (dict): The current graph schema
        graph_id (str): The graph ID
        subject (Optional[str]): Optional subject type (math, science, english, history).
                                 If not provided, will try to retrieve from graph metadata or classify from text.
        center_name (Optional[str]): The name of the center topic to reuse.

    Returns:
        str: The generated Cypher query to create nodes and relationships in Neo4j based on the input text and subject-specific prompt.
    """

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables")

    openai.api_key = api_key
    schema_summary = get_schema_summary(global_schema)

    # Determine the subject type
    if not subject:
        # Try to get subject from graph metadata
        subject = get_graph_subject(graph_id)
        if not subject:
            # If no metadata exists, classify from text
            logger.info(
                f"No subject metadata found for graph {graph_id}, classifying from text"
            )
            subject = classify_document_subject(text)
            # Store the classified subject for future use
            try:
                store_graph_metadata(graph_id, subject)
            except Exception as e:
                logger.warning(f"Could not store subject metadata: {str(e)}")

    # Ensure subject is not None
    if not subject:
        subject = "default"

    # Load the appropriate prompt file
    try:
        prompt_template = load_prompt_file(subject)
    except Exception as e:
        logger.error(
            f"Error loading prompt file for subject '{subject}': {str(e)}, using default"
        )
        prompt_template = load_prompt_file("default")

    # Build center instruction: reuse one center by name (from first chunk) or define it in this chunk.
    if center_name and center_name.strip():
        center_instruction = (
            f"The center Topic is already defined. Use exactly this so the SAME node is reused: "
            f'MERGE (center:Topic {{name: "{center_name.strip()}", graphId: "{graph_id}"}}) '
            "ON CREATE SET center.topicID = apoc.create.uuid(), center.confidence = 0.5, center.isCenter = true "
            "ON MATCH SET center.isCenter = true. "
            "Then connect every new node in this chunk to center (directly or via nodes already linked to center)."
        )
    else:
        center_instruction = (
            "Define the single center Topic from the text (e.g. chapter or document title). "
            f'Use MERGE (center:Topic {{name: <your choice>, graphId: "{graph_id}"}}) '
            "ON CREATE SET center.topicID = apoc.create.uuid(), center.confidence = 0.5, center.isCenter = true "
            "ON MATCH SET center.isCenter = true. "
            "Match only on name and graphId so the same center is reused in later chunks. "
            "Connect all nodes in this chunk to center."
        )

    # Format the prompt template with graph_id, schema_summary, text, and center instruction
    prompt = prompt_template.format(
        graph_id=graph_id,
        schema_summary=schema_summary,
        text=text,
        center_instruction=center_instruction,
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


@deprecated(
    "This function is being replaced by chat_generate_json_for_image which provides structured JSON output instead of raw Cypher."
)
def chat_generate_cypher_for_image(
    image: Dict,
    context_text: str,
    global_schema: Dict,
    graph_id: str,
    subject: Optional[str] = 'default',
) -> Optional[str]:
    """
    Generate a Cypher query from an embedded PDF image using GPT-4o vision.

    Sends the image as a base64 data-URI alongside nearby page text and the
    current graph schema. Returns a raw Cypher string (may have code fence
    markers — caller should pass through remove_code_block_markers()).

    Args:
        image:        Dict from PDFParser.extract_images() — must have keys
                      'bytes' (bytes), 'ext' (str), 'page' (int).
        context_text: Page text near the image (used for spatial context).
        global_schema: Live graph schema dict with 'nodes' and 'relationships' sets.
        graph_id:     Target graph ID; tagged on every generated node.
        subject:      Subject type ('math', 'science', etc.) or 'default'.
    """
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables")
    openai.api_key = api_key

    b64 = base64.b64encode(image['bytes']).decode('utf-8')
    ext = image.get('ext', 'png')
    media_type = f"image/{ext}"

    prompt_dir = os.path.join(os.path.dirname(__file__), 'generate_cypher_prompts')
    image_prompt_path = os.path.join(prompt_dir, 'imagePrompt.txt')
    try:
        with open(image_prompt_path, 'r', encoding='utf-8') as f:
            system_prompt = f.read().format(graph_id=graph_id)
    except FileNotFoundError:
        raise ValueError(f"imagePrompt.txt not found at {image_prompt_path}")

    schema_summary = get_schema_summary(global_schema)
    user_text = (
        f"Image from page {image['page']}.\n"
        f"Nearby text context:\n{context_text[:800]}\n\n"
        f"Current graph schema:\n{schema_summary}\n\n"
        "Extract all entities, relationships, and facts visible in this image. "
        f"Return ONLY Cypher MERGE statements. "
        f"Tag every node and relationship with graphId: \"{graph_id}\"."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}},
            ],
        },
    ]

    try:
        response = openai.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            max_tokens=2000,
        )
        cypher_query = response.choices[0].message.content.strip()
        update_schema(cypher_query, global_schema)
        return cypher_query
    except Exception as e:
        logger.error(f"Error generating Cypher from image on page {image['page']}: {e}")
        raise


def get_relevant_graph_context(
    graph_id: str, user_query: str, max_nodes: int = 20
) -> str:
    """
    Get relevant graph context based on user query using semantic search.
    Returns a concise string representation of relevant nodes and their relationships.

    Args:
        graph_id (str): The unique identifier for the graph to search within.
        user_query (str): The user's question or statement to find relevant context for.
        max_nodes (int): The maximum number of relevant nodes to retrieve for context. Defaults to 20.

    Returns:
        str: A concise string representation of relevant graph context to include in the chatbot prompt.
    """

    driver = get_driver()
    try:
        # Use semantic search to find relevant nodes
        relevant_nodes = semantic_search_graph_nodes(
            graph_id, user_query, top_k=max_nodes
        )

        if not relevant_nodes:
            # Fallback to keyword search if semantic search fails
            node_ids = search_graph_nodes(graph_id, user_query)
            if not node_ids:
                return "No relevant information found in the knowledge graph."
            relevant_nodes = [(node_id, 0.0) for node_id in node_ids[:max_nodes]]

        # Get detailed information for relevant nodes
        node_ids_list = [node_id for node_id, _ in relevant_nodes]

        with driver.session() as session:
            # Fetch nodes with their relationships and related data
            result = session.run(
                """
                MATCH (n)
                WHERE elementId(n) IN $node_ids
                AND n.graphId = $graph_id
                WITH n, labels(n) as node_labels
                // Get related definitions
                OPTIONAL MATCH (n)-[:HAS_DEFINITION]->(d:Definition)
                WHERE d.graphId = $graph_id
                WITH n, node_labels, collect(DISTINCT d.text) as definitions
                // Get related examples
                OPTIONAL MATCH (n)-[:HAS_EXAMPLE]->(e:Example)
                WHERE e.graphId = $graph_id
                WITH n, node_labels, definitions, collect(DISTINCT e.text) as examples
                // Get related subtopics
                OPTIONAL MATCH (n)-[:HAS_SUBTOPIC]->(s:Subtopic)
                WHERE s.graphId = $graph_id
                WITH n, node_labels, definitions, examples, collect(DISTINCT s.name) as subtopics
                // Get connected topics
                OPTIONAL MATCH (n)-[r]-(connected)
                WHERE connected.graphId = $graph_id
                WITH n, node_labels, definitions, examples, subtopics, 
                     collect(DISTINCT {type: type(r), target: COALESCE(connected.name, connected.text, 'Unknown')}) as connections
                RETURN {
                    name: COALESCE(n.name, n.text, 'Unnamed'),
                    labels: node_labels,
                    text: n.text,
                    definitions: definitions,
                    examples: examples,
                    subtopics: subtopics,
                    connections: connections[0..5]  // Limit connections to avoid too much data
                } as node_info
                LIMIT $max_nodes
            """,
                {
                    "node_ids": node_ids_list,
                    "graph_id": graph_id,
                    "max_nodes": max_nodes,
                },
            )

            context_parts = []
            for record in result:
                node_info = record["node_info"]
                node_type = ", ".join(node_info.get("labels", []))
                name = node_info.get("name", "Unnamed")
                text = node_info.get("text", "")
                definitions = node_info.get("definitions", [])
                examples = node_info.get("examples", [])
                subtopics = node_info.get("subtopics", [])
                connections = node_info.get("connections", [])

                # Build concise representation
                node_str = f"{node_type}: {name}"
                if text and text != name:
                    # Limit text length
                    text_preview = text[:200] + "..." if len(text) > 200 else text
                    node_str += f"\n  Content: {text_preview}"
                if definitions:
                    defs_str = "; ".join(definitions[:2])  # Limit to 2 definitions
                    if len(definitions) > 2:
                        defs_str += "..."
                    node_str += f"\n  Definitions: {defs_str}"
                if examples:
                    ex_str = "; ".join(examples[:2])  # Limit to 2 examples
                    if len(examples) > 2:
                        ex_str += "..."
                    node_str += f"\n  Examples: {ex_str}"
                if subtopics:
                    node_str += f"\n  Subtopics: {', '.join(subtopics[:3])}"
                if connections:
                    conn_str = ", ".join(
                        [f"{c['type']} -> {c['target']}" for c in connections[:3]]
                    )
                    node_str += f"\n  Related: {conn_str}"

                context_parts.append(node_str)

            return (
                "\n\n".join(context_parts)
                if context_parts
                else "No relevant information found in the knowledge graph."
            )

    except Exception as e:
        logger.error(f"Error getting relevant graph context: {str(e)}")
        # Fallback to empty context
        return "Unable to retrieve graph context."
    finally:
        driver.close()


def chat_generate_conversation_response(user_prompt: str, graph_id: str) -> str:
    """
    Generate a natural language response to a user's prompt using relevant graph context and subject-specific prompts.

    Args:
        user_prompt (str): The user's question or statement to respond to.
        graph_id (str): The unique identifier for the graph to search within.

    Returns:
        str: The generated chatbot response.
    """

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables")

    openai.api_key = api_key

    # Get only relevant graph context instead of entire graph
    try:
        graph_context = get_relevant_graph_context(graph_id, user_prompt, max_nodes=15)
    except Exception as e:
        logger.warning(
            f"Error getting relevant context, using minimal context: {str(e)}"
        )
        graph_context = "Graph context unavailable."

    prompt = f"""
    You are a helpful learning assistant. 
    
    Goal: Generate a natural language text response valid to a user's question or statement referring to an academic subject. Analyze the relevant graph information
    provided below to answer the user's question. Use the information from the graph to provide accurate and helpful responses.
    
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
    - The output paragraphs must be relevant to the user's prompt and based on the graph content provided.
    - Use information only from the graph context provided below.
    - Ensure clarity and coherence in the response.

    Relevant Graph Information:
    {graph_context}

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


QUIZ_CLARIFY_FALLBACK = (
    "I can't explain that during the quiz without giving away the answer. "
    "Try asking what a specific word in the question means."
)


def requests_quiz_answer(student_question: str) -> bool:
    """Return whether a student is asking to select or reveal an answer."""
    question = student_question.lower()
    answer_request_patterns = (
        r"\b(?:what|which)\s+(?:is\s+)?(?:the\s+)?(?:answer|choice|option)\b",
        r"\bwhich\s+(?:one\s+)?(?:is\s+)?(?:right|correct)\b",
        r"\b(?:is|are|was|were)\s+(?:this|that|it|the\s+answer)(?:\s+statement)?\s+(?:correct|right|true|false)\b",
        r"\b[a-d][).]?\s+(?:is|are)\s+(?:correct|right)\b",
        r"\b(?:is|are)\s+[a-d][).]?\s+(?:correct|right)\b",
        r"\b(?:give|tell|reveal|show|hint)\b.*\b(?:answer|correct|right|choice|option)\b",
        r"\btrue\s+or\s+false\b",
    )
    return any(re.search(pattern, question) for pattern in answer_request_patterns)


def reveals_answer(reply: str, question: str, correct_answer: str) -> bool:
    """
    Check whether a clarification reply contains the correct answer's wording.

    Strips a leading choice letter ("A) ATP" -> "ATP") and looks for that text as whole words.
    Blocks True/False answers and direct option-letter selections explicitly.
    """

    choice = re.match(r"^([A-Da-d])[).]\s*(.+)$", correct_answer.strip())
    answer = choice.group(2) if choice else correct_answer.strip()
    choice_letter = choice.group(1).lower() if choice else None
    normalized_reply = reply.strip().lower()

    if answer.lower() in ("true", "false"):
        return bool(re.search(r"\b(?:true|false)\b", reply, re.IGNORECASE))

    if choice_letter:
        if normalized_reply in {choice_letter, f"{choice_letter}.", f"{choice_letter})"}:
            return True
        if re.search(rf"\b(?:answer|choice|option|it)\s*(?:is|:)?\s*{re.escape(choice_letter)}\b", reply, re.IGNORECASE):
            return True

    if len(answer) < 3:
        return False
    stem = re.split(r"(?:^|\s)[A-Da-d][).]\s", question, maxsplit=1)[0]
    pattern = re.compile(rf"\b{re.escape(answer)}(e?s)?\b", re.IGNORECASE)
    return bool(pattern.search(reply)) and not pattern.search(stem)


def quiz_clarify_response(question: str, student_question: str, correct_answer: str) -> str:
    """
    Answer a student's clarifying question during a quiz without revealing the answer.

    Unlike the chat assistant, this uses no graph context (which would pull in facts that answer
    the question) and never sends the correct answer to the model.

    Args:
        question (str): The quiz question, including its answer choices.
        student_question (str): What the student asked.
        correct_answer (str): The correct answer, used only to steer away from it.

    Returns:
        str: A short clarification, or a fixed refusal if the reply would reveal the answer.
    """

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables")
    openai.api_key = api_key

    if requests_quiz_answer(student_question):
        return QUIZ_CLARIFY_FALLBACK

    system = """You help a student understand terms while they take a quiz, without helping them answer it.
Rules:
- Never state, hint at, or imply which choice is correct. Never rule a choice in or out either: saying a choice is "not" what the question asks, or comes "before"/"after"/"instead of" something the question asks about, gives the answer away by elimination.
- Only give a short, general dictionary-style definition. Do not solve factual questions or connect an explanation to a quiz question.
- If the student asks whether a choice is right, wrong, or fits the question, decline in one sentence and offer to define a term instead.
- If explaining something would give the answer away, say you can't explain that one during the quiz.
- If the student asks for the answer or a hint, decline in one sentence and offer to explain a term.
- Reply in 2-4 sentences. Don't end with a question.

Examples (question: "What is the first stage of cellular respiration?"):
- Student: "Is the Krebs cycle the first stage?" Good: "I can't say whether a choice fits during the quiz, but I can explain what any term means." Bad: "The Krebs cycle comes after another stage."
- Student: "What is fermentation?" Good: "Fermentation is a way some cells break down sugar without oxygen." Bad: "Fermentation isn't part of the main pathway the question is about." """

    try:
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,
            messages=[
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": f"Student's clarification request: {student_question}",
                },
            ],
        )
        reply = response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Error generating quiz clarification: {str(e)}")
        raise

    # ponytail: only catches the answer's exact wording; paraphrases rely on the prompt above.
    if reveals_answer(reply, question, correct_answer):
        logger.info("Quiz clarification blocked: reply contained the correct answer")
        return QUIZ_CLARIFY_FALLBACK
    return reply


@deprecated(
    "Since we are moving towards structured JSON output, this function to remove code block markers is no longer needed. The new approach avoids raw Cypher output and directly generates structured data."
)
def remove_code_block_markers(text: str, language: str = "cypher") -> str:
    """
    Remove code block markers from the input text if they exist.

    Args:
        text (str): The input text that may contain code block markers.
        language (str, optional): The programming language for the code block. Defaults to "cypher".

    Returns:
        str: The text with code block markers removed.
    """

    lines = text.strip().split("\n")
    if lines and lines[0].startswith(f"```{language}"):
        lines = lines[1:]
    else:
        logging.warning("The input does not start with the expected code block marker.")
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    else:
        logging.warning("The input does not end with the expected code block marker.")
    cleaned_text = "\n".join(lines)
    return cleaned_text


def showGraph(graph_id: str) -> Dict[str, List[Dict]]:
    """
    Fetches all nodes and relationships for a given graph_id from Neo4j and returns them in a structured format suitable for visualization or further processing.

    Args:
        graph_id (str): The unique identifier for the graph to fetch data for.

    Returns:
        dict: A dictionary containing two keys:
        {
            "nodes": [
                {
                    "id": str,
                    "labels": [str]
                }
            ],
            "relationships": [
                {
                    "source": str,
                    "target": str,
                    "type": str,
                    "properties": dict
                }
            ]
        }
    """

    driver = get_driver()
    session = driver.session()

    try:
        # First, get all nodes with their properties for the specific graph_id
        nodes_result = session.run(
            """
            MATCH (n) 
            WHERE n.graphId = $graph_id AND NOT n:GraphMetadata
            RETURN n, elementId(n) as id
        """,
            {"graph_id": graph_id},
        )

        nodes = []
        node_id_map = {}  # To keep track of node IDs for relationships

        for record in nodes_result:
            node = record["n"]
            node_id = record["id"]
            node_data = {
                "id": str(node_id),  # Convert ID to string for JSON compatibility
                "labels": list(
                    node.labels
                ),  # Get node labels (Topic, Definition, etc.)
                "properties": dict(node),  # All node properties
            }
            nodes.append(node_data)
            node_id_map[node_id] = (
                len(nodes) - 1
            )  # Store index for relationship mapping

        # Then get all relationships for the specific graph_id
        rel_result = session.run(
            """
            MATCH (source)-[r]->(target)
            WHERE source.graphId = $graph_id AND target.graphId = $graph_id
              AND NOT source:GraphMetadata AND NOT target:GraphMetadata
            RETURN elementId(source) as source_id, elementId(target) as target_id, 
                   type(r) as type, properties(r) as properties
        """,
            {"graph_id": graph_id},
        )

        relationships = []
        for record in rel_result:
            rel_data = {
                "source": str(record["source_id"]),
                "target": str(record["target_id"]),
                "type": record["type"],
                "properties": record["properties"],
            }
            relationships.append(rel_data)

        return {"nodes": nodes, "relationships": relationships}

    except Exception as e:
        logger.error(f"Error fetching graph data: {str(e)}")
        raise

    finally:
        session.close()
        driver.close()


# Create driver function to get fresh connection
def get_driver() -> GraphDatabase.driver:
    """
    Creates a new Neo4j driver instance.

    Returns:
        GraphDatabase.driver: A new Neo4j driver instance connected to the database.
    """

    load_dotenv(ENV_PATH)  # Reload environment variables
    return GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    )


async def verify_user_answer(
    question: str, user_answer: str, correct_answer: str
) -> Tuple[bool, str, Optional[str]]:
    """
    Verifies a user's answer using OpenAI's GPT model, providing a score, feedback, and a potential follow-up question.

    Args:
        question (str): The original question posed to the user.
        user_answer (str): The answer provided by the user.
        correct_answer (str): The correct answer to the question for comparison.

    Returns:
        Tuple[bool, str, Optional[str]]: A tuple containing:
            - is_correct (bool): Whether the user's answer is considered correct (score >= 70).
            - feedback (str): Constructive feedback for the user based on their answer.
            - follow_up_question (Optional[str]): A follow-up question if the user's answer is below the correctness threshold, otherwise None.
    """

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
        completion = await async_client.chat.completions.create(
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
    "HAS_SUBTOPIC": lambda t, st: f"What are the subtopics of {t}? (e.g., {st})",
}


def get_random_question(session, existing_questions, graph_id) -> Optional[str]:
    """
    Generate a random natural language question based on a specific relationship type from the graph.

    Args:
        session: An active Neo4j session to run queries.
        existing_questions: A set of questions that have already been generated.
        graph_id: The unique identifier for the graph to fetch data from.

    Returns:
        Optional[str]: A new natural language question based on the graph data, or None if no unique question can be generated.
    """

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


def generate_questions(graph_id: str) -> List[str]:
    """
    Generate 5 unique natural language questions based on the graph data for a given graph_id.

    Args:
        graph_id (str): The unique identifier for the graph to fetch data from.

    Returns:
        List[str]: A list of 5 unique natural language questions based on the graph data.
    """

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


def get_random_question_with_answer(
    session: neo4j.Session, existing_questions: set, graph_id: str
) -> Optional[Tuple[str, str, str]]:
    """
    Generate a random natural language question based on a specific relationship type from the graph, ensuring it is unique compared to existing questions. Also retrieves the correct answer from the graph to be used for question-answer pairs.

    Args:
        session: An active Neo4j session to run queries.
        existing_questions: A set of already generated questions.
        graph_id: The unique identifier for the graph to fetch data from.

    Returns:
        Tuple[str, str, str]: A tuple containing the generated question, the correct answer, and the topic ID.
    """

    rel_types = list(RELATION_QUESTIONS.keys())
    random.shuffle(rel_types)

    for rel in rel_types:
        if rel == "HAS_DEFINITION":
            query = """
            MATCH (t:Topic)-[:HAS_DEFINITION]->(d:Definition)
            WHERE t.graphId = $graph_id AND d.graphId = $graph_id
            WITH t.name AS topic, COALESCE(t.topicID, elementId(t)) AS topicId, d.text AS definition, rand() AS r
            ORDER BY r LIMIT 1
            RETURN topic, topicId, definition
            """
        elif rel == "HAS_EXAMPLE":
            query = """
            MATCH (t:Topic)-[:HAS_EXAMPLE]->(e:Example)
            WHERE t.graphId = $graph_id AND e.graphId = $graph_id
            WITH t.name AS topic, COALESCE(t.topicID, elementId(t)) AS topicId, e.text AS example, rand() AS r
            ORDER BY r LIMIT 1
            RETURN topic, topicId, example
            """
        elif rel == "HAS_SUBTOPIC":
            query = """
            MATCH (t:Topic)-[:HAS_SUBTOPIC]->(st:Subtopic)
            WHERE t.graphId = $graph_id AND st.graphId = $graph_id
            WITH t.name AS topic, COALESCE(t.topicID, elementId(t)) AS topicId, st.name AS subtopic, rand() AS r
            ORDER BY r LIMIT 1
            RETURN topic, topicId, subtopic
            """
        else:
            continue

        result = session.run(query, {"graph_id": graph_id}).values()
        if result:
            topic, topic_id, detail = result[0]
            question = RELATION_QUESTIONS[rel](topic, detail)
            if question not in existing_questions:
                return (
                    question,
                    detail,
                    topic_id,
                )  # include answer and topic_id (or elementId as fallback)

    return None


def generate_questions_with_answers(graph_id: str) -> List[Dict]:
    """
    Generate 5 unique natural language questions along with their correct answers based on the graph data for a given graph_id.

    Args:
        graph_id (str): The unique identifier for the graph to fetch data from.

    Returns:
        List[Dict]: A list of dictionaries, each representing a generated question with its details.
    """

    driver = get_driver()
    try:
        with driver.session() as session:
            questions = []
            existing_questions = set()
            while len(questions) < 5:
                result = get_random_question_with_answer(
                    session, existing_questions, graph_id
                )
                if result:
                    question_text, answer, topic_id = result
                    existing_questions.add(question_text)

                    # Create a proper question object with conceptId
                    question_obj = {
                        "kind": "question",
                        "format": "open_ended",  # Legacy questions are open-ended
                        "id": str(uuid4()),
                        "text": question_text,
                        "correct_answer": answer,
                        "explanation": "",
                        "topic_id": topic_id,
                        "conceptId": topic_id,  # Add conceptId for frontend compatibility
                        "concept_id": topic_id,  # Add concept_id as alternative
                        "difficulty": "medium",
                    }
                    questions.append(question_obj)
                else:
                    break
            return questions
    finally:
        driver.close()

CONFIDENCE_DECAY_RATE = 0.05
CONFIDENCE_DECAY_INTERVAL_DAYS = 30


def calculate_decayed_confidence(
    confidence_score: float,
    last_practiced_at: int,
    current_time_ms: int,
) -> float:
    """Calculate confidence decay based on days since last practice."""

    if last_practiced_at is None:
        return confidence_score

    milliseconds_per_day = 24 * 60 * 60 * 1000

    days_elapsed = max(
        0,
        (current_time_ms - last_practiced_at) / milliseconds_per_day
    )

    decay_amount = (
        days_elapsed / CONFIDENCE_DECAY_INTERVAL_DAYS
    ) * CONFIDENCE_DECAY_RATE

    return max(0.0, min(1.0, confidence_score - decay_amount))

def get_user_progress(user_id: str, graph_id: str) -> Dict[str, float]:
    """
    Fetches a user's confidence scores for all nodes (topics and concepts) in a given graph.

    Args:
        user_id (str): The unique identifier for the user.
        graph_id (str): The unique identifier for the graph to fetch progress for.

    Returns:
        Dict[str, float]: A dictionary mapping concept_id (topicID or elementId) to confidence score:
        {
            "concept_id_1": confidence_score_1,
            "concept_id_2": confidence_score_2,
            ...
        }
    """

    if not user_id:
        return {}

    driver = get_driver()
    try:
        with driver.session() as session:
            result = session.run(
                """
                MATCH (u:User {id: $user_id})-[r:HAS_PROGRESS]->(n)
                WHERE n.graphId = $graph_id
                RETURN COALESCE(n.topicID, elementId(n)) as conceptId,
                    r.confidenceScore as score,
                    COALESCE(r.updatedAt, r.createdAt) as lastPracticedAt
            """,
                {"user_id": user_id, "graph_id": graph_id},
            )

            current_time_ms = int(time.time() * 1000)
            progress_dict = {
                record["conceptId"]: (
                    calculate_decayed_confidence(record["score"], record["lastPracticedAt"], current_time_ms,
                    )
                if record["score"] is not None
                else None
                )
                for record in result
            }
            logger.info(
                f"Fetched progress for user {user_id} on graph {graph_id}: {len(progress_dict)} topics found."
            )
            return progress_dict
    except Exception as e:
        logger.error(f"Error fetching user progress: {str(e)}")
        return {}
    finally:
        driver.close()


async def update_confidence_score(
    user_id: str, concept_id: str, is_correct: bool, is_retry: bool
):
    """
    Updates the confidence score for a user on a specific concept.
    Handles both topicID (for Topic nodes) and elementId (for other nodes).

    Args:
        user_id (str): The unique identifier for the user.
        concept_id (str): The unique identifier for the concept.
        is_correct (bool): Whether the user's answer was correct.
        is_retry (bool): Whether this is a retry attempt.
    """

    if not user_id or not concept_id:
        logger.warning(
            "Skipping confidence score update: missing user_id or concept_id."
        )
        return

    driver = get_driver()
    try:
        with driver.session() as session:
            # Check if concept_id looks like an elementId (contains colons like "4:uuid:123")
            is_element_id = ":" in concept_id

            if is_element_id:
                # Use elementId to find the node
                # First, find or create the node's progress tracking
                result = session.run(
                    """
                    MERGE (u:User {id: $user_id})
                    WITH u
                    MATCH (n)
                    WHERE elementId(n) = $concept_id
                    MERGE (u)-[r:HAS_PROGRESS]->(n)
                    ON CREATE SET r.confidenceScore = 0.5, r.createdAt = timestamp()
                    RETURN r.confidenceScore as score,
                        COALESCE(r.updatedAt, r.createdAt) as lastPracticedAt
                """,
                    {"user_id": user_id, "concept_id": concept_id},
                )
            else:
                # Use topicID to find/create Topic node
                result = session.run(
                    """
                    MERGE (u:User {id: $user_id})
                    MERGE (t:Topic {topicID: $concept_id})
                    MERGE (u)-[r:HAS_PROGRESS]->(t)
                    ON CREATE SET r.confidenceScore = 0.5, r.createdAt = timestamp()
                    RETURN r.confidenceScore as score,
                        COALESCE(r.updatedAt, r.createdAt) as lastPracticedAt
                """,
                    {"user_id": user_id, "concept_id": concept_id},
                )

            record = result.single()
            if not record:
                logger.error(f"Could not find/create node for concept_id: {concept_id}")
                return

            current_score = calculate_decayed_confidence(
                record["score"],
                record["lastPracticedAt"],
                int(time.time() * 1000),
            )

            # Update score
            if is_correct:
                current_score += 0.1 if not is_retry else 0.05
            else:
                current_score -= 0.1

            # Clamp score between 0 and 1
            new_score = max(0, min(1, current_score))

            # Save the new score
            if is_element_id:
                session.run(
                    """
                    MATCH (u:User {id: $user_id})-[r:HAS_PROGRESS]->(n)
                    WHERE elementId(n) = $concept_id
                    SET r.confidenceScore = $new_score, r.updatedAt = timestamp()
                """,
                    {
                        "user_id": user_id,
                        "concept_id": concept_id,
                        "new_score": new_score,
                    },
                )
            else:
                session.run(
                    """
                    MATCH (:User {id: $user_id})-[r:HAS_PROGRESS]->(:Topic {topicID: $concept_id})
                    SET r.confidenceScore = $new_score, r.updatedAt = timestamp()
                """,
                    {
                        "user_id": user_id,
                        "concept_id": concept_id,
                        "new_score": new_score,
                    },
                )

            logger.info(
                f"Updated confidence for user {user_id} on concept {concept_id} to {new_score}"
            )

    except Exception as e:
        logger.error(f"Error updating confidence score: {str(e)}")
        raise
    finally:
        driver.close()


def get_single_node_context(
    session: neo4j.Session,
    graph_id: str,
    used_nodes: set,
    confidence_dict: Dict[str, float] = None,
) -> dict:
    """
    Fetch a single node (of any type) with all its context and confidence score.
    Can fetch Topics, Definitions, Examples, Subtopics, and other node types.
    Prioritizes nodes with low confidence scores (< 0.5) if confidence_dict is provided.

    Args:
        session (neo4j.Session): An active Neo4j session to run queries.
        graph_id (str): The unique identifier for the graph to fetch data from.
        used_nodes (set): A set of node identifiers (topicID or elementId) that have already been used in questions to avoid repetition.
        confidence_dict (Dict[str, float], optional): A dictionary mapping topicID or elementId to confidence scores for the user.
    """

    # Query to get nodes of all types with their properties
    # This query gets Topics, Definitions, Examples, Subtopics, and other node types
    query = """
        MATCH (n)
        WHERE n.graphId = $graph_id
        AND (
            n:Topic OR n:Subtopic OR n:Definition OR n:Example OR 
            n:Source OR n:Application OR n:Event OR n:Figure OR 
            n:Location OR n:Concept OR n:Document OR n:Cause OR
            n:Equation OR n:Principle OR n:Theory OR n:Evidence OR
            n:Scientist OR n:Work OR n:Author OR n:LiteraryDevice OR
            n:Theme OR n:CriticalTheory OR n:Genre
        )
        AND (
            (n:Topic AND (n.name IS NOT NULL AND n.name <> "")) OR
            (n:Subtopic AND (n.name IS NOT NULL AND n.name <> "")) OR
            (n:Definition AND (n.text IS NOT NULL AND n.text <> "")) OR
            (n:Example AND (n.text IS NOT NULL AND n.text <> "")) OR
            (n.name IS NOT NULL AND n.name <> "") OR
            (n.text IS NOT NULL AND n.text <> "")
        )
        WITH n, labels(n) as node_labels
        // Get node identifier (name or text)
        WITH n, node_labels,
            COALESCE(n.name, n.text, elementId(n)) as node_identifier
        WHERE NOT node_identifier IN $used_nodes
        // Get related definitions if this is a Topic or Subtopic
        OPTIONAL MATCH (n)-[:HAS_DEFINITION]->(d:Definition)
        WHERE d.graphId = $graph_id
        WITH n, node_labels, node_identifier, collect(DISTINCT d.text) as definitions
        // Get related examples
        OPTIONAL MATCH (n)-[:HAS_EXAMPLE]->(e:Example)
        WHERE e.graphId = $graph_id
        WITH n, node_labels, node_identifier, definitions, collect(DISTINCT e.text) as examples
        // Get related subtopics if this is a Topic
        OPTIONAL MATCH (n)-[:HAS_SUBTOPIC]->(s:Subtopic)
        WHERE s.graphId = $graph_id
        WITH n, node_labels, node_identifier, definitions, examples, collect(DISTINCT s.name) as subtopics
        // Get parent topic if this is a Subtopic, Definition, or Example
        OPTIONAL MATCH (t:Topic)-[:HAS_SUBTOPIC|HAS_DEFINITION|HAS_EXAMPLE]->(n)
        WHERE t.graphId = $graph_id
        WITH n, node_labels, node_identifier, definitions, examples, subtopics, collect(DISTINCT t.name) as parent_topics
        // Get prerequisite concepts
        OPTIONAL MATCH (n)-[:HAS_PREREQUISITE]->(p)
        WHERE p.graphId = $graph_id
        WITH n, node_labels, node_identifier, definitions, examples, subtopics, parent_topics, collect(DISTINCT COALESCE(p.topicID, elementId(p))) as prerequisites
        RETURN {
            node_id: elementId(n),
            node_labels: node_labels,
            name: n.name,
            text: n.text,
            topicID: n.topicID,
            definitions: definitions,
            examples: examples,
            subtopics: subtopics,
            parent_topics: parent_topics,
            prerequisites: prerequisites,
            exposure_count: COALESCE(n.exposure_count, 0),
            node_identifier: node_identifier
        } as nodeInfo
    """

    result = session.run(query, {"graph_id": graph_id, "used_nodes": list(used_nodes)})
    nodes = list(result)

    if not nodes:
        return None

    PREREQUISITE_TRIGGER_THRESHOLD = 0.30
    PREREQUISITE_REVIEW_THRESHOLD = 0.50

    # # Prioritize concepts based on their confidence scores
    if confidence_dict:
        # Separate assessed weak, unassessed, and stronger concepts
        low_confidence_nodes = []
        unassessed_nodes = []
        other_nodes = []

        for record in nodes:
            info = record["nodeInfo"]

            concept_id = info.get("topicID") or info.get("node_id")

            confidence = confidence_dict.get(concept_id)

            if confidence is None:
                unassessed_nodes.append(record)
            elif confidence <= 0.5:
                low_confidence_nodes.append((record, confidence))
            else:
                other_nodes.append((record, confidence))

        # Priority 1: Select the weakest concept first
        if low_confidence_nodes:
            selected_record, lowest_confidence = min(
                low_confidence_nodes,
                key=lambda item: item[1]
            )

            # Check prerequisites only when confidence is below 30%
            if lowest_confidence < PREREQUISITE_TRIGGER_THRESHOLD:
                prerequisites = selected_record["nodeInfo"].get(
                    "prerequisites", []
                )
                prerequisite_candidates = []

                for record in nodes:
                    info = record["nodeInfo"]
                    concept_id = info.get("topicID") or info.get("node_id")
                    confidence = confidence_dict.get(concept_id)

                    if (
                        concept_id in prerequisites
                        and confidence is not None
                        and confidence <= PREREQUISITE_REVIEW_THRESHOLD
                    ):
                        prerequisite_candidates.append((record, confidence))

                # Prioritize the weakest prerequisite if one needs review
                if prerequisite_candidates:
                    selected_record = min(
                        prerequisite_candidates,
                        key=lambda item: item[1]
                    )[0]
        #priority 2: select unassessed topics after finished all weak ones
        elif unassessed_nodes:
            # Prioritize unassessed concepts with the most supporting context
            def richness_score(record):
                info = record["nodeInfo"]
                return (
                    len(info.get("definitions", []))
                    + len(info.get("examples", []))
                    + len(info.get("subtopics", []))
                    + int(bool(info.get("text")))
                    + int(bool(info.get("name")))
                )
            selected_record = max(
                unassessed_nodes,
                key=richness_score
            )

        #priority 3: select strongest topics (weakest ones first)
        elif other_nodes:
            selected_record = min(
                other_nodes, key = lambda item: item[1]
            )[0]
        else:
            return None
    else:
        # No confidence data: prioritize concepts with richer context
        nodes_with_richness = []
        for record in nodes:
            info = record["nodeInfo"]
            richness = (
                len(info.get("definitions", []))
                + len(info.get("examples", []))
                + len(info.get("subtopics", []))
            )
            # Boost richness for nodes with text content
            if info.get("text"):
                richness += 1
            if info.get("name"):
                richness += 1
            nodes_with_richness.append((record, richness))

        # Sort by richness and add some randomness
        nodes_with_richness.sort(key=lambda x: x[1], reverse=True)

        # Select the node with the highest richness score
        selected_record = nodes_with_richness[0][0]

    info = selected_record["nodeInfo"]

    # Get confidence using the same concept ID as progress tracking
    concept_id = info.get("topicID") or info.get("node_id")

    confidence = (
        confidence_dict.get(concept_id)
        if confidence_dict
        else None
    )
    # Format the context based on node type
    node_labels = info.get("node_labels", [])
    node_name = info.get("name") or info.get("text") or "Unknown"
    node_type = node_labels[0] if node_labels else "Node"

    section = [f"{node_type}: {node_name}"]

    # Add node's own text if it's a Definition or Example
    if info.get("text") and node_type in ["Definition", "Example"]:
        section.append(f"Content: {info['text']}")

    # Add parent topics if this is a Subtopic, Definition, or Example
    if info.get("parent_topics"):
        section.append("Related Topics:")
        section.extend(f"- {pt}" for pt in info["parent_topics"])

    if info.get("definitions"):
        section.append("Definitions:")
        section.extend(f"- {d}" for d in info["definitions"])

    if info.get("examples"):
        section.append("Examples:")
        section.extend(f"- {e}" for e in info["examples"])

    if info.get("subtopics"):
        section.append("Subtopics:")
        section.extend(f"- {s}" for s in info["subtopics"])

    # Always provide at least the node name/text as context
    context_text = "\n".join(section) if section else f"{node_type}: {node_name}"

    # Get node_id (elementId) which is always available as a unique identifier
    node_id = info.get("node_id")

    # If topic_id is None (non-Topic nodes), use node_id as the conceptId
    # This ensures all nodes have a consistent identifier for confidence tracking
    topic_id = info.get("topicID")
    concept_id = topic_id if topic_id else node_id

    return {
        "topic_name": node_name,  # Keep for compatibility
        "node_name": node_name,
        "node_type": node_type,
        "topic_id": topic_id,  # May be None for non-topic nodes
        "node_id": node_id,  # Always available - element ID from Neo4j
        "concept_id": concept_id,  # The ID to use for confidence tracking
        "context": context_text,
        "exposure_count": info.get("exposure_count", 0),
        "confidence_score": confidence,
        "node_identifier": info.get("node_identifier", node_name),
    }


# Keep the old function name for backward compatibility
@deprecated("Use get_single_node_context instead for more flexible node fetching")
def get_single_topic_context(
    session: neo4j.Session,
    graph_id: str,
    used_topics: set,
    confidence_dict: Dict[str, float] = None,
) -> dict:
    """
    Alias for get_single_node_context for backward compatibility

    Args:
        session (neo4j.Session): An active Neo4j session to run queries.
        graph_id (str): The unique identifier for the graph to fetch data from.
        used_topics (set): A set of topic identifiers that have already been used in questions to avoid repetition.
        confidence_dict (Dict[str, float], optional): A dictionary mapping topicID or elementId to confidence scores for the user.

    Returns:
        dict: A dictionary containing the context information for a single node (topic or other types) from the graph, including confidence score and exposure count:
        {
            "topic_name": str,
            "node_name": str,
            "node_type": str,
            "topic_id": str or None,
            "node_id": str,
            "concept_id": str,
            "context": str,
            "exposure_count": int,
            "confidence_score": float,
            "node_identifier": str
        }
    """
    return get_single_node_context(session, graph_id, used_topics, confidence_dict)


def select_question_type_by_confidence(
    confidence_score: float, randomize: bool = False
) -> Tuple[str, str]:
    """
    Select question type and difficulty based on confidence score:
    - Low confidence (0.0 - 0.4): True/False or basic MCQ
    - Medium confidence (0.4 - 0.7): More complex MCQ
    - High confidence (0.7 - 1.0): Complex MCQ

    If randomize=True, randomly selects between tf, mcq, and open_ended with random difficulty.

    Args:
        confidence_score (float): The confidence score for the topic (0.0 to 1.0).
        randomize (bool): Whether to randomize question type and difficulty instead of using confidence-based selection.

    Returns:
        Tuple of (question_type, difficulty_level)
    """

    if randomize:
        # Randomly select question type (33% each)
        question_types = ["tf", "mcq", "open_ended"]
        selected_type = random.choice(question_types)
        difficulty = random.choice(["basic", "medium", "complex"])
        return (selected_type, difficulty)

    # Original confidence-based logic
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


def update_topic_exposure(session: neo4j.Session, graph_id: str, topic_name: str):
    """
    Increment exposure count for a topic

    Args:
        session (neo4j.Session): An active Neo4j session to run queries.
        graph_id (str): The unique identifier for the graph to fetch data from.
        topic_name (str): The name of the topic to update.
    """

    query = """
        MATCH (t:Topic {name: $topic_name, graphId: $graph_id})
        SET t.exposure_count = COALESCE(t.exposure_count, 0) + 1
        RETURN t.exposure_count as new_count
        LIMIT 1
    """
    result = session.run(query, {"topic_name": topic_name, "graph_id": graph_id})
    records = list(result)
    if records:
        record = records[0]  # Get first record if multiple exist
        logger.info(
            f"Updated exposure count for '{topic_name}' to {record['new_count']}"
        )


def shuffle_mcq_options(options: List[str], correct_answer: str) -> Tuple[List[str], str]:
    """
    Shuffle "A) ..."-style MCQ options and return (relabeled options, new correct letter).
    The LLM tends to put the right answer at A; this spreads it across A-D.
    Returns the inputs unchanged if they aren't 4 lettered options with a valid answer letter.
    """
    letters = "ABCD"
    letter = (correct_answer or "").strip().upper()[:1]
    if len(options) != 4 or letter not in letters:
        return options, correct_answer
    texts = []
    for i, opt in enumerate(options):
        opt = opt.strip()
        if not opt.upper().startswith(f"{letters[i]})"):
            return options, correct_answer
        texts.append(opt[2:].strip())
    order = list(range(4))
    random.shuffle(order)
    shuffled = [texts[i] for i in order]
    new_letter = letters[order.index(letters.index(letter))]
    return [f"{letters[i]}) {t}" for i, t in enumerate(shuffled)], new_letter


def generate_langchain_questions(
    graph_id: str,
    num_questions: int = 5,
    progress_dict: Dict = None,
    question_type: Optional[str] = None,
) -> List[dict]:
    """
    Generate mixed questions using LangChain with confidence-based topic selection and difficulty.

    Args:
        graph_id: The graph to generate questions from
        num_questions: Number of questions to generate
        progress_dict: Dict mapping topicID to confidence score (0.0-1.0)
        question_type: Optional filter for question type ('mcq', 'tf', 'open_ended'). If None, randomly selects from all types.

    Returns:
        List[dict]: A list of generated questions with their details, including context and confidence scores
    """

    driver = get_driver()
    try:
        with driver.session() as session:
            llm = ChatOpenAI(
                temperature=0.7,
                model="gpt-4o-mini",
                api_key=os.getenv("OPENAI_API_KEY"),
            )
            used_topics = set()
            questions = []
            attempts = 0
            max_attempts = (
                num_questions * 3
            )  # Allow more attempts to ensure we get all questions

            # Track question types used in this quiz for balanced mixing
            question_types_used = {"mcq": 0, "tf": 0, "open_ended": 0}
            all_question_types = ["mcq", "tf", "open_ended"]

            # Convert progress_dict keys from conceptId to topicID if needed
            # Assuming progress_dict already uses topicID as keys
            confidence_dict = progress_dict if progress_dict else {}

            logger.info(
                f"Starting question generation with confidence data for {len(confidence_dict)} topics"
            )

            # Get all available nodes (not just topics) first
            node_result = session.run(
                """
                MATCH (n)
                WHERE n.graphId = $graph_id
                AND (
                    n:Topic OR n:Subtopic OR n:Definition OR n:Example OR 
                    n:Source OR n:Application OR n:Event OR n:Figure OR 
                    n:Location OR n:Concept OR n:Document OR n:Cause OR
                    n:Equation OR n:Principle OR n:Theory OR n:Evidence OR
                    n:Scientist OR n:Work OR n:Author OR n:LiteraryDevice OR
                    n:Theme OR n:CriticalTheory OR n:Genre
                )
                AND (
                    (n.name IS NOT NULL AND n.name <> "") OR
                    (n.text IS NOT NULL AND n.text <> "")
                )
                RETURN COALESCE(n.name, n.text, elementId(n)) as node_identifier
            """,
                {"graph_id": graph_id},
            )
            available_nodes = [record["node_identifier"] for record in node_result]

            if not available_nodes:
                logger.warning("No nodes found in graph")
                return []

            # question_type is reassigned to each question's type inside the loop, so keep the
            # requested type separately; otherwise "mixed" locks onto whatever question 1 was.
            requested_type = question_type
            # Different nodes about the same idea often produce the same question; skip repeats.
            seen_questions = set()

            while len(questions) < num_questions and attempts < max_attempts:
                attempts += 1

                # Reset used_nodes if we've used all nodes but still need questions
                if len(used_topics) == len(available_nodes):
                    logger.info("Resetting used nodes to generate more questions")
                    used_topics.clear()

                # Get node (of any type) with confidence-based prioritization
                topic_data = get_single_node_context(
                    session, graph_id, used_topics, confidence_dict
                )
                if not topic_data:
                    logger.warning(
                        f"Skipping iteration {attempts} due to no node data available"
                    )
                    # If we've tried many times and still no nodes, break
                    if attempts > max_attempts * 0.8:
                        logger.warning(
                            f"Stopping early after {attempts} attempts, generated {len(questions)}/{num_questions} questions"
                        )
                        break
                    continue  # Try again with a fresh node

                # Ensure context exists (should always have at least node name/text now)
                if not topic_data.get("context"):
                    topic_data["context"] = (
                        f"{topic_data.get('node_type', 'Node')}: {topic_data.get('node_name', 'Unknown')}"
                    )

                # Use node_identifier if available, otherwise use topic_name for compatibility
                node_identifier = topic_data.get("node_identifier") or topic_data.get(
                    "topic_name"
                )
                used_topics.add(node_identifier)

                # Select question type and difficulty
                # If question_type is specified, use it; otherwise ensure balanced mix
                if requested_type and requested_type in ["mcq", "tf", "open_ended"]:
                    # Use specified question type, randomize difficulty
                    selected_type = requested_type
                    difficulty = random.choice(["basic", "medium", "complex"])
                    logger.debug(f"Using specified question type: {selected_type}")
                else:
                    # For mixed mode, ensure balanced distribution of question types
                    # Strategy: For first 3 questions, guarantee one of each type
                    # After that, ensure balanced distribution
                    questions_generated = len(questions)

                    # Find which types haven't been used yet
                    unused_types = [
                        qt for qt in all_question_types if question_types_used[qt] == 0
                    ]

                    if questions_generated < 3:
                        # First 3 questions: MUST use a type that hasn't been used yet
                        if unused_types:
                            # Force selection from unused types only
                            selected_type = random.choice(unused_types)
                            logger.info(
                                f"Mixed mode (first 3, Q{questions_generated + 1}): forcing unused type {selected_type} (unused: {unused_types}, used: {[qt for qt in all_question_types if question_types_used[qt] > 0]})"
                            )
                        else:
                            # All types used in first 3 (shouldn't happen, but handle it)
                            min_count = min(question_types_used.values())
                            underrepresented_types = [
                                qt
                                for qt in all_question_types
                                if question_types_used[qt] == min_count
                            ]
                            selected_type = (
                                random.choice(underrepresented_types)
                                if underrepresented_types
                                else random.choice(all_question_types)
                            )
                            logger.warning(
                                f"Mixed mode (first 3, Q{questions_generated + 1}): all types used, selecting from underrepresented: {selected_type}"
                            )
                    else:
                        # After first 3, ensure balanced distribution
                        min_count = min(question_types_used.values())
                        max_count = max(question_types_used.values())

                        # Find types that are underrepresented (have the minimum count)
                        underrepresented_types = [
                            qt
                            for qt in all_question_types
                            if question_types_used[qt] == min_count
                        ]

                        # Always prefer underrepresented types to maintain balance
                        if len(underrepresented_types) > 0:
                            # If there's any imbalance, ALWAYS pick from underrepresented
                            if max_count > min_count:
                                # 100% chance to pick from underrepresented types when imbalanced
                                selected_type = random.choice(underrepresented_types)
                                logger.info(
                                    f"Mixed mode (Q{questions_generated + 1}): selected underrepresented {selected_type} (min={min_count}, max={max_count}, underrepresented: {underrepresented_types})"
                                )
                            else:
                                # Balanced, pick randomly from all
                                selected_type = random.choice(underrepresented_types)
                                logger.info(
                                    f"Mixed mode (Q{questions_generated + 1}): balanced selection {selected_type}"
                                )
                        else:
                            # Fallback (shouldn't happen)
                            selected_type = random.choice(all_question_types)
                            logger.warning(
                                f"Mixed mode (Q{questions_generated + 1}): fallback random selection {selected_type}"
                            )

                    # Randomize difficulty
                    difficulty = random.choice(["basic", "medium", "complex"])

                    # Track this question type BEFORE generating the question
                    question_types_used[selected_type] += 1
                    logger.info(
                        f"Mixed mode: selected {selected_type} (distribution after: mcq={question_types_used['mcq']}, tf={question_types_used['tf']}, open_ended={question_types_used['open_ended']})"
                    )

                question_type = (
                    selected_type  # Use the selected type for the rest of the function
                )

                node_name = topic_data.get("node_name") or topic_data.get(
                    "topic_name", "Unknown"
                )
                node_type = topic_data.get("node_type", "Node")

                #change
                confidence_score = topic_data["confidence_score"]

                confidence_display = (
                    f"{confidence_score:.2f}"
                    if confidence_score is not None
                    else "Unassessed"
                )

                logger.info(
                    f"{node_type}: {node_name}, Confidence: {confidence_display}, Type: {question_type}, Difficulty: {difficulty}"
                )

                # Update exposure count after selecting this node (only for Topics)
                if node_type == "Topic" and topic_data.get("topic_name"):
                    update_topic_exposure(session, graph_id, topic_data["topic_name"])

                if question_type == "open_ended":
                    # Open-ended questions with varying difficulty
                    if difficulty == "basic":
                        difficulty_text = "BASIC - Test recall and basic understanding. Ask for definitions, key terms, or straightforward explanations."
                    elif difficulty == "medium":
                        difficulty_text = "MEDIUM - Test application and comprehension. Ask for explanations of concepts, relationships, or how things work."
                    else:  # complex
                        difficulty_text = "COMPLEX - Test synthesis, evaluation, and mastery. Ask for analysis, comparisons, or critical thinking about the topic."

                    template = (
                        """Generate ONE open-ended question based on this academic content.

                                Content:
                                {context}

                                Difficulty: """
                        + difficulty_text
                        + """
                                Requirements:
                                - Ask a question that requires a written response (not yes/no or multiple choice)
                                - The question should test understanding, not just recall
                                - Provide a sample correct answer that demonstrates the expected depth
                                - Keep academic tone

                                Return the question in this exact JSON format (no other text):
                                {{
                                    "type": "open_ended",
                                    "question": "question text",
                                    "correct_answer": "sample correct answer",
                                    "explanation": "one sentence explanation",
                                    "options": []
                                }}
                                """
                    )
                elif question_type == "mcq":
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
                    # Models write true statements far more often; pick the answer here so quizzes are ~50/50.
                    tf_answer = random.choice(["T", "F"])
                    tf_rule = (
                        "The statement MUST be TRUE according to the content (correct_answer \"T\")"
                        if tf_answer == "T"
                        else "The statement MUST be FALSE: change one key fact from the content so it is clearly wrong (correct_answer \"F\")"
                    )
                    template = """Generate ONE true/false question based on this academic content.

                                Content:
                                {context}

                                Difficulty: BASIC - Test fundamental understanding
                                Requirements:
                                - __TF_RULE__
                                - Clear, unambiguous statement""".replace("__TF_RULE__", tf_rule) + """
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
                    if response_text.startswith("```json"):
                        response_text = response_text[7:]
                    if response_text.endswith("```"):
                        response_text = response_text[:-3]
                    response_text = response_text.strip()

                    node_name = topic_data.get("node_name") or topic_data.get(
                        "topic_name", "Unknown"
                    )
                    node_type = topic_data.get("node_type", "Node")
                    logger.info(
                        f"Generated {question_type} question for {node_type}: {node_name}"
                    )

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
                                "D) Missing option",
                            ]
                        q["options"], q["correct_answer"] = shuffle_mcq_options(
                            q["options"], q["correct_answer"]
                        )
                        question_text = question_text + "\n" + "\n".join(q["options"])
                    elif q["type"] == "open_ended":
                        # Open-ended questions don't need formatting, just use as-is
                        pass

                    question_key = re.sub(r"[^a-z0-9]+", " ", q["question"].lower()).strip()
                    if question_key in seen_questions:
                        logger.info(f"Skipping duplicate question: {q['question'][:80]}")
                        if not requested_type:
                            question_types_used[question_type] -= 1  # free the slot in the mix
                        continue
                    seen_questions.add(question_key)

                    # Get the concept_id for confidence tracking
                    # This is either the topicID (for Topic nodes) or elementId (for other nodes)
                    concept_id = topic_data.get("concept_id")

                    questions.append(
                        {
                            "kind": "question",
                            "format": q["type"],
                            "id": q["id"],
                            "text": question_text,
                            "correct_answer": q["correct_answer"],
                            "explanation": q["explanation"],
                            "topic_id": topic_data.get(
                                "topic_id"
                            ),  # May be None for non-topic nodes
                            "conceptId": concept_id,  # Use for confidence tracking
                            "concept_id": concept_id,  # Alternative field name
                            "concept_name": node_name,  # Saved with progress so it can always be labeled
                            "node_type": topic_data.get(
                                "node_type"
                            ),  # Include node type for frontend
                            "difficulty": difficulty,
                        }
                    )

                except json.JSONDecodeError as e:
                    logger.error(
                        f"Failed to parse JSON after {len(questions)} questions: {str(e)}"
                    )
                    logger.error(f"Raw response: {response_text}")
                    continue
                except Exception as e:
                    logger.error(
                        f"Error generating question after {len(questions)} questions: {str(e)}"
                    )
                    continue

            return questions

    except Exception as e:
        logger.error(f"Error in generate_langchain_questions: {str(e)}")
        raise
    finally:
        driver.close()


def search_graph_nodes(graph_id: str, query: str) -> List[str]:
    """
    Perform basic keyword search on graph nodes.
    Searches in node names, text, descriptions, and other text properties.

    Args:
        graph_id: The graph ID to search within
        query: Search query string

    Returns:
        List of node IDs (elementId) that match the query
    """

    driver = get_driver()
    try:
        with driver.session() as session:
            # Case-insensitive search across multiple properties
            # Use CASE WHEN to handle null values properly
            cypher_query = """
                MATCH (n)
                WHERE n.graphId = $graph_id
                AND (
                    (n.name IS NOT NULL AND toLower(toString(n.name)) CONTAINS toLower($query))
                    OR (n.text IS NOT NULL AND toLower(toString(n.text)) CONTAINS toLower($query))
                    OR (n.description IS NOT NULL AND toLower(toString(n.description)) CONTAINS toLower($query))
                    OR (n.explanation IS NOT NULL AND toLower(toString(n.explanation)) CONTAINS toLower($query))
                    OR (n.illustration IS NOT NULL AND toLower(toString(n.illustration)) CONTAINS toLower($query))
                    OR (n.topicID IS NOT NULL AND toLower(toString(n.topicID)) CONTAINS toLower($query))
                )
                RETURN elementId(n) as node_id, n.name as name, labels(n) as labels
                LIMIT 50
            """

            result = session.run(cypher_query, {"graph_id": graph_id, "query": query})

            node_ids = []
            for record in result:
                node_ids.append(record["node_id"])
                logger.debug(
                    f"Found matching node: {record.get('name', 'unnamed')} (ID: {record['node_id']})"
                )

            logger.info(
                f"Search for '{query}' in graph {graph_id}: found {len(node_ids)} nodes"
            )

            # If no results, try a simpler search that checks all string properties
            if len(node_ids) == 0:
                logger.info(
                    f"No results with property-specific search, trying broader search for '{query}'"
                )
                # Get all nodes and filter in Python for more flexibility
                all_nodes_query = """
                    MATCH (n)
                    WHERE n.graphId = $graph_id
                    RETURN elementId(n) as node_id, 
                           n.name as name, 
                           n.text as text,
                           n.topicID as topicID,
                           labels(n) as labels,
                           properties(n) as props
                    LIMIT 200
                """

                all_nodes_result = session.run(all_nodes_query, {"graph_id": graph_id})
                query_lower = query.lower()

                for record in all_nodes_result:
                    # Check all string properties
                    node_props = record.get("props", {})
                    found = False

                    for prop_value in node_props.values():
                        if prop_value and isinstance(prop_value, str):
                            if query_lower in str(prop_value).lower():
                                found = True
                                break

                    # Also check name, text, topicID directly
                    if not found:
                        if (
                            record.get("name")
                            and query_lower in str(record["name"]).lower()
                        ):
                            found = True
                        elif (
                            record.get("text")
                            and query_lower in str(record["text"]).lower()
                        ):
                            found = True
                        elif (
                            record.get("topicID")
                            and query_lower in str(record["topicID"]).lower()
                        ):
                            found = True

                    if found:
                        node_ids.append(record["node_id"])
                        logger.debug(
                            f"Found matching node (broad search): {record.get('name', 'unnamed')} (ID: {record['node_id']})"
                        )

                logger.info(
                    f"Broad search for '{query}': found {len(node_ids)} total nodes"
                )

            return node_ids
    except Exception as e:
        logger.error(f"Error in search_graph_nodes: {str(e)}")
        raise
    finally:
        driver.close()


def generate_embedding(text: str) -> List[float]:
    """
    Generate embedding vector for given text using OpenAI's embedding model.

    Args:
        text: Text to embed

    Returns:
        List of floats representing the embedding vector
    """

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OpenAI API key not found in environment variables")

    try:
        # Use OpenAI's text-embedding-3-small model (cheaper and fast)
        response = openai.embeddings.create(input=text, model="text-embedding-3-small")

        embedding = response.data[0].embedding
        logger.info(
            f"Generated embedding of length {len(embedding)} for text: {text[:50]}..."
        )

        return embedding
    except Exception as e:
        logger.error(f"Error generating embedding: {str(e)}")
        raise


def store_node_embeddings(graph_id: str):
    """
    Generate and store embeddings for all nodes in a graph.
    This should be called after PDF processing completes.

    Args:
        graph_id: The graph ID to process
    """

    driver = get_driver()
    try:
        with driver.session() as session:
            # Get all nodes that need embeddings
            result = session.run(
                """
                MATCH (n)
                WHERE n.graphId = $graph_id
                AND n.embedding IS NULL
                RETURN elementId(n) as node_id, 
                       n.name as name,
                       n.text as text,
                       n.description as description,
                       labels(n) as labels
            """,
                {"graph_id": graph_id},
            )

            nodes = list(result)
            logger.info(
                f"Processing embeddings for {len(nodes)} nodes in graph {graph_id}"
            )

            for record in nodes:
                node_id = record["node_id"]

                # Construct text to embed (combine available fields)
                text_parts = []
                if record.get("name"):
                    text_parts.append(str(record["name"]))
                if record.get("text"):
                    text_parts.append(str(record["text"]))
                if record.get("description"):
                    text_parts.append(str(record["description"]))
                if record.get("labels"):
                    text_parts.append(f"Type: {', '.join(record['labels'])}")

                if not text_parts:
                    logger.warning(f"Skipping node {node_id} - no text content found")
                    continue  # Skip nodes with no text content

                # Combine text parts with spaces (more natural for embeddings)
                combined_text = " ".join(text_parts)

                try:
                    # Generate embedding
                    embedding = generate_embedding(combined_text)

                    # Store embedding in Neo4j as a list
                    session.run(
                        """
                        MATCH (n)
                        WHERE elementId(n) = $node_id AND n.graphId = $graph_id
                        SET n.embedding = $embedding
                    """,
                        {
                            "node_id": node_id,
                            "graph_id": graph_id,
                            "embedding": embedding,
                        },
                    )

                    logger.info(
                        f"Stored embedding for node {node_id} (name: {record.get('name', 'unnamed')})"
                    )
                except Exception as e:
                    logger.error(
                        f"Error generating/storing embedding for node {node_id}: {str(e)}"
                    )
                    continue  # Continue with next node if this one fails

            logger.info(f"Completed embedding generation for graph {graph_id}")

    except Exception as e:
        logger.error(f"Error storing node embeddings: {str(e)}")
        raise
    finally:
        driver.close()


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate cosine similarity between two vectors.

    Args:
        vec1 (List[float]): First vector
        vec2 (List[float]): Second vector

    Returns:
        float: Cosine similarity score between -1 and 1
    """

    vec1_arr = np.array(vec1)
    vec2_arr = np.array(vec2)

    dot_product = np.dot(vec1_arr, vec2_arr)
    norm1 = np.linalg.norm(vec1_arr)
    norm2 = np.linalg.norm(vec2_arr)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return float(dot_product / (norm1 * norm2))


def semantic_search_graph_nodes(
    graph_id: str, query: str, top_k: int = 10
) -> List[Tuple[str, float]]:
    """
    Perform semantic search using embeddings.
    Automatically generates embeddings if they don't exist.

    Args:
        graph_id (str): The graph ID to search within
        query (str): Search query string
        top_k (int): Number of top results to return

    Returns:
        List of tuples (node_id, similarity_score) sorted by relevance
    """

    driver = get_driver()
    try:
        with driver.session() as session:
            # First, check if any nodes have embeddings
            embedding_check = session.run(
                """
                MATCH (n)
                WHERE n.graphId = $graph_id
                RETURN count(n) as total_nodes,
                       count(n.embedding) as nodes_with_embeddings
            """,
                {"graph_id": graph_id},
            )

            check_record = embedding_check.single()
            total_nodes = check_record["total_nodes"] if check_record else 0
            nodes_with_embeddings = (
                check_record["nodes_with_embeddings"] if check_record else 0
            )

            # If no embeddings exist, generate them automatically
            if nodes_with_embeddings == 0 and total_nodes > 0:
                logger.info(
                    f"No embeddings found for graph {graph_id}. Generating embeddings for {total_nodes} nodes..."
                )
                driver.close()  # Close current connection
                store_node_embeddings(graph_id)  # This will create a new connection
                driver = get_driver()  # Reopen connection
                logger.info("Embeddings generated. Proceeding with semantic search...")

        # Generate embedding for search query
        query_embedding = generate_embedding(query)

        with driver.session() as session:
            # Get all nodes with embeddings
            result = session.run(
                """
                MATCH (n)
                WHERE n.graphId = $graph_id
                AND n.embedding IS NOT NULL
                RETURN elementId(n) as node_id, 
                       n.embedding as embedding,
                       n.name as name,
                       labels(n) as labels
            """,
                {"graph_id": graph_id},
            )

            # Calculate similarity for each node
            similarities = []
            nodes_with_embeddings = 0
            for record in result:
                node_id = record["node_id"]
                node_embedding = record["embedding"]

                # Handle case where embedding might be stored as a string or in wrong format
                if node_embedding is None:
                    logger.warning(f"Node {node_id} has null embedding, skipping")
                    continue

                # Convert to list if it's stored as a string or other format
                if isinstance(node_embedding, str):
                    try:
                        import json

                        node_embedding = json.loads(node_embedding)
                    except Exception as _:
                        logger.warning(
                            f"Node {node_id} has invalid embedding format, skipping"
                        )
                        continue

                # Ensure embedding is a list of floats
                if not isinstance(node_embedding, list):
                    logger.warning(f"Node {node_id} embedding is not a list, skipping")
                    continue

                # Validate embedding dimensions match
                if len(node_embedding) != len(query_embedding):
                    logger.warning(
                        f"Node {node_id} embedding dimension mismatch ({len(node_embedding)} vs {len(query_embedding)}), skipping"
                    )
                    continue

                try:
                    similarity = cosine_similarity(query_embedding, node_embedding)
                    similarities.append((node_id, similarity))
                    nodes_with_embeddings += 1
                    logger.debug(
                        f"Node {record.get('name', 'unnamed')}: similarity = {similarity:.3f}"
                    )
                except Exception as e:
                    logger.warning(
                        f"Error calculating similarity for node {node_id}: {str(e)}"
                    )
                    continue

            # Sort by similarity (descending) and get top_k
            similarities.sort(key=lambda x: x[1], reverse=True)
            top_results = similarities[:top_k]

            logger.info(
                f"Semantic search for '{query}': found {nodes_with_embeddings} nodes with embeddings, returning top {len(top_results)}"
            )

            return top_results

    except Exception as e:
        logger.error(f"Error in semantic_search_graph_nodes: {str(e)}")
        raise
    finally:
        driver.close()
