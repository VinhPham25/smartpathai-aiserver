import logging
import uuid
from typing import List

from neo4j import GraphDatabase

logger = logging.getLogger(__name__)


class Neo4jHandler:
    def __init__(self, uri: str, user: str, password: str):
        """
        Initialize the Neo4j handler with connection details.

        Args:
            uri (str): The URI of the Neo4j database.
            user (str): The username for authentication.
            password (str): The password for authentication.
        """

        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        """
        Close the connection to the Neo4j database.
        """

        self.driver.close()

    def bulk_upsert_graph(
        self, nodes: List[dict], relationships: List[dict], graph_id: str
    ):
        """
        Bulk upsert nodes and relationships into Neo4j using APOC procedures.

        Args:
            nodes: List of node dicts with keys 'name', 'label', and optional 'properties'.
            relationships: List of relationship dicts with keys 'source', 'target', and 'type'.
            graph_id: A unique identifier for the graph to namespace nodes and relationships.
        """

        logger.info(
            f"Filtering and preparing {len(nodes)} nodes and {len(relationships)} relationships for Neo4j upsert."
        )

        # FILTER: Remove any nodes that don't have a name or label to prevent Neo4j crashes
        valid_nodes = [n for n in nodes if n.get("name") and n.get("label")]

        # Ensure properties is always a dict and contains graphId
        for n in valid_nodes:
            if "properties" not in n or not isinstance(n["properties"], dict):
                n["properties"] = {}
            # topicID is always generated here, never taken from the LLM: it echoes the
            # prompt's "apoc.create.uuid()" as a literal string or reuses example ids.
            # Only applied on create (apoc.merge.node onCreate), so existing ids are kept.
            if n["label"] == "Topic" or "topicID" in n["properties"]:
                n["properties"]["topicID"] = str(uuid.uuid4())

        valid_names = {n["name"] for n in valid_nodes}

        # FILTER: Only keep relationships where both source and target exist in our node list
        valid_rels = [
            r
            for r in relationships
            if r.get("source") in valid_names and r.get("target") in valid_names
        ]

        logger.info(
            f"After filtering, {len(valid_nodes)} valid nodes and {len(valid_rels)} valid relationships will be upserted into Neo4j."
        )

        with self.driver.session() as session:
            # Batch Create Nodes
            session.run(
                """
                UNWIND $nodes AS row
                CALL apoc.merge.node([row.label], {name: row.name, graphId: $gid}, row.properties, {}) 
                YIELD node RETURN count(node)
            """,
                nodes=valid_nodes,
                gid=graph_id,
            )

            # Batch Create Relationships
            session.run(
                """
                UNWIND $rels AS row
                MATCH (source {name: row.source, graphId: $gid})
                MATCH (target {name: row.target, graphId: $gid})
                CALL apoc.merge.relationship(source, row.type, {graphId: $gid}, {}, target, {})
                YIELD rel RETURN count(rel)
            """,
                rels=valid_rels,
                gid=graph_id,
            )
