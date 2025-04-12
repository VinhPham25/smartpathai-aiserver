from neo4j import GraphDatabase
class Neo4jHandler:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def execute_cypher(self, cypher_query):
        with self.driver.session() as session:
            result = session.run(cypher_query)
            return result
    
    def clear_graph(self):
        """
        Deletes all nodes and relationships in the Neo4j database.
        """
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")