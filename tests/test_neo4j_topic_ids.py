import uuid
from unittest.mock import MagicMock

from Neo4jHandler import Neo4jHandler


def test_bulk_upsert_assigns_real_unique_topic_ids():
    handler = Neo4jHandler.__new__(Neo4jHandler)
    handler.driver = MagicMock()
    session = handler.driver.session.return_value.__enter__.return_value

    nodes = [
        {"name": "A", "label": "Topic", "properties": {"topicID": "apoc.create.uuid()"}},
        {"name": "B", "label": "Topic", "properties": {"topicID": "apoc.create.uuid()"}},
        {"name": "C", "label": "Topic"},
        {"name": "D", "label": "Concept", "properties": {"topicID": "apoc.create.uuid()"}},
        {"name": "E", "label": "Definition", "properties": {}},
    ]
    handler.bulk_upsert_graph(nodes, [], "g1")

    sent = session.run.call_args_list[0].kwargs["nodes"]
    ids = [n["properties"]["topicID"] for n in sent if "topicID" in n["properties"]]
    assert len(ids) == 4
    assert len(set(ids)) == 4
    for i in ids:
        assert str(uuid.UUID(i)) == i
    assert "topicID" not in sent[4]["properties"]
