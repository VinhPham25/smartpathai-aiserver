import asyncio
import sys
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api


class MockNeo4jResult:
    def single(self):
        return {"node_count": 1}


class MockNeo4jSession:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def run(self, *_args, **_kwargs):
        return MockNeo4jResult()


class MockNeo4jDriver:
    def session(self):
        return MockNeo4jSession()

    def close(self):
        pass


class MongoProgressSelectionTests(unittest.TestCase):
    def test_answer_verification_does_not_write_legacy_neo4j_confidence(self):
        request = api.VerifyAnswerRequest(
            userId='user1', conceptId='topic1', isRetry=False,
            question='Pick A', userAnswer='A', correctAnswer='A',
        )
        with patch.object(api, 'verify_user_answer', new=AsyncMock(return_value=(True, 'Correct', None))), \
             patch('helpers.get_driver', side_effect=AssertionError('Unexpected Neo4j confidence write')) as driver:
            response = asyncio.run(api.verify_answer(request))
        self.assertEqual(response.status_code, 200)
        driver.assert_not_called()

    def test_quiz_generation_uses_progress_supplied_by_mongo_service(self):
        progress = {"topic-id": 0.2, "neo4j-node-id": 0.8}
        with patch.object(api, "get_driver", return_value=MockNeo4jDriver()), patch.object(
            api, "generate_langchain_questions", return_value=[]
        ) as generate_questions:
            api.get_questions(
                "graph-id",
                user_id="authenticated-user",
                mongo_progress=progress,
                length=5,
                use_langchain=True,
                question_type=None,
                format=None,
            )

        self.assertEqual(generate_questions.call_args.kwargs["progress_dict"], progress)
        self.assertEqual(generate_questions.call_args.kwargs["num_questions"], 5)


if __name__ == "__main__":
    unittest.main()
