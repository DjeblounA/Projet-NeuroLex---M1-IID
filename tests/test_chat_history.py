import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from chat_history import ChatHistoryStore


class ChatHistoryStoreTests(unittest.TestCase):
    def test_conversations_and_messages_persist_between_store_instances(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "history.sqlite3"
            store = ChatHistoryStore(database)
            conversation_id = store.create_conversation()
            store.save_message(
                conversation_id,
                {"role": "user", "content": "Question de test"},
            )
            store.save_message(
                conversation_id,
                {
                    "role": "assistant",
                    "content": "Réponse [1]",
                    "sources": [{"citation": 1, "source": "doc.pdf"}],
                },
            )

            reopened_store = ChatHistoryStore(database)

            self.assertEqual(
                reopened_store.load_messages(conversation_id),
                [
                    {
                        "role": "user",
                        "content": "Question de test",
                        "sources": [],
                        "error": False,
                    },
                    {
                        "role": "assistant",
                        "content": "Réponse [1]",
                        "sources": [{"citation": 1, "source": "doc.pdf"}],
                        "error": False,
                    },
                ],
            )
            self.assertEqual(
                reopened_store.list_conversations()[0]["title"],
                "Question de test",
            )

    def test_save_rejects_unknown_roles_and_conversations(self):
        with TemporaryDirectory() as directory:
            store = ChatHistoryStore(Path(directory) / "history.sqlite3")
            conversation_id = store.create_conversation()

            with self.assertRaises(ValueError):
                store.save_message(
                    conversation_id,
                    {"role": "system", "content": "Interdit"},
                )
            with self.assertRaises(KeyError):
                store.save_message(
                    "unknown",
                    {"role": "user", "content": "Question"},
                )


if __name__ == "__main__":
    unittest.main()
