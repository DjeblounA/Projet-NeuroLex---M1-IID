import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parents[1] / "app.py"


class FrontendTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.history_path = Path(self.temp_dir.name) / "chat_history.sqlite3"
        self.history_path_patch = patch(
            "chat_history.HISTORY_DB_PATH", self.history_path
        )
        self.history_path_patch.start()
        self.addCleanup(self.history_path_patch.stop)

    def test_chat_sends_question_and_k_and_renders_sources(self):
        app = AppTest.from_file(str(APP_FILE)).run()
        payload = {
            "reponse": "Réponse de test [1]",
            "sources": [
                {
                    "citation": 1,
                    "id": "S09-000000",
                    "score": 0.81,
                    "source": "Convention.pdf",
                    "texte": "Extrait de la source.",
                    "metadata": {"page": "2", "page_end": "3"},
                }
            ],
        }

        with patch("httpx.post") as post:
            post.return_value.json.return_value = payload
            app.chat_input[0].set_value("Question de test").run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(
            post.call_args.args[0],
            "http://127.0.0.1:8000/chat",
        )
        self.assertEqual(
            post.call_args.kwargs["json"],
            {"question": "Question de test", "k": 4},
        )
        self.assertEqual([item.label for item in app.expander], ["Sources (1)"])
        self.assertEqual(
            app.session_state["messages"][-1]["content"],
            "Réponse de test [1]",
        )
        self.assertEqual(
            [message["content"] for message in app.session_state["messages"]],
            ["Question de test", "Réponse de test [1]"],
        )
        reopened_app = AppTest.from_file(str(APP_FILE)).run()
        self.assertEqual(
            [message["content"] for message in reopened_app.session_state["messages"]],
            ["Question de test", "Réponse de test [1]"],
        )

    def test_chat_analysis_history_and_required_k_slider_are_visible(self):
        app = AppTest.from_file(str(APP_FILE)).run()

        self.assertEqual(app.title[0].value, "IA générative et droit d’auteur")
        self.assertEqual(
            [tab.label for tab in app.tabs],
            ["Conversation", "Analyse"],
        )
        self.assertEqual(app.slider[0].label, "Passages à fournir (k)")
        self.assertEqual(app.selectbox[0].label, "Conversations enregistrées")
        self.assertTrue(
            any(button.label == "＋ Nouvelle conversation" for button in app.button)
        )
        self.assertEqual(len(app.text_input), 0)

    def test_api_connection_error_is_shown_in_the_chat(self):
        app = AppTest.from_file(str(APP_FILE)).run()

        with patch("httpx.post", side_effect=httpx.ConnectError("offline")):
            app.chat_input[0].set_value("Question de test").run()

        self.assertEqual(len(app.exception), 0)
        self.assertTrue(
            any("L'API est inaccessible" in error.value for error in app.error)
        )


if __name__ == "__main__":
    unittest.main()
