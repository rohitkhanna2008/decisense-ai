import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import APIConnectionError, APIStatusError
from streamlit.testing.v1 import AppTest

from src.chatbot import dashboard_context, generate_answer, local_answer

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


class ChatbotTests(unittest.TestCase):
    def setUp(self):
        self.context = dashboard_context(150, 117, 31.4, 65.4, 96.0)

    def test_local_answers_use_current_context_and_limitations(self):
        self.assertIn("117 of 150", local_answer("Why the breaches?", self.context))
        self.assertIn("synthetic", local_answer("Model accuracy?", self.context))
        self.assertIn("server", local_answer("Audio privacy?", self.context))
        empty = dashboard_context(0, 0, 0, 0, 0)
        self.assertIn("No synthetic logs", local_answer("Sleep score?", empty))
        self.assertIn("local guide", local_answer("Unrelated question", self.context))

    @patch("openai.OpenAI")
    def test_deepseek_request_is_bounded_and_uses_correct_endpoint(self, client):
        api = client.return_value.__enter__.return_value
        api.chat.completions.create.return_value.choices = [SimpleNamespace(
            message=SimpleNamespace(content="  Answer  "), finish_reason="stop")]
        self.assertEqual(generate_answer("Why?", self.context, [], "test-key"), "Answer")
        self.assertEqual(client.call_args.kwargs["base_url"], "https://api.deepseek.com")
        args = api.chat.completions.create.call_args.kwargs
        self.assertEqual(args["model"], "deepseek-flash")
        self.assertEqual(args["messages"][-1], {"role": "user", "content": "Why?"})
        self.assertEqual(args["messages"][0]["role"], "system")
        self.assertNotIn("test-key", str(args))

    @patch("openai.OpenAI")
    def test_incomplete_deepseek_response_is_rejected(self, client):
        api = client.return_value.__enter__.return_value
        api.chat.completions.create.return_value.choices = [SimpleNamespace(
            message=SimpleNamespace(content="Partial"), finish_reason="length")]
        with self.assertRaisesRegex(ValueError, "AI response unavailable"):
            generate_answer("Why?", self.context, [], "test-key")

    @patch("openai.OpenAI")
    def test_provider_errors_are_actionable_and_do_not_leak_secrets(self, client):
        api = client.return_value.__enter__.return_value
        request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        for status, hint in ((401, "API key"), (402, "balance"), (429, "rate limit")):
            with self.subTest(status=status):
                api.chat.completions.create.side_effect = APIStatusError(
                    "secret provider message", response=httpx.Response(status, request=request), body=None)
                with self.assertRaises(ValueError) as caught:
                    generate_answer("Why?", self.context, [], "test-secret")
                self.assertIn(str(status), str(caught.exception))
                self.assertIn(hint, str(caught.exception))
                self.assertNotIn("secret", str(caught.exception))
        api.chat.completions.create.side_effect = APIConnectionError(request=request)
        with self.assertRaisesRegex(ValueError, "Could not connect"):
            generate_answer("Why?", self.context, [], "test-secret")

    def test_local_chat_in_streamlit(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            at = AppTest.from_file(APP_PATH, default_timeout=30).run()
            question = next(t for t in at.text_input if t.label == "Ask about the dashboard")
            question.set_value("Why are there breaches?")
            next(b for b in at.button if b.label == "Send question").click().run()
            self.assertEqual(len(at.exception), 0)
            self.assertIn("117 of 150", at.session_state["decisense_chat"][-1]["content"])
            self.assertEqual(at.session_state["decisense_chat"][-1]["mode"], "Local guide")
            next(b for b in at.button if b.label == "Clear chat").click().run()
            self.assertEqual(at.session_state["decisense_chat"], [])

    @patch("src.chatbot.generate_answer", side_effect=ValueError("AI response unavailable."))
    def test_ai_failure_falls_back_without_exposing_key(self, generate):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-secret"}):
            at = AppTest.from_file(APP_PATH, default_timeout=30).run()
            generate.assert_not_called()
            at.checkbox(key="decisense_use_ai").check().run()
            next(t for t in at.text_input if t.label == "Ask about the dashboard").set_value("What is the sleep index?")
            next(b for b in at.button if b.label == "Send question").click().run()
            self.assertEqual(len(at.exception), 0)
            generate.assert_called_once()
            self.assertEqual(at.session_state["decisense_chat"][-1]["mode"], "Local guide")
            self.assertNotIn("test-secret", " ".join(w.value for w in at.warning))


if __name__ == "__main__":
    unittest.main()
