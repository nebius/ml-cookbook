"""Check which messages reach Qwen without downloading the model."""

import unittest

try:
    from try_adapter import chat_messages
except ModuleNotFoundError as err:
    if err.name not in ("torch", "peft", "transformers"):
        raise
    chat_messages = None


@unittest.skipIf(chat_messages is None, "Install the local adapter dependencies")
class AdapterPromptTest(unittest.TestCase):
    def test_bundled_demo(self):
        system, user = chat_messages("a" * 40)
        self.assertEqual(system["role"], "system")
        self.assertIn("search_papers", system["content"])
        self.assertEqual(user, {"role": "user", "content": "Find papers about flow matching."})

    def test_custom_data_requires_a_prompt(self):
        for question in (None, "", "   "):
            with self.subTest(question=question), self.assertRaisesRegex(SystemExit, "--prompt"):
                chat_messages("sha256:abc", question)

    def test_explicit_prompt_replaces_demo(self):
        user = {"role": "user", "content": "My invoice is missing."}
        system = {"role": "system", "content": "Classify the ticket."}
        for data in ("sha256:abc", "a" * 40):
            self.assertEqual(chat_messages(data, user["content"]), [user])
            self.assertEqual(
                chat_messages(data, user["content"], system["content"]), [system, user]
            )
