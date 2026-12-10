import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from pair_pause.analysis import AI
from pair_pause.config import Config, mentioned_roles
from pair_pause.history import History
from pair_pause.memory import Memory

ENV = {
    "PERSON_A_ID": "111",
    "PERSON_B_ID": "222",
    "PERSON_A_LABEL": "Лето",
    "PERSON_B_LABEL": "Осень",
    "PERSON_A_USERNAME": "@season_one",
    "PERSON_B_USERNAME": "season_two",
    "GROUP_ID": "-123",
    "CF_ACCOUNT_ID": "0" * 32,
    "CF_API_TOKEN": "test",
}


class ParticipantTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.dict(os.environ, ENV, clear=True):
            self.cfg = Config.load(telegram=False)
        self.db = Memory(Path(tmp.name) / "db", self.cfg.chat)
        self.addCleanup(self.db.db.close)
        self.ai = AsyncMock()
        self.history = History(self.cfg, self.db, self.ai)

    def test_aliases_are_optional_and_never_authorize_a_sender(self):
        self.assertEqual(self.cfg.usernames, ("@season_one", "@season_two"))
        self.assertEqual(self.cfg.author(111), "A")
        self.assertEqual(self.cfg.author(222), "B")
        self.assertIsNone(self.cfg.author(333))
        self.assertEqual(mentioned_roles(self.cfg, "Привет, @SEASON_TWO!"), {"B": "@season_two"})
        self.assertEqual(mentioned_roles(self.cfg, "a@season_one.net @season_two_extra"), {})
        with patch.dict(os.environ, {**ENV, "PERSON_A_USERNAME": "", "PERSON_B_USERNAME": ""}, clear=True):
            self.assertEqual(Config.load(telegram=False).usernames, ("", ""))
        for invalid in ("@SEASON_ONE", "@two names", "@bad<tag>"):
            with patch.dict(os.environ, {**ENV, "PERSON_B_USERNAME": invalid}, clear=True):
                with self.assertRaises(ValueError):
                    Config.load(telegram=False)

    async def test_direct_identity_uses_config_without_history_or_cloud(self):
        for question, role, name, handle in (
            ("Кто я?", "B", "Осень", "@season_two"),
            ("Кто такая @SEASON_ONE?", "A", "Лето", "@season_one"),
            ("Кто у нас B?", "B", "Осень", "@season_two"),
            ("Кто такой Лето?", "A", "Лето", "@season_one"),
        ):
            result = await self.history.ask(question, date.today(), "B")
            self.assertEqual(result, f"{role} — {name} (<code>{handle}</code>)")
        both = await self.history.ask("Кто есть кто?", date.today(), "A")
        self.assertIn("A — Лето", both)
        self.assertIn("B — Осень", both)
        self.ai.call.assert_not_awaited()

    async def test_gift_for_mention_uses_their_preferences_not_the_senders(self):
        self.db.add_message(1, "A", 100, "Обожаю театр", 100)
        self.db.add_message(2, "B", 101, "Люблю танцевать", 101)
        self.ai.call.side_effect = [
            {"mode": "recommend", "target": None},
            {"points": [{"text": "Любит театр", "quote": "Обожаю театр", "id": 1}], "advice": "Билет"},
        ]
        answer = await self.history.ask("Что подарить @Season_One?", date.today(), "B")
        self.assertIn("Билет", answer)
        payload = self.ai.call.await_args.args[1]
        self.assertEqual((payload["asked_by"], payload["target"]), ("B", "A"))
        self.assertEqual([row["actor"] for row in payload["messages"]], ["A"])

    async def test_model_sees_only_aliases_already_mentioned_and_no_ids(self):
        client = AsyncMock()
        client.post.return_value = httpx.Response(
            200, json={"choices": [{"message": {"content": '{"target":"none"}'}}]},
            request=httpx.Request("POST", "https://test.local"),
        )
        ai = AI(client, self.cfg)
        for text in ("Привет, @SEASON_TWO!", "Привет!"):
            await ai.screen({"actor": "A", "text": text}, [], [])
            sent = client.post.await_args.kwargs["json"]["messages"][1]["content"]
            payload = json.loads(sent)
            self.assertEqual(payload["current"]["text"], text)
            self.assertNotIn("@season_one", sent)
            self.assertNotIn("222", sent)
            if "@" in text:
                self.assertEqual(payload["participants"], {"B": {"name": "Осень", "username": "@season_two"}})
            else:
                self.assertNotIn("participants", payload)
