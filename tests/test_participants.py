import json
import os
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from pair_pause.analysis import AI
from pair_pause.config import Config, mentioned_roles, participant_references
from pair_pause.history import GREETING, NO_PREFERENCE, PREFERENCES, History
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

    def test_declensions_follow_configuration_and_match_only_whole_names(self):
        cfg = replace(self.cfg, names=("Котик", "Солнышко"))
        for form in ("Котик", "Котика", "котику", "КОТИКОМ", "Котике"):
            self.assertEqual(participant_references(cfg, f"Про {form}?"), {"A": form})
        for form in ("Солнышко", "Солнышка", "солнышку", "СОЛНЫШКОМ", "Солнышке"):
            self.assertEqual(participant_references(cfg, form), {"B": form})
        self.assertEqual(participant_references(cfg, "котики, котикам, @котик, сверхкотик"), {})
        self.assertEqual(participant_references(self.cfg, "Котику и Солнышку"), {})

    async def test_greetings_skip_search_recent_messages_and_joke_instructions(self):
        cfg = replace(self.cfg, names=("Солнышко", "Котик"))
        self.db.add_message(1, "A", 100, "Вечером играю на тромбоне", 100)
        client = AsyncMock()
        client.post.return_value = httpx.Response(
            200, json={"choices": [{"message": {"content": '{"answer":"Ура!"}'}}]},
            request=httpx.Request("POST", "https://test.local"),
        )
        history = History(cfg, self.db, AI(client, cfg))
        today = date.today()
        for question, actor, references, names in (
            ("пожелай доброй ночи солнышку красиво", "B", {"A": "солнышку"}, {"A": "Солнышко"}),
            ("Пожелай доброй ночи красиво!", "B", {}, {"B": "Котик"}),
            ("Пожелай доброй ночи красиво!", "A", {}, {"A": "Солнышко"}),
            ("Поздравь @season_one с победой", "B", {"A": "@season_one"}, {"A": "Солнышко"}),
            ("Придумай тёплое пожелание Котику", "A", {"B": "Котику"}, {"B": "Котик"}),
        ):
            with self.subTest(question=question, actor=actor):
                client.reset_mock()
                self.assertEqual(await history.ask(question, today, actor), "Ура!")
                client.post.assert_awaited_once()
                system, user = client.post.await_args.kwargs["json"]["messages"]
                self.assertNotIn("анекдот", system["content"].casefold())
                self.assertNotIn("видеосвяз", system["content"].casefold())
                payload = json.loads(user["content"])
                self.assertEqual(payload.get("references", {}), references)
                self.assertEqual(payload["asked_by"], actor)
                self.assertEqual(payload["names"], names)
                for other in set(cfg.names) - set(names.values()):
                    self.assertNotIn(other, system["content"])
                self.assertEqual(payload["question"], question)
                allowed = {"question", "today", "asked_by", "names", "references", "participants"}
                self.assertLessEqual(set(payload), allowed)

    async def test_planned_greeting_to_a_participant_does_not_turn_into_a_lookup(self):
        self.db.add_message(1, "A", 100, "Хочу научиться рисовать", 100)
        self.ai.call.side_effect = [{"mode": "greeting"}, {"answer": "С добрым утром!"}]
        answer = await self.history.ask("Хочу красиво поздравить @season_one, поможешь?", date.today(), "B")
        self.assertEqual(answer, "С добрым утром!")
        self.assertEqual(self.ai.call.await_args.args[0], GREETING)
        for call in self.ai.call.await_args_list:
            self.assertNotIn("messages", call.args[1])

    async def test_greeting_in_reply_uses_only_the_selected_message(self):
        self.db.add_message(1, "A", 100, "Завтра финал", 100)
        self.db.add_message(2, "B", 101, "Привезли шкаф", 101)
        self.ai.call.return_value = {"answer": "Удачи в финале!"}
        await self.history.ask("Пожелай удачи @season_one", date.today(), "B", reply_id=1)
        self.ai.call.assert_awaited_once()
        payload = self.ai.call.await_args.args[1]
        self.assertEqual(payload["reply_to"]["text"], "Завтра финал")
        self.assertNotIn("шкаф", str(payload))

    async def test_question_about_past_greetings_still_looks_up_messages(self):
        self.db.add_message(1, "A", 100, "Ни пуха ни пера!", 100)
        point = {"points": [{"text": "Пожелали удачи.", "id": 1, "quote": "Ни пуха ни пера!"}]}
        self.ai.call.side_effect = [{"mode": "chat", "queries": ["пуха"]}, point, point]
        answer = await self.history.ask("Как Лето пожелало мне удачи?", date.today(), "B")
        self.assertIn("Пожелали удачи", answer)

    async def test_personal_preferences_override_chat_and_wrong_target(self):
        cfg = replace(self.cfg, names=("Солнышко", "Котик"), chat=-1001234567)
        history = History(cfg, self.db, self.ai)
        self.db.add_message(1, "A", 100, "В близости мне нравится нежность.", 100)
        self.db.add_message(2, "B", 101, "В близости мне нравится <доверие>.", 101)
        for question, role, mid, quote in (
            ("Что котику нравится в близости?", "B", 2, "доверие"),
            ("А что в сексе нравится Солнышку?", "A", 1, "нежность"),
            ("Расскажи про предпочтения Котика", "B", 2, "доверие"),
            ("Что любит @SeAsOn_One?", "A", 1, "нежность"),
        ):
            other = "B" if role == "A" else "A"
            self.ai.call.side_effect = [
                {"mode": "chat", "target": other},
                {"points": [{"id": mid, "quote": quote, "text": "Стереотип"}],
                 "inference": "Всем мужчинам нравится одно и то же", "advice": "Спросите лично"},
            ]
            result = await history.ask(question, date.today(), other, reply_id=3-mid)
            prompt, payload, _ = self.ai.call.await_args.args
            self.assertEqual(prompt, PREFERENCES)
            self.assertEqual((payload["mode"], payload["target"]), ("preferences", role))
            self.assertEqual({m["actor"] for m in payload["messages"]}, {role})
            self.assertIn(f"https://t.me/c/1234567/{mid}", result)
            self.assertIn("&lt;доверие&gt;" if role == "B" else quote, result)
            for fragment in ("Стереотип", "мужчинам", "Спросите лично"):
                self.assertNotIn(fragment, result)

    async def test_no_partner_quotes_or_free_form_answers_without_evidence(self):
        self.db.add_message(1, "A", 100, "Думаю, Осень любит театр.", 100)
        self.db.add_message(2, "B", 101, "Обожаю музыку.", 101)
        for points in ([], [{"id": 1, "quote": "любит театр"}], [{"id": 2, "quote": "Люблю театр"}]):
            self.ai.call.side_effect = [
                {"mode": "recommend", "target": "A"},
                {"points": points, "advice": "По статистике все любят театр."},
            ]
            result = await self.history.ask("Что Осень любит в театре?", date.today(), "A", reply_id=1)
            self.assertEqual(result, NO_PREFERENCE)

    async def test_no_history_no_preference_claim(self):
        self.ai.call.return_value = {"mode": "chat"}
        result = await self.history.ask("Что нравится @season_two?", date.today(), "A")
        self.assertEqual(result, NO_PREFERENCE)
        self.ai.call.assert_awaited_once()

    async def test_removed_statement_is_not_repeated_after_inference(self):
        self.db.add_message(1, "B", 100, "Люблю театр", 100)

        def answer(prompt, payload, limit):
            if prompt == PREFERENCES:
                self.db.exclude_message(1, "B", 100, 110)
                return {"points": [{"id": 1, "quote": "Люблю театр"}]}
            return {"mode": "preferences"}

        self.ai.call.side_effect = answer
        result = await self.history.ask("Что любит Осень?", date.today(), "A")
        self.assertEqual(result, NO_PREFERENCE)

    async def test_mentions_count_is_not_a_personal_preference(self):
        self.db.add_message(1, "A", 100, "Люблю театр", 100)
        self.ai.call.return_value = {"mode": "mentions", "term": "люблю"}
        result = await self.history.ask("Сколько раз Лето написало «люблю»?", date.today(), "B")
        self.assertIn("«люблю» — 1", result)
        self.ai.call.assert_awaited_once()

    async def test_search_limits_apply_after_author_filter(self):
        self.db.add_message(1, "B", 100, "Театр", 100)
        for i in range(2, 85):
            self.db.add_message(i, "A", 100+i, "Театр", 100+i)
        self.assertEqual(self.db.history_hits(0, 200, "театр", actor="B"), [1])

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

    async def test_gender_instructions_follow_labels_and_the_actual_reader(self):
        client = AsyncMock()
        client.post.return_value = httpx.Response(
            200, json={"choices": [{"message": {"content": '{"answer":"Привет"}'}}]},
            request=httpx.Request("POST", "https://test.local"),
        )
        for names, reader in (
            (("Солнышко", "Котик"), "B"), (("Котик", "🌞 Солнышко"), "A"), (self.cfg.names, None),
        ):
            cfg = replace(self.cfg, names=names)
            history = History(cfg, self.db, AI(client, cfg))
            await history.ask("Расскажи про космос", date.today(), reader or "A")
            sent = client.post.await_args.kwargs["json"]["messages"]
            system = sent[0]["content"]
            if reader:
                self.assertIn(f"{reader} (Котик) — мужской род", system)
                self.assertIn("Солнышко) — женский род", system)
                self.assertIn("ты хотел", system)
            else:
                self.assertNotIn("мужской род", system)
                self.assertNotIn("женский род", system)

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
