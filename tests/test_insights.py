import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import httpx

from pair_pause.history import ALL_TIME, History
from pair_pause.memory import Memory

ZONE = ZoneInfo("Europe/Moscow")
DAY = date(2026, 12, 10)
START = int(datetime(2026, 12, 1, tzinfo=ZONE).timestamp())


class QuestionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = NS(chat=-100123456, names=("Солнце", "Луна"), zone=ZONE)
        self.db = Memory(Path(tmp.name) / "test.db", self.cfg.chat)
        self.addCleanup(self.db.db.close)
        self.ai = AsyncMock()
        self.history = History(self.cfg, self.db, self.ai)

    def add(self, mid, text, seconds=0, actor="A"):
        ts = START + seconds
        self.db.add_message(mid, actor, ts, text, ts)

    async def test_chat_needs_neither_history_nor_citations(self):
        self.ai.call.return_value = {"answer": "Можно обсудить <границы> & согласие."}
        result = await self.history.ask("Расскажи про секс", DAY, "B")
        self.assertIn("&lt;границы&gt; &amp;", result)
        self.assertNotIn("messages", self.ai.call.await_args.args[1])
        self.ai.call.side_effect = [{"mode": "chat"}, {"answer": "Продолжение"}]
        result = await self.history.ask("А подробнее?", DAY, "B", previous="Уточните границы")
        self.assertIn("Продолжение", result)
        self.assertIn("previous_answer", self.ai.call.await_args.args[1])

    async def test_gift_uses_other_person_and_detects_later_purchase(self):
        self.add(1, "Хочу нож для сыра", actor="B")
        self.add(2, "Давно мечтаю лепить из глины", 20)
        self.add(3, "Я уже купила глину", 6000)
        self.ai.call.side_effect = [
            {"mode": "recommend", "target": "A"},
            {"points": [{"text": "Уже есть глина", "id": 3, "quote": "купила глину"}],
             "inference": "Возможно, ей всё ещё интересно лепить.", "advice": "Подарить <занятие>."},
        ]
        result = await self.history.ask("Что подарить Солнцу на НГ?", DAY, "B")
        messages = self.ai.call.await_args.args[1]["messages"]
        self.assertEqual([row["id"] for row in messages], [2, 3])
        self.assertIn("123456/3", result)
        self.assertIn("Предположение", result)
        self.assertIn("&lt;занятие&gt;", result)

    async def test_unverified_personalization_is_not_a_fact(self):
        self.ai.call.side_effect = [
            {"mode": "recommend"}, {"points": [], "inference": "Любит горы", "advice": "Узнай про поход."}
        ]
        result = await self.history.ask("Придумай свидание", DAY, "A")
        self.assertNotIn("Любит горы", result)
        self.assertIn("Общая идея", result)

    async def test_call_time_uses_every_message_deduplicates_and_excludes_proposals(self):
        for i in range(300):
            self.add(i + 1, "Давай созвонимся в 18:00?", i)
        self.add(301, "Не созвонились в 19:00", 400)
        self.add(302, "Созвонились с мамой в 10:30", 600)
        for day in range(3):
            ts = day * 86400 + 21 * 3600
            self.add(310 + day * 2, "Мы созвонились в 21:00", ts)
            self.add(311 + day * 2, "Спасибо за звонок", ts + 900, "B")
        self.add(327, "Звоню", 4 * 86400 + 23 * 3600)
        result = await self.history.ask("Во сколько мы обычно созваниваемся?", DAY, "B")
        self.ai.call.assert_not_awaited()
        self.assertIn("21–22 ч (3)", result)
        self.assertIn("эпизодов — 3", result)
        self.assertIn("309", result)
        self.assertIn("23–00 ч (1)", result)
        self.assertNotIn("18–19", result)
        self.assertIn("123456/310", result)

    async def test_calls_after_midnight_and_no_confirmation(self):
        self.add(1, "Созвонились в 10:30", 200)
        self.add(2, "Звоню", 86400)
        self.add(3, "Давай созвонимся", 86405)
        self.ai.call.return_value = {"mode": "calls", "start": "2026-12-02"}
        result = await self.history.ask("Во сколько созваниваемся с декабря?", DAY, "A")
        self.assertIn("определить", result)
        self.assertIn("эпизодов — 0", result)
        self.assertIn("00–01", result)

    async def test_agreement_and_gap_are_a_separate_estimate_not_a_call(self):
        for i, reply in enumerate(("Давай!", "Нет", "Да, но через час", "Не могу", "Ок?")):
            t = i * 86400 + 22 * 3600
            self.add(10*i + 1, "Созвонимся?", t)
            self.add(10*i + 2, reply, t + 40, actor="B")
            self.add(10*i + 3, "До завтра", t + 1200)
        answer = await self.history.ask("Во сколько мы обычно созваниваемся?", DAY, "B")
        self.assertIn("22–23 ч (1)", answer)
        self.assertIn("эпизодов — 0", answer)
        self.assertIn("не доказывает", answer)
        self.assertIn("123456/2", answer)

    async def test_old_wishes_do_not_require_proof_of_absence_of_purchase(self):
        self.add(1, "Давно хочу попробовать гончарное дело")
        self.ai.call.side_effect = [
            {"mode": "lookup", "target": "A"},
            {"points": [{"id": 1, "quote": "Давно хочу", "text": "Хотелось попробовать керамику."}],
             "inference": "Не знаю, получилось ли."},
        ]
        answer = await self.history.ask("Что Солнце давно хочет, но пока себе не купила?", DAY, "B")
        self.assertEqual(self.ai.call.await_args.args[1]["mode"], "preferences")
        self.assertIn("Не знаю", answer)

    async def test_mentions_counts_whole_words_not_search_top_k(self):
        self.ai.call.return_value = {"mode": "mentions", "term": "чай"}
        for i in range(150):
            self.add(i + 1, "Чай, чай!", i)
        self.add(200, "чайник")
        result = await self.history.ask("Сколько сообщений со словом чай?", DAY, "A")
        self.assertIn("«чай» — 150", result)

    async def test_trends_use_whole_period_metrics_and_identify_examples(self):
        for i in range(1000):
            self.add(i + 1, "Ты опять обиделась из-за планов" if i == 251 else "Дела", i * 700)
        self.ai.call.side_effect = [
            {"mode": "relationship"},
            {"points": [{"text": "Звучала обида", "quote": "обиделась", "id": 252}],
             "inference": "Возможно, накопилась усталость."},
        ]
        answer = await self.history.ask("Какие у нас причины ссор?", DAY, "B")
        payload = self.ai.call.await_args.args[1]
        self.assertEqual(sum(m["messages"] for m in payload["metrics"]), 1000)
        self.assertEqual(len(payload["metrics"]), 2)
        self.assertTrue({1, 252, 1000}.issubset({m["id"] for m in payload["messages"]}))
        self.assertIn("из 1000", answer)
        self.assertIn("время и планы (1)", answer)
        self.assertIn("Предположение", answer)

    async def test_semantic_only_candidate_and_timeout_at_verification(self):
        self.add(1, "Встречаемся у дуба")
        for i in range(2, 112):
            self.add(i, "Облака", 10000 + i)
        self.history.semantic.search = AsyncMock(return_value=[[1]])
        self.ai.call.side_effect = [
            {"mode": "lookup"},
            {"points": [{"text": "У клёна", "id": 1, "quote": "у дуба"}]},
            httpx.ReadTimeout("timeout"),
        ]
        result = await self.history.ask("Где свидание?", DAY, "B")
        self.assertIn("у дуба", result)
        self.assertNotIn("клёна", result)
        self.assertIn("123456/1", result)

    async def test_fts_survives_offline_semantic_index(self):
        self.add(1, "Забронировали номер")
        self.history.semantic.search = AsyncMock(return_value=[])
        self.assertEqual(await self.history.candidates(["номер"], *ALL_TIME), [1])
