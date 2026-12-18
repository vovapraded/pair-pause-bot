import sqlite3
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

from pair_pause.analysis import InvalidAnswer
from pair_pause.history import ALL_TIME, History, verified_points
from pair_pause.memory import Memory

ZONE = ZoneInfo("Europe/Moscow")
DAY = date(2026, 12, 4)
START = int(datetime(2026, 12, 4, tzinfo=ZONE).timestamp())


def row(mid, stamp, body):
    return {"id": mid, "stamp": stamp, "actor": "A" if mid % 2 else "B", "text": body, "edited_at": None}


def grounded(rows):
    first = rows[0]
    return {
        "points": [
            {
                "text": "Итог <по переписке>",
                "id": first["id"],
                "quote": first.get("quote", first["text"][:24]),
            }
        ]
    }


class HistoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "db"
        self.cfg = NS(chat=-1001234567890, names=("Первый", "Второй"), zone=ZONE)
        self.db = Memory(self.path, self.cfg.chat)
        self.addCleanup(self.db.db.close)
        self.ai = AsyncMock()
        self.history = History(self.cfg, self.db, self.ai)

    async def test_local_day_includes_midnight_and_excludes_next_midnight(self):
        self.db.import_history(
            [
                row(i, t, f"Разговор {i}")
                for i, t in enumerate((START - 1, START, START + 86399, START + 86400), 1)
            ]
        )
        self.ai.call.side_effect = lambda prompt, payload, limit: grounded(payload["messages"])
        self.assertIn("04.12.2026", await self.history.summary("", DAY, "A"))
        self.assertEqual([r["id"] for r in self.ai.call.await_args.args[1]["messages"]], [2, 3])
        self.assertIn("сообщений в истории: 1", await self.history.summary("вчера", DAY, "B"))
        self.ai.call.reset_mock()
        self.assertIn("нет сохранённых", await self.history.summary("2025-01-01", DAY, "B"))
        self.assertIn("ГГГГ", await self.history.summary("март", DAY, "B"))
        self.ai.call.assert_not_awaited()

    async def test_full_thousand_message_day_is_covered_and_links_are_valid(self):
        self.db.import_history([row(i, START + i, f"Тема встречи номер {i}") for i in range(1, 1001)])
        seen = []
        merges = []

        def synthesize(prompt, payload, limit):
            if "messages" in payload:
                seen.extend(m["id"] for m in payload["messages"])
                return grounded(payload["messages"])
            merges.append(payload["preliminary_points"])
            return grounded(merges[-1])

        self.ai.call.side_effect = synthesize
        answer = await self.history.summary("", DAY, "B")
        self.assertEqual(seen, list(range(1, 1001)))
        self.assertTrue(merges)
        self.assertIn("1000", answer)
        self.assertIn("&lt;по переписке&gt;", answer)
        self.assertIn("https://t.me/c/1234567890/1", answer)
        self.assertLess(len(answer), 4096)

    async def test_older_match_and_adjacent_answer_found_after_restart(self):
        rows = [row(i, START + i, "Обычная реплика") for i in range(1, 160)]
        rows[9]["text"] = "Купили билеты в театр."
        rows[10]["text"] = "Начало в восемь."
        self.db.import_history(rows)
        other = Memory(self.path, self.cfg.chat)
        self.addCleanup(other.db.close)
        history = History(self.cfg, other, self.ai)

        async def answer(prompt, payload, limit):
            if "task" not in payload:
                return {"start": None, "end": None, "queries": ["театр", "билеты"]}
            selected = {m["id"] for m in payload["messages"]}
            self.assertTrue({10, 11} <= selected)
            self.assertNotIn(155, selected)
            self.assertEqual(payload["asked_by"], "B")
            return {"points": [{"id": 11, "text": "В восемь.", "quote": "в восемь"}]}

        self.ai.call.side_effect = answer
        self.assertIn("1234567890/11", await history.ask("Когда у нас театр?", DAY, "B"))

    async def test_unknown_answer_and_no_fabricated_sources(self):
        self.assertIn("пока нет", await self.history.ask("Что решили?", DAY, "A"))
        self.ai.call.assert_not_awaited()
        self.db.import_history([row(1, START, "Привет")])
        self.ai.call.side_effect = [{"start": None, "end": None, "queries": ["поезд"]}, {"points": []}]
        self.assertIn("не нашла", await self.history.ask("Какой поезд?", DAY, "A"))
        for mid, quote, reason in ((1, "несуществующая цитата", "quote_mismatch"),
                                   (42, "привет", "unknown_citation_id")):
            with self.assertRaises(InvalidAnswer) as error:
                verified_points({"points": [{"id": mid, "text": "Ответ", "quote": quote}]}, {1: "привет"})
            self.assertEqual(error.exception.reason, reason)

    async def test_short_lookup_checks_claim_even_when_quote_matches(self):
        self.db.import_history([row(1, START, "Место пока не выбрали")])
        self.ai.call.side_effect = [
            {"mode": "lookup"},
            {"points": [{"id": 1, "quote": "Место", "text": "Встречаемся в парке"}]},
            {"points": []},
        ]
        result = await self.history.ask("Какое место выбрали?", DAY, "A")
        self.assertIn("proposed", self.ai.call.await_args.args[1])
        self.assertNotIn("парке", result)

    async def test_changed_sources_are_not_repeated_in_answer_or_fallback(self):
        point = {"points": [{"id": 1, "quote": "Встреча в 15:00", "text": "В 15:00"}]}
        self.db.import_history([row(1, START, "Встреча в 15:00")])
        rows = self.db.history_rows(*ALL_TIME)

        def verify(prompt, payload, limit):
            if "proposed" in payload:
                self.db.add_message(1, "A", START, "Встреча в 19:00", START + 1, edited_at=START + 1)
            return point

        self.ai.call.side_effect = verify
        result = await self.history.report(rows, "Время", DAY, "B", check=True)
        self.assertNotIn("15:00", result)
        self.assertIn("изменилась", result)

        def fail(prompt, payload, limit):
            if "proposed" in payload:
                self.db.exclude_message(1, "A", START, START + 2)
                raise InvalidAnswer("invalid")
            return {"points": [{"id": 1, "quote": "Встреча в 19:00", "text": "В 19:00"}]}

        self.ai.call.side_effect = fail
        result = await self.history.report(self.db.history_rows(*ALL_TIME), "Время", DAY, "B", check=True)
        self.assertNotIn("19:00", result)
        self.assertIn("изменилась", result)

    async def test_rare_paraphrase_survives_common_hits_and_keeps_later_confirmation(self):
        rows = [row(i, START + i * 60, "Ещё один билет") for i in range(1, 481)]
        rows[19]["text"] = "Забронировал купе в фирменном."
        rows[24]["text"] = "Поменяла на нижнюю полку 17."
        self.db.import_history(rows)
        used = []

        async def answer(prompt, payload, limit):
            if "passages" in payload:
                used.append("rerank")
                self.assertIn(20, [p["id"] for p in payload["passages"]])
                return {"ids": [99999, 20]}
            if "messages" in payload:
                self.assertIn(25, [m["id"] for m in payload["messages"]])
                used.append("check" if "proposed" in payload else "answer")
                return {"points": [{"id": 25, "text": "Нижняя, 17.", "quote": "нижнюю полку 17"}]}
            return {"mode": "lookup", "queries": ["билет", "купе фирменный"]}

        self.ai.call.side_effect = answer
        result = await self.history.ask("Какие у нас места в поезде?", DAY, "A")
        self.assertIn("1234567890/25", result)
        self.assertEqual(used, ["rerank", "answer", "check"])

    async def test_second_search_when_no_vocabulary_overlap_and_unsupported_claim_rejected(self):
        self.db.import_history([row(i, START + i, "обычная реплика") for i in range(1, 120)])
        self.db.add_message(150, "B", START + 150, "Конверт в комоде.", START + 150)
        self.ai.call.side_effect = [
            {"mode": "lookup", "queries": ["бумаги"]},
            {"queries": ["конверт"]},
            {"points": [{"id": 150, "text": "Паспорт точно в комоде.", "quote": "Конверт в комоде"}]},
            {"points": []},
        ]
        result = await self.history.ask("Где мой паспорт?", DAY, "A")
        self.assertIn("не нашла", result)
        self.assertIn("previous_queries", self.ai.call.await_args_list[1].args[1])
        self.assertIn("proposed", self.ai.call.await_args_list[-1].args[1])

    async def test_summary_of_one_dispute_uses_the_specific_exchange_and_verifies_it(self):
        self.db.import_history([
            row(1, START, "Нашла билеты за 12 000 рублей."),
            row(2, START + 10, "Дорого, я рассчитывал на восемь."),
            row(3, START + 20, "Тогда не покупаем."),
            row(4, START + 90000, "Билеты в кино покупаем пополам?"),
            *(row(i, START + 10000 + i, "Разговор о погоде") for i in range(5, 105)),
        ])
        point = {"points": [{"text": "Решили не покупать.", "id": 3, "quote": "не покупаем"}]}
        self.ai.call.side_effect = [
            {"mode": "relationship", "queries": ["билеты", "12 000"]}, {"ids": [1]}, point, point,
        ]
        result = await self.history.ask("Пришли саммари конфликта про билеты за 12к", DAY, "B")
        passages = self.ai.call.await_args_list[1].args[1]["passages"]
        self.assertEqual({p["id"] for p in passages}, {1, 4})
        review = self.ai.call.await_args.args[1]
        self.assertEqual([m["id"] for m in review["messages"]], [1, 2, 3])
        self.assertEqual(review["proposed"], point["points"])
        self.assertIn("1234567890/3", result)

    async def test_empty_model_object_triggers_a_second_search_that_can_succeed(self):
        self.db.import_history([row(i, START + i, "На пробежке") for i in range(1, 120)])
        self.db.add_message(150, "B", START + 150, "Тайник за комодом.", START + 150)
        point = {"points": [{"id": 150, "text": "За комодом.", "quote": "за комодом"}]}
        self.ai.call.side_effect = [
            {"queries": ["пробежка"]}, {"ids": []}, {}, {"queries": ["тайник"]}, point, point,
        ]
        result = await self.history.ask("Куда спрятали сюрприз?", DAY, "A")
        self.assertIn("1234567890/150", result)

    async def test_counts_are_exact_for_local_day_after_an_edit(self):
        self.db.import_history([row(i, START + i, "Текст") for i in range(1, 205)])
        self.db.exclude_message(1, "A", START + 1, START + 500)
        self.db.add_message(205, "A", START + 86400, "Следующий день", START + 86400)
        self.ai.call.return_value = {"mode": "counts", "start": DAY.isoformat(), "end": DAY.isoformat()}
        result = await self.history.ask("Кто из нас больше писал сегодня?", DAY, "A")
        for expected in ("203", "Первый — 101", "Второй — 102", "04.12.2026"):
            self.assertIn(expected, result)
        self.ai.call.assert_awaited_once()

    async def test_general_question_uses_windows_across_whole_archive_and_labels_sample(self):
        self.db.import_history([row(i, START + i * 60, "Планы на день") for i in range(1, 501)])
        seen = set()

        def summarize(prompt, payload, limit):
            if "messages" in payload:
                messages = payload["messages"]
                seen.update(m["id"] for m in messages)
                return grounded(messages)
            if "preliminary_points" in payload:
                return grounded(payload["preliminary_points"])
            return {"mode": "overview", "queries": []}

        self.ai.call.side_effect = summarize
        result = await self.history.ask("О чём мы вообще общаемся?", DAY, "A")
        self.assertTrue({1, 500} <= seen)
        self.assertTrue(any(220 < i < 280 for i in seen))
        self.assertIn(f"{len(seen)} из 500", result)
        self.assertLess(len(seen), 180)

    def test_fragment_respects_time_boundaries_and_numeric_ids_are_exact(self):
        self.db.import_history([
            row(1, START, "Поезд 73122"), row(10, START + 3600, "Поезд 7312"),
            row(20, START + 3660, "Утром"), row(40, START + 7260, "Другая тема"),
        ])
        self.assertEqual(self.db.history_hits(*ALL_TIME, "7312"), [10])
        self.assertEqual([r["id"] for r in self.db.history_context(10, *ALL_TIME)], [10, 20])
        self.assertEqual([r["id"] for r in self.db.history_context(10, START, START + 3660)], [10])

    def test_edit_lost_caption_and_import_do_not_restore_old_search_results(self):
        self.db.add_message(1, "A", START, "Синие билеты", START)
        self.db.add_message(1, "A", START, "Красные билеты", START + 90, edited_at=START + 90)
        self.db.import_history([row(1, START, "Синие билеты")])
        self.assertFalse(self.db.history_hits(*ALL_TIME, "Синие"))
        self.assertEqual(self.db.history_rows(START, START + 1)[0]["text"], "Красные билеты")
        self.db.exclude_message(1, "A", START, START + 100)
        self.db.import_history([row(1, START, "Синие билеты")])
        self.assertFalse(self.db.history_hits(*ALL_TIME, "билеты"))
        self.assertEqual(self.db.history_count(*ALL_TIME), 0)
        self.assertFalse(self.db.window())

    def test_upgrade_uses_recent_texts_but_leaves_legacy_notes_alone(self):
        path = self.path.with_name("old.sqlite")
        with sqlite3.connect(path) as old:
            old.executescript("""CREATE TABLE recent(id INTEGER PRIMARY KEY, actor TEXT, stamp INTEGER,text TEXT);
            INSERT INTO recent VALUES(5,'B',123,'Реплика из буфера');
            CREATE TABLE journal_notes(body TEXT);
            INSERT INTO journal_notes VALUES('Заметка');
            """)
        old.close()
        md = path.with_name("memory.md")
        md.write_text("Прежний журнал")
        for _ in range(2):
            db = Memory(path, self.cfg.chat)
            self.assertEqual(db.history_hits(*ALL_TIME, "буфер"), [5])
            self.assertFalse(db.history_hits(*ALL_TIME, "заметка"))
            db.prune(START)
            db.db.close()
        self.assertEqual(md.read_text(), "Прежний журнал")
        with self.assertRaises(ValueError):
            Memory(path, -123)
