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
                return {"start": None, "end": None, "terms": ["театр", "билеты"]}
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
        self.ai.call.side_effect = [{"start": None, "end": None, "terms": ["поезд"]}, {"points": []}]
        self.assertIn("не нашла", await self.history.ask("Какой поезд?", DAY, "A"))
        for mid, quote in ((1, "несуществующая цитата"), (42, "привет")):
            with self.assertRaises(InvalidAnswer):
                verified_points({"points": [{"id": mid, "text": "Ответ", "quote": quote}]}, {1: "привет"})

    def test_edit_lost_caption_and_import_do_not_restore_old_search_results(self):
        self.db.add_message(1, "A", START, "Синие билеты", START)
        self.db.add_message(1, "A", START, "Красные билеты", START + 90, edited_at=START + 90)
        self.db.import_history([row(1, START, "Синие билеты")])
        self.assertFalse(self.db.history_matches(*ALL_TIME, ["Синие"]))
        self.assertEqual(self.db.history_rows(START, START + 1)[0]["text"], "Красные билеты")
        self.db.exclude_message(1, "A", START, START + 100)
        self.db.import_history([row(1, START, "Синие билеты")])
        self.assertFalse(self.db.history_matches(*ALL_TIME, ["билеты"]))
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
            self.assertEqual([r["id"] for r in db.history_matches(*ALL_TIME, ["буфер"])], [5])
            self.assertFalse(db.history_matches(*ALL_TIME, ["заметка"]))
            db.prune(START)
            db.db.close()
        self.assertEqual(md.read_text(), "Прежний журнал")
        with self.assertRaises(ValueError):
            Memory(path, -123)
