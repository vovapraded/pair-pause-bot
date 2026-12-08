import tempfile
import unittest
from datetime import date, datetime
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

from PIL import Image
from telegram.error import BadRequest, TimedOut

from pair_pause.diary import Diary, card
from pair_pause.diary_stats import DiaryStats
from pair_pause.diary_store import DiaryStore
from pair_pause.import_diary import read_days
from pair_pause.memory import Memory

DAY = date(2026, 1, 15)


class DiaryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = NS(chat=-123, people=(1, 2), zone=ZoneInfo("Europe/Moscow"))
        self.mem = Memory(Path(tmp.name) / "db", self.cfg.chat)
        self.addCleanup(self.mem.db.close)
        self.http = AsyncMock()
        self.diary = Diary(self.cfg, self.mem, self.http)
        self.bot = AsyncMock()
        self.msg = NS(
            chat=NS(id=-123),
            reply_text=AsyncMock(return_value=NS(message_id=80)),
            reply_photo=AsyncMock(),
            reply_to_message=None,
        )
        self.store = self.diary.store

    def query(self, data, who=1):
        return NS(
            callback_query=NS(
                data=data,
                from_user=NS(id=who),
                message=self.msg,
                answer=AsyncMock(),
                edit_message_text=AsyncMock(),
            )
        )

    async def test_daily_schedule_and_independent_persisted_settings(self):
        def at(hour, minute, day=15):
            return datetime(2026, 1, day, hour, minute, tzinfo=self.cfg.zone)

        self.assertIn("23:30", self.diary.settings(""))
        with patch("pair_pause.diary.datetime") as clock:
            clock.now.return_value = at(23, 29)
            await self.diary.deliver(self.bot)
            self.bot.send_message.assert_not_awaited()
            clock.now.return_value = at(23, 30)
            self.mem.state_set("quota_empty", DAY.toordinal())
            await self.diary.deliver(self.bot)
            sent = self.bot.send_message.await_args.kwargs
            self.assertIn("15.01.2026", sent["text"])
            self.assertEqual(
                sent["reply_markup"].inline_keyboard[0][1].callback_data, "diary:2026-01-15:0:no"
            )
            self.assertIn("формате", self.diary.settings("24:15"))
            self.assertIn("23:45", self.diary.settings("23:45"))
            clock.now.return_value = at(23, 45)
            fresh = Diary(self.cfg, self.mem, self.http)
            await fresh.deliver(self.bot)
            self.bot.send_message.assert_awaited_once()
            self.assertIn("23:45", fresh.settings(""))
            self.assertEqual(self.mem.state("horoscope_minute"), 0)
            clock.now.return_value = at(23, 44, 16)
            await fresh.deliver(self.bot)
            self.bot.send_message.assert_awaited_once()
            clock.now.return_value = at(23, 45, 16)
            await fresh.deliver(self.bot)
            self.assertEqual(self.bot.send_message.await_count, 2)

    async def test_retries_confirmed_failure_but_not_ambiguous_delivery(self):
        self.bot.send_message.side_effect = [BadRequest("x"), TimedOut()]
        with patch("pair_pause.diary.datetime") as clock:
            for minute in (30, 31, 35, 40):
                clock.now.return_value = datetime(2026, 1, 15, 23, minute, tzinfo=self.cfg.zone)
                await self.diary.deliver(self.bot)
        self.assertEqual(self.bot.send_message.await_count, 2)

    async def test_reply_after_midnight_stale_second_answer_and_edit(self):
        self.diary.reward = AsyncMock()
        buttons = card(DAY, None)[1].inline_keyboard[0]
        await self.diary.callback(self.query(buttons[1].callback_data, who=99), None)
        self.assertIsNone(self.store.entry(DAY))
        await self.diary.callback(self.query(buttons[1].callback_data), None)
        await self.diary.callback(self.query(buttons[0].callback_data, who=2), None)
        self.assertFalse(self.store.entry(DAY)["quarrel"])
        self.diary.reward.assert_awaited_once()
        restarted = Diary(self.cfg, self.mem, self.http)
        reply = NS(reply_to_message=NS(message_id=80), text="Тестовое описание", reply_text=AsyncMock())
        self.assertTrue(await restarted.note_reply(reply, False))
        self.assertEqual(self.store.entry(DAY)["note"], reply.text)
        reply.text = "Запоздалый ответ"
        await restarted.note_reply(reply, False)
        self.assertEqual(self.store.entry(DAY)["note"], "Тестовое описание")
        await restarted.open_day(self.msg, "15.01.2026 да", DAY)
        self.assertEqual(tuple(self.store.entry(DAY))[1:3], (1, "Тестовое описание"))
        await restarted.open_day(self.msg, "2026-01-15 да -", DAY)
        self.assertEqual(self.store.entry(DAY)["note"], "")

    async def test_manual_entry_and_collection_lifecycle(self):
        self.assertEqual(len(self.store.photos(0, 100)), 14)
        await self.diary.kittens(self.msg, "list 2")
        self.assertIn("№14", self.msg.reply_text.await_args.args[0])
        for number in range(1, 15):
            await self.diary.kittens(self.msg, f"del {number}")
        await self.diary.open_day(self.msg, "2026-01-15 нет Вместе пили чай", DAY)
        self.assertIn("пуста", self.msg.reply_text.await_args.args[0])
        self.assertIsNone(DiaryStore(self.mem).random_photo())
        self.msg.reply_to_message = NS(photo=[NS(file_unique_id="stable", file_id="telegram")])
        await self.diary.kittens(self.msg, "add")
        await self.diary.kittens(self.msg, "add")
        self.assertEqual(len(self.store.photos(0, 3)), 1)
        await self.diary.kittens(self.msg, "show 15")
        self.assertEqual(self.msg.reply_photo.await_args.kwargs["photo"], "telegram")
        await self.diary.open_day(self.msg, "2026-01-15 да", DAY)
        await self.diary.open_day(self.msg, "2026-01-15 нет", DAY)
        self.assertIn("без ссоры", self.msg.reply_photo.await_args.kwargs["caption"])
        await self.diary.open_day(self.msg, "2026-01-15 нет Чай и кино", DAY)
        self.assertEqual(self.msg.reply_photo.await_count, 2)
        self.assertEqual(self.store.entry(DAY)["note"], "Чай и кино")
        await self.diary.kittens(self.msg, "del 15")
        self.assertIsNone(self.store.random_photo())

    async def test_source_photo_is_uploaded_then_cached(self):
        self.http.get.return_value = NS(content=b"test", raise_for_status=lambda: None)
        self.msg.reply_photo.return_value = NS(photo=[NS(file_id="cached")])
        await self.diary.kittens(self.msg, "show 3")
        self.assertIsInstance(self.msg.reply_photo.await_args.kwargs["photo"], BytesIO)
        await self.diary.kittens(self.msg, "show 3")
        self.assertEqual(self.msg.reply_photo.await_args.kwargs["photo"], "cached")
        self.http.get.assert_awaited_once()

    async def test_periods_import_precedence_unknown_days_and_png(self):
        data = "2025-11-01\t1\tПервый день\n2025-12-17\t0\tЧай\n2026-01-08\t1\tОдин\n2026-01-09\t0\tДва\n2026-01-15\t1\tТри\n"
        rows = read_days(StringIO(data))
        self.assertEqual(self.store.import_days(rows), 5)
        self.store.save(DAY, True, "Исправлено", 1)
        self.assertEqual(self.store.import_days(rows), 0)
        self.assertEqual(self.store.entry(DAY)["note"], "Исправлено")
        for period, counts in [("всё", (76, 5)), ("месяц", (30, 4)), ("неделя", (7, 2))]:
            stats = DiaryStats(self.store, period, DAY)
            self.assertEqual((stats.days, len(stats.statuses)), counts)
        await self.diary.stats(self.msg, "/chart", "неделя", DAY)
        image = self.msg.reply_photo.await_args.kwargs
        self.assertEqual(Image.open(image["photo"]).format, "PNG")
        self.assertIn("50%", image["caption"])
        self.assertIn("без отметки: 5", image["caption"])
        await self.diary.stats(self.msg, "/stats", "неделя", DAY)
        self.assertIn(image["caption"], self.msg.reply_text.await_args.args[0])
        with self.assertRaises(ValueError):
            read_days(StringIO(data + data))
