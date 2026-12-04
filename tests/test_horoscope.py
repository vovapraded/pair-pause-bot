import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import httpx
from telegram.error import BadRequest, TimedOut

from pair_pause.analysis import AI, InvalidAnswer
from pair_pause.horoscope import Horoscope
from pair_pause.memory import Memory


class HoroscopeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = SimpleNamespace(zone=ZoneInfo("Europe/Moscow"), chat=-123)
        self.db = Memory(Path(tmp.name) / "db", self.cfg.chat)
        self.addCleanup(self.db.db.close)
        self.ai = AsyncMock()
        self.ai.horoscope.return_value = "Звёзды обещают чай на двоих."
        self.bot = AsyncMock()
        self.horoscope = Horoscope(self.cfg, self.db, self.ai)
        clock = patch("pair_pause.horoscope.datetime")
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.at(0, 0)

    def at(self, hour, minute, day=4):
        self.clock.now.return_value = datetime(2026, 12, day, hour, minute, tzinfo=self.cfg.zone)

    async def test_daily_wall_clock_delivery_is_silent_and_survives_restart(self):
        self.at(7, 59)
        await self.horoscope.deliver(self.bot)
        self.ai.horoscope.assert_not_awaited()
        self.at(8, 0)
        await self.horoscope.deliver(self.bot)
        self.clock.now.assert_called_with(self.cfg.zone)
        self.bot.send_message.assert_awaited_once_with(
            chat_id=-123,
            text="🔮 Гороскоп для двоих · 04.12\n\nЗвёзды обещают чай на двоих.",
            disable_notification=True,
        )
        db = Memory(self.db.path, self.cfg.chat)
        self.addCleanup(db.db.close)
        reboot = Horoscope(self.cfg, db, self.ai)
        await reboot.deliver(self.bot)
        self.assertIn("09:15", reboot.settings("9:15"))
        self.at(9, 15)
        await reboot.deliver(self.bot)
        self.at(8, 0, day=5)
        await self.horoscope.deliver(self.bot)
        self.bot.send_message.assert_awaited_once()
        self.at(9, 15, day=5)
        await self.horoscope.deliver(self.bot)
        self.assertEqual(self.bot.send_message.await_count, 2)

    async def test_invalid_time_and_midnight(self):
        for arg in ("24:00", "12:60", "8", "00:000", "-1:15"):
            self.assertIn("формате", self.horoscope.settings(arg))
        self.assertIn("08:00", self.horoscope.settings(""))
        self.horoscope.settings("00:00")
        self.assertIn("00:00", self.horoscope.settings(""))
        self.at(0, 0)
        await self.horoscope.deliver(self.bot)
        self.bot.send_message.assert_awaited_once()

    async def test_time_changed_during_generation(self):
        async def change_time(day):
            self.horoscope.settings("10:00")
            return "Прогноз"

        self.ai.horoscope.side_effect = change_time
        self.at(8, 0)
        await self.horoscope.deliver(self.bot)
        self.bot.send_message.assert_not_awaited()

    async def test_retry_after_generation_or_confirmed_send_failure(self):
        self.ai.horoscope.side_effect = [httpx.ReadTimeout("test"), "Один прогноз", "Другой прогноз"]
        self.bot.send_message.side_effect = [BadRequest("rejected"), TimedOut()]
        for minute in (0, 1, 5, 6, 10, 11):
            self.at(8, minute)
            await self.horoscope.deliver(self.bot)
        self.assertEqual(self.ai.horoscope.await_count, 3)
        self.assertEqual(self.bot.send_message.await_count, 2)

    async def test_first_start_after_scheduled_time_then_recovery_on_a_later_day(self):
        self.at(16, 0)
        await self.horoscope.deliver(self.bot)
        self.bot.send_message.assert_not_awaited()
        self.at(10, 0, day=6)
        await self.horoscope.deliver(self.bot)
        self.ai.horoscope.assert_awaited_once_with(self.clock.now.return_value.date())
        self.assertIn("06.12", self.bot.send_message.await_args.kwargs["text"])

    async def test_model_inputs_and_validation(self):
        ai = AI(None, self.cfg)
        day = datetime(2026, 12, 4).date()
        ai.call = AsyncMock(side_effect=[{"forecast": "Прогноз"}, {"translation": "Доброй ночи!"}, {}])
        self.assertEqual(await ai.horoscope(day), "Прогноз")
        self.assertEqual(ai.call.await_args.args[1], {"date": "2026-12-04"})
        self.assertEqual(await ai.translate("я спать"), "Доброй ночи!")
        self.assertEqual(ai.call.await_args.args[1], {"text": "я спать"})
        with self.assertRaises(InvalidAnswer):
            await ai.translate("я спать")
