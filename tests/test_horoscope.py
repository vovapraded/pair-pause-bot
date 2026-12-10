import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, patch
from zoneinfo import ZoneInfo

import httpx
from telegram.error import BadRequest, TimedOut

from pair_pause.analysis import AI, InvalidAnswer
from pair_pause.horoscope import Horoscope, repeated, terms
from pair_pause.horoscope_ideas import IDEAS, STYLES
from pair_pause.memory import Memory
from pair_pause.quota import DailyQuotaExceeded, utc_day

FILM = "Венера снимает кино. Снимите по три секунды прогулки и обменяйтесь видео!"


class HoroscopeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = SimpleNamespace(zone=ZoneInfo("Europe/Moscow"), chat=-123)
        self.db = Memory(Path(tmp.name) / "db", self.cfg.chat)
        self.addCleanup(self.db.db.close)
        self.ai = AsyncMock()
        self.ai.horoscope.return_value = FILM
        self.bot = AsyncMock()
        self.horoscope = Horoscope(self.cfg, self.db, self.ai)
        clock = patch("pair_pause.horoscope.datetime")
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.at(0, 0)

    def at(self, hour, minute, day=4):
        self.clock.now.return_value = datetime(2026, 12, day, hour, minute, tzinfo=self.cfg.zone)

    async def test_upgrade_keeps_existing_schedule_and_sent_day(self):
        self.at(10, 0)
        day = self.clock.now.return_value.date().toordinal()
        self.db.set_states(horoscope_first_day=day - 2, horoscope_day=day, horoscope_minute=555)
        self.db.db.execute("DROP TABLE delivered_horoscopes")
        upgraded = Memory(self.db.path, self.cfg.chat)
        self.addCleanup(upgraded.db.close)
        schedule = Horoscope(self.cfg, upgraded, self.ai)
        self.assertEqual(upgraded.previous_horoscopes(), [])
        self.assertEqual(schedule.minute, 555)
        await schedule.deliver(self.bot)
        self.bot.send_message.assert_not_awaited()
        self.at(9, 15, day=5)
        await schedule.deliver(self.bot)
        self.bot.send_message.assert_awaited_once()
        self.assertEqual(len(upgraded.previous_horoscopes()), 1)

    async def test_daily_wall_clock_delivery_is_silent_and_survives_restart(self):
        self.at(7, 59)
        await self.horoscope.deliver(self.bot)
        self.ai.horoscope.assert_not_awaited()
        self.at(8, 0)
        await self.horoscope.deliver(self.bot)
        self.clock.now.assert_called_with(self.cfg.zone)
        self.bot.send_message.assert_awaited_once_with(
            chat_id=-123,
            text=f"🔮 Гороскоп для двоих · 04.12\n\n{FILM}",
            disable_notification=True,
        )
        db = Memory(self.db.path, self.cfg.chat)
        self.addCleanup(db.db.close)
        self.assertEqual(db.previous_horoscopes(), [FILM])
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
        self.assertNotIn(FILM, self.bot.send_message.await_args.kwargs["text"])

    def test_repeated_image_and_action_in_different_prose(self):
        first = "Ретроградный пульт от телевизора сулит битву за сериал. Приготовьте друг другу по чашке какао."
        second = (
            "Ваш союз напоминает две половины волшебного пульта от телевизора. "
            "Устройте уютный вечер и приготовьте друг другу по чашке горячего чая."
        )
        self.assertTrue(repeated(terms(second), [terms(first)]))
        self.assertTrue(repeated(terms(FILM.upper().replace("Ё", "Е")), [terms(FILM)]))
        self.assertFalse(repeated(terms(FILM), [terms(first)]))

    async def test_reworded_forecast_is_replaced_after_restart(self):
        self.at(8, 0)
        day = self.clock.now.return_value.date()
        old = "Луна откроет вам дорогу за кулисы. Прошепчите в микрофон тайный пароль."
        self.db.remember_horoscope(day - timedelta(days=2), old)
        self.db.remember_horoscope(day - timedelta(days=1), IDEAS[0])
        fresh = Memory(self.db.path, self.cfg.chat)
        self.addCleanup(fresh.db.close)
        self.ai.horoscope.return_value = (
            "Звёзды обещают кино с двух концов света. Снимите видео прогулки и прошепчите в микрофон тайный пароль."
        )
        await Horoscope(self.cfg, fresh, self.ai).deliver(self.bot)
        self.ai.horoscope.assert_awaited_once()
        idea = self.ai.horoscope.await_args.args[1]
        self.assertIn("прогулки", idea)
        self.assertEqual(fresh.previous_horoscopes()[0], idea)
        self.assertTrue(self.bot.send_message.await_args.kwargs["text"].endswith(idea))

    async def test_full_rotation_across_new_year_with_off_topic_model(self):
        self.at(8, 0)
        start = self.clock.now.return_value
        self.ai.horoscope.return_value = "Обнимитесь на одном диване и приготовьте чай."
        forecasts = []
        for offset in range(len(IDEAS)):
            self.clock.now.return_value = start + timedelta(days=offset)
            await self.horoscope.deliver(self.bot)
            forecasts.append(self.bot.send_message.await_args.kwargs["text"].split("\n\n")[1])
        self.assertGreaterEqual(len(set(forecasts)), 72)
        self.assertCountEqual(forecasts, IDEAS)
        self.assertEqual(self.ai.horoscope.await_count, len(IDEAS))
        self.assertEqual({call.args[2] for call in self.ai.horoscope.await_args_list}, set(STYLES))
        self.assertEqual(self.db.previous_horoscopes(), list(reversed(forecasts[-60:])))
        self.assertEqual(self.db.history_count(0, 2**32), 0)

    async def test_quota_exhaustion_still_delivers_local_forecasts(self):
        self.ai.horoscope.side_effect = DailyQuotaExceeded("quota", request=None, response=None)
        for day in (4, 5):
            self.at(8, 0, day=day)
            await self.horoscope.deliver(self.bot)
        self.assertEqual(self.db.state("quota_empty"), utc_day().toordinal())
        self.ai.horoscope.assert_awaited_once()
        self.assertEqual(self.bot.send_message.await_count, 2)
        self.assertEqual(len(set(self.db.previous_horoscopes())), 2)

    async def test_invalid_model_output_does_not_trigger_more_requests(self):
        self.ai.horoscope.side_effect = InvalidAnswer("bad json")
        self.at(8, 0)
        await self.horoscope.deliver(self.bot)
        self.at(8, 5)
        await self.horoscope.deliver(self.bot)
        self.ai.horoscope.assert_awaited_once()
        self.bot.send_message.assert_awaited_once()
        self.assertIn(self.db.previous_horoscopes()[0], IDEAS)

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
        async def change_time(day, idea, style):
            self.horoscope.settings("10:00")
            return "Прогноз"

        self.ai.horoscope.side_effect = change_time
        self.at(8, 0)
        await self.horoscope.deliver(self.bot)
        self.bot.send_message.assert_not_awaited()
        self.assertEqual(self.db.previous_horoscopes(), [])

    async def test_local_fallback_and_retry_only_after_confirmed_send_failure(self):
        self.ai.horoscope.side_effect = [httpx.ReadTimeout("test"), FILM]
        self.bot.send_message.side_effect = [BadRequest("rejected"), TimedOut()]
        for minute in (0, 1, 5, 6, 10, 11):
            self.at(8, minute)
            await self.horoscope.deliver(self.bot)
            self.assertEqual(self.db.previous_horoscopes(), [] if minute < 5 else [FILM])
        self.assertEqual(self.ai.horoscope.await_count, 2)
        self.assertEqual(self.bot.send_message.await_count, 2)
        self.assertIn(self.bot.send_message.await_args_list[0].kwargs["text"].split("\n\n")[1], IDEAS)

    async def test_first_start_after_scheduled_time_then_recovery_on_a_later_day(self):
        self.at(16, 0)
        await self.horoscope.deliver(self.bot)
        self.bot.send_message.assert_not_awaited()
        self.at(10, 0, day=6)
        await self.horoscope.deliver(self.bot)
        self.ai.horoscope.assert_awaited_once_with(self.clock.now.return_value.date(), ANY, ANY)
        self.assertIn("06.12", self.bot.send_message.await_args.kwargs["text"])

    async def test_model_inputs_and_validation(self):
        ai = AI(None, self.cfg)
        day = datetime(2026, 12, 4).date()
        ai.call = AsyncMock(side_effect=[{"forecast": "Прогноз"}, {"translation": "Доброй ночи!"}, {}])
        self.assertEqual(await ai.horoscope(day, IDEAS[0], STYLES[0]), "Прогноз")
        instruction, payload, _ = ai.call.await_args.args
        self.assertIn("отношениях на расстоянии", instruction)
        self.assertEqual(payload, {"date": "2026-12-04", "idea": IDEAS[0], "style": STYLES[0]})
        self.assertEqual(await ai.translate("я спать"), "Доброй ночи!")
        self.assertEqual(ai.call.await_args.args[1], {"text": "я спать"})
        with self.assertRaises(InvalidAnswer):
            await ai.translate("я спать")
