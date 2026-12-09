import tempfile
import unittest
from datetime import date, datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

from PIL import Image
from telegram.error import BadRequest, TimedOut

from pair_pause.diary import MAX_NOTE, Diary, card
from pair_pause.diary_stats import DiaryStats
from pair_pause.diary_store import DayStatus, DiaryStore
from pair_pause.import_diary import read_days
from pair_pause.memory import Memory

DAY = date(2026, 1, 15)


class DiaryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = NS(chat=-123, people=(1, 2), names=("Аня", "Саша"), zone=ZoneInfo("Europe/Moscow"))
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
                edit_message_media=AsyncMock(),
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

    async def test_both_can_reply_to_the_same_prompt_and_only_edit_their_own_note(self):
        self.diary.reward = AsyncMock()
        buttons = card(DAY, None, self.cfg.names)[1].inline_keyboard[0]
        await self.diary.callback(self.query(buttons[1].callback_data, who=99), None)
        self.assertIsNone(self.store.entry(DAY))
        await self.diary.callback(self.query(buttons[1].callback_data), None)
        await self.diary.callback(self.query(buttons[0].callback_data, who=2), None)
        self.assertFalse(self.store.entry(DAY)["status"])
        self.diary.reward.assert_awaited_once()
        restarted = Diary(self.cfg, self.mem, self.http)
        reply = NS(reply_to_message=NS(message_id=80), text="Тестовое описание", reply_text=AsyncMock())
        self.assertTrue(await restarted.note_reply(reply, False, "A"))
        self.assertEqual(self.store.entry(DAY)["note_a"], reply.text)
        reply.text = "Запоздалый ответ"
        await restarted.note_reply(reply, False, "A")
        self.assertEqual(self.store.entry(DAY)["note_a"], "Тестовое описание")
        reply.text = "Мне запомнилось другое"
        await restarted.note_reply(reply, False, "B")
        text = reply.reply_text.await_args.args[0]
        self.assertIn("Аня\nТестовое описание", text)
        self.assertIn("Саша\nМне запомнилось другое", text)
        await restarted.open_day(self.msg, "15.01.2026 да", DAY, "A")
        self.assertEqual(self.store.entry(DAY)["status"], DayStatus.QUARREL)
        self.assertEqual(self.store.entry(DAY)["note_a"], "Тестовое описание")
        await restarted.open_day(self.msg, "2026-01-15 да -", DAY, "A")
        self.assertEqual(self.store.entry(DAY)["note_a"], "")
        self.assertEqual(self.store.entry(DAY)["note_b"], "Мне запомнилось другое")
        await restarted.note_reply(reply, False, "A")
        self.assertEqual(self.store.entry(DAY)["note_a"], "")

    async def test_full_length_opinions_replace_imported_text_and_remain_readable(self):
        legacy = "Д" * MAX_NOTE
        self.store.import_days([(DAY.isoformat(), 1, legacy)])
        await self.diary.open_day(self.msg, "15.01.2026", DAY, "A")
        self.assertIn(legacy, self.msg.reply_text.await_args.args[0])
        for actor, note in (("B", "Б" * MAX_NOTE), ("A", "А" * MAX_NOTE)):
            await self.diary.open_day(self.msg, f"15.01.2026 да {note}", DAY, actor)
            self.assertEqual(self.store.entry(DAY)["note"], "")
        await self.diary.open_day(self.msg, "15.01.2026", DAY, "B")
        page = self.msg.reply_text.await_args
        for index, expected in enumerate(("Аня\n" + "А" * MAX_NOTE, "Саша\n" + "Б" * MAX_NOTE)):
            self.assertLessEqual(len(page.args[0]), 4096)
            self.assertIn(expected, page.args[0])
            if index == 0:
                button = page.kwargs["reply_markup"].inline_keyboard[-2][-1]
                update = self.query(button.callback_data)
                await self.diary.callback(update, None)
                page = update.callback_query.edit_message_text.await_args

    async def test_unsigned_note_survives_status_and_clear_until_an_opinion_is_saved(self):
        self.store.import_days([(DAY.isoformat(), 0, "Описание до опроса")])
        await self.diary.open_day(self.msg, "15.01.2026 да", DAY, "A")
        await self.diary.open_day(self.msg, "15.01.2026 да -", DAY, "B")
        self.assertFalse(self.store.save_note(DAY, "B", "Ответ на старый запрос", 1))
        self.assertEqual(self.store.entry(DAY)["note"], "Описание до опроса")
        self.store.remember_prompt(80, DAY, self.store.entry(DAY)["revision"])
        reply = NS(reply_to_message=NS(message_id=80), text="Мой взгляд", reply_text=AsyncMock())
        await self.diary.note_reply(reply, False, "B")
        self.assertEqual(self.store.entry(DAY)["note"], "")
        self.assertIn("Саша\nМой взгляд", reply.reply_text.await_args.args[0])
        await self.diary.open_day(self.msg, "15.01.2026 да -", DAY, "B")
        await self.diary.report(self.msg, "/days", "", DAY)
        self.assertIn("нет дней с описаниями", self.msg.reply_text.await_args.args[0])

    def test_existing_mixed_days_keep_signed_notes_on_migration(self):
        self.store.import_days([("2026-01-14", 1, "Только прежнее описание")])
        with self.mem.db:
            # Seed a row as it existed before the database enforced exclusive note formats.
            self.mem.db.execute("DROP TRIGGER diary_replace_unsigned_note_insert")
            self.mem.db.execute("""INSERT INTO diary_days(day,status,note,note_a,note_b,revision,
                                                          note_a_revision,note_b_revision)
                                   VALUES ('2026-01-15',0,'Прежнее','Мнение А','Мнение Б',7,5,7)""")
        for _ in range(2):
            store = DiaryStore(self.mem)
            entry = store.entry(DAY)
            self.assertEqual((entry["note"], entry["note_a"], entry["note_b"]), ("", "Мнение А", "Мнение Б"))
            self.assertEqual(
                (entry["revision"], entry["note_a_revision"], entry["note_b_revision"]), (8, 5, 7)
            )
            self.assertEqual(store.entry(date(2026, 1, 14))["note"], "Только прежнее описание")

    async def test_manual_entry_and_collection_lifecycle(self):
        self.assertEqual(len(self.store.photos(0, 100)), 14)
        await self.diary.kittens(self.msg, "list 2")
        self.assertIn("№14", self.msg.reply_text.await_args.args[0])
        for number in range(1, 15):
            await self.diary.kittens(self.msg, f"del {number}")
        await self.diary.open_day(self.msg, "2026-01-15 нет Вместе пили чай", DAY, "A")
        self.assertIn("пуста", self.msg.reply_text.await_args.args[0])
        self.assertIsNone(DiaryStore(self.mem).random_photo())
        self.msg.reply_to_message = NS(photo=[NS(file_unique_id="stable", file_id="telegram")])
        await self.diary.kittens(self.msg, "add")
        await self.diary.kittens(self.msg, "add")
        self.assertEqual(len(self.store.photos(0, 3)), 1)
        await self.diary.kittens(self.msg, "show 15")
        self.assertEqual(self.msg.reply_photo.await_args.kwargs["photo"], "telegram")
        await self.diary.open_day(self.msg, "2026-01-15 да", DAY, "A")
        await self.diary.open_day(self.msg, "2026-01-15 нет", DAY, "A")
        self.assertIn("без ссоры", self.msg.reply_photo.await_args.kwargs["caption"])
        await self.diary.open_day(self.msg, "2026-01-15 нет Чай и кино", DAY, "A")
        self.assertEqual(self.msg.reply_photo.await_count, 2)
        self.assertEqual(self.store.entry(DAY)["note_a"], "Чай и кино")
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
        self.store.save_status(DAY, True, 1, actor="A", note="Исправлено")
        self.assertEqual(self.store.import_days(rows), 0)
        self.assertEqual(self.store.entry(DAY)["note_a"], "Исправлено")
        self.assertEqual(self.store.entry(DAY)["note"], "")
        for period, counts in [("всё", (76, 5)), ("месяц", (30, 4)), ("неделя", (7, 2))]:
            stats = DiaryStats(self.store, period, DAY)
            self.assertEqual((stats.days, len(stats.statuses)), counts)
        await self.diary.report(self.msg, "/chart", "неделя", DAY)
        image = self.msg.reply_photo.await_args.kwargs
        self.assertEqual(Image.open(image["photo"]).format, "PNG")
        self.assertIn("Среди всех дней — 14,3% (1 из 7)", image["caption"])
        self.assertIn("Среди дней с общением — 50% (1 из 2)", image["caption"])
        self.assertIn("без отметки: 5", image["caption"])
        await self.diary.report(self.msg, "/stats", "неделя", DAY)
        self.assertIn(image["caption"], self.msg.reply_text.await_args.args[0])
        with self.assertRaises(ValueError):
            read_days(StringIO(data + data))

    async def test_report_buttons_edit_original_report_and_check_access(self):
        for command in ("stats", "chart"):
            await self.diary.report(self.msg, "/" + command, "всё время", DAY)
            sent = self.msg.reply_text if command == "stats" else self.msg.reply_photo
            buttons = sent.await_args.kwargs["reply_markup"].inline_keyboard[0]
            self.assertEqual([b.text for b in buttons], ["неделя", "месяц", "всё время"])
            for index, key in enumerate(("неделя", "месяц", "всё")):
                self.assertEqual(buttons[index].callback_data, f"report:{command}:{key}:0")
            update = self.query(buttons[0].callback_data, who=2)
            query = update.callback_query
            with patch("pair_pause.diary.datetime") as clock:
                clock.now.return_value = datetime(2026, 1, 16, 0, 1, tzinfo=timezone.utc)
                await self.diary.report_callback(update, None)
                clock.now.assert_called_once_with(timezone.utc)
            query.answer.assert_awaited_once()
            if command == "stats":
                result = query.edit_message_text.await_args.args[0]
                self.assertIn("Среди дней с общением — пока нет дней с общением", result)
            else:
                media = query.edit_message_media.await_args.kwargs["media"]
                self.assertEqual(Image.open(BytesIO(media.media.input_file_content)).format, "PNG")
                result = media.caption
            self.assertIn("10.01.2026 — 16.01.2026", result)
            self.assertIn("Среди всех дней — 0% (0 из 7)", result)
            self.assertEqual(sent.await_count, 1)
        outsider = self.query("report:stats:всё:0", who=3)
        await self.diary.report_callback(outsider, None)
        outsider.callback_query.edit_message_text.assert_not_awaited()
        wrong_group = self.query("report:chart:всё:0")
        wrong_group.callback_query.message = NS(chat=NS(id=-456))
        await self.diary.report_callback(wrong_group, None)
        wrong_group.callback_query.edit_message_media.assert_not_awaited()

    async def test_described_days_filters_and_utc_periods(self):
        self.store.import_days([
            ("2025-12-16", 1, "До начала месяца"),
            ("2025-12-17", 0, "Начало месяца"),
            ("2026-01-08", 2, "До начала недели"),
            ("2026-01-09", 1, "Начало недели"),
            ("2026-01-10", 2, "Отдельные планы"),
            ("2026-01-11", 0, ""),
            ("2026-01-12", 1, " \n\t"),
            ("2026-01-14", 0, ""),
            ("2026-01-16", 1, "Завтра"),
        ])
        self.store.save_status(DAY, 1, 0, actor="A", note="Я расстроилась")
        self.store.save_note(DAY, "B", "Мне нужна была пауза", 1)
        self.store.save_note(date(2026, 1, 14), "B", "Ходили гулять", 1)
        await self.diary.report(self.msg, "/days", "", DAY)
        sent = self.msg.reply_text.await_args
        text = sent.args[0]
        self.assertIn("Аня\nЯ расстроилась\n\nСаша\nМне нужна была пауза", text)
        self.assertIn("16.12.2025 · Была ссора\nДо начала месяца", text)
        self.assertNotIn("Прежняя запись без подписи", text)
        self.assertLess(text.index("Мне нужна была пауза"), text.index("Ходили гулять"))
        for excluded in ("11.01.2026", "12.01.2026", "Завтра", "Пока без описания"):
            self.assertNotIn(excluded, text)
        filters, periods = sent.kwargs["reply_markup"].inline_keyboard
        self.assertEqual([b.text for b in filters], ["Все дни", "Со ссорами", "Без ссор"])
        self.assertEqual([b.text for b in periods], ["неделя", "месяц", "всё время"])

        async def click(button):
            update = self.query(button.callback_data, who=2)
            with patch("pair_pause.diary.datetime") as clock:
                clock.now.return_value = datetime(2026, 1, 15, 23, 58, tzinfo=timezone.utc)
                await self.diary.report_callback(update, None)
                clock.now.assert_called_once_with(timezone.utc)
            return update.callback_query.edit_message_text.await_args

        month = await click(periods[1])
        self.assertIn("Начало месяца", month.args[0])
        self.assertNotIn("До начала месяца", month.args[0])
        peaceful = await click(month.kwargs["reply_markup"].inline_keyboard[0][2])
        self.assertIn("Начало месяца", peaceful.args[0])
        self.assertNotIn("Отдельные планы", peaceful.args[0])
        self.assertNotIn("Я расстроилась", peaceful.args[0])
        week = await click(peaceful.kwargs["reply_markup"].inline_keyboard[1][0])
        self.assertIn("Ходили гулять", week.args[0])
        self.assertNotIn("Начало месяца", week.args[0])
        quarrel = await click(week.kwargs["reply_markup"].inline_keyboard[0][1])
        self.assertIn("Начало недели", quarrel.args[0])
        self.assertIn("Я расстроилась", quarrel.args[0])
        self.assertNotIn("Ходили гулять", quarrel.args[0])
        all_days = await click(quarrel.kwargs["reply_markup"].inline_keyboard[0][0])
        self.assertIn("Отдельные планы", all_days.args[0])
        self.assertNotIn("До начала недели", all_days.args[0])

    async def test_days_pages_keep_dates_and_full_notes_and_recover_when_list_empties(self):
        self.store.save_status(DAY, 1, 0, actor="A", note="а" * MAX_NOTE)
        self.store.save_note(DAY, "B", "б" * MAX_NOTE, 1)
        self.store.import_days([("2026-01-14", 1, "Предыдущий день")])
        await self.diary.report(self.msg, "/days", "неделя", DAY)
        first = self.msg.reply_text.await_args
        oldest = first.kwargs["reply_markup"].inline_keyboard[-1][0]
        self.assertIn("15.01.2026 · Была ссора\nАня\n" + "а" * MAX_NOTE, first.args[0])
        self.assertLessEqual(len(first.args[0]), 4096)
        update = self.query(oldest.callback_data)
        with patch("pair_pause.diary.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 15, 22, tzinfo=timezone.utc)
            await self.diary.report_callback(update, None)
        second = update.callback_query.edit_message_text.await_args
        self.assertIn("15.01.2026 · Была ссора\nСаша\n" + "б" * MAX_NOTE, second.args[0])
        self.assertIn("14.01.2026 · Была ссора\nПредыдущий день", second.args[0])
        self.assertLessEqual(len(second.args[0]), 4096)
        self.assertEqual(
            second.kwargs["reply_markup"].inline_keyboard[-1][0].callback_data, "report:all:неделя:0"
        )
        await self.diary.report(self.msg, "/days", "неделя", DAY, page=1, category="peaceful")
        empty = self.msg.reply_text.await_args
        self.assertIn("нет дней с описаниями", empty.args[0])
        self.assertEqual(len(empty.kwargs["reply_markup"].inline_keyboard), 2)

    async def test_repeated_selection_and_calendar_paging_across_years(self):
        self.store.save_status(date(2024, 2, 29), True, 0)
        report = DiaryStats(self.store, "всё", DAY)
        self.assertEqual(report.calendar_pages, 6)
        pages = [report.calendar_months(i) for i in reversed(range(report.calendar_pages))]
        months = [month for page in pages for month in page]
        self.assertEqual(len(set(months)), 24)
        self.assertEqual((months[0], months[-1]), ((2024, 2), (2026, 1)))
        await self.diary.report(self.msg, "/chart", "все", DAY)
        previous = self.msg.reply_photo.await_args.kwargs["reply_markup"].inline_keyboard[1][0]
        self.assertEqual(previous.callback_data, "report:chart:всё:1")
        update = self.query(previous.callback_data)
        with patch("pair_pause.diary.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 15, tzinfo=self.cfg.zone)
            await self.diary.report_callback(update, None)
        buttons = update.callback_query.edit_message_media.await_args.kwargs["reply_markup"].inline_keyboard
        self.assertEqual(
            [b.callback_data for b in buttons[1]], ["report:chart:всё:2", "report:chart:всё:0"]
        )
        repeat = self.query("report:stats:неделя:0")
        repeat.callback_query.edit_message_text.side_effect = BadRequest("Message is not modified")
        await self.diary.report_callback(repeat, None)
        repeat.callback_query.answer.assert_awaited_once()

    def test_binary_schema_migration_keeps_notes_revisions_and_stale_buttons(self):
        with self.mem.db:
            self.mem.db.execute("DROP TABLE diary_days")
            self.mem.db.execute("""CREATE TABLE diary_days (
                day TEXT PRIMARY KEY, quarrel INTEGER NOT NULL CHECK(quarrel IN (0,1)),
                note TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 1)""")
            self.mem.db.execute("INSERT INTO diary_days VALUES ('2026-01-15',1,'Описание',7)")
        store = DiaryStore(self.mem)
        self.assertEqual(tuple(store.entry(DAY))[:4], ("2026-01-15", DayStatus.QUARREL, "Описание", 7))
        self.assertFalse(store.save_status(DAY, DayStatus.LOW_CONTACT, 6))
        self.assertTrue(store.save_status(DAY, DayStatus.LOW_CONTACT, 7))
        self.assertEqual(
            tuple(DiaryStore(self.mem).entry(DAY))[:4], ("2026-01-15", DayStatus.LOW_CONTACT, "Описание", 8)
        )
        self.assertEqual(read_days(StringIO("2026-01-15\t2\tОписание")), [("2026-01-15", 2, "Описание")])

    async def test_low_contact_button_notes_statistics_and_reward(self):
        self.diary.reward = AsyncMock()
        button = card(DAY, None, self.cfg.names)[1].inline_keyboard[1][0]
        self.assertEqual(button.text, "Почти не общались")
        await self.diary.callback(self.query(button.callback_data), None)
        self.assertEqual(self.store.entry(DAY)["status"], DayStatus.LOW_CONTACT)
        self.diary.reward.assert_not_awaited()
        reply = NS(reply_to_message=NS(message_id=80), text="Разные планы", reply_text=AsyncMock())
        await self.diary.note_reply(reply, False, "A")
        self.assertEqual(self.store.entry(DAY)["status"], DayStatus.LOW_CONTACT)
        self.store.import_days([("2026-01-13", 1, ""), ("2026-01-14", 0, "")])
        report = DiaryStats(self.store, "неделя", DAY)
        self.assertIn("Почти не общались: 1", report.summary())
        self.assertIn("Дней без отметки: 4", report.summary())
        self.assertIn("Среди всех дней — 14,3% (1 из 7)", report.summary())
        self.assertIn("Среди дней с общением — 50% (1 из 2)", report.summary())
        await self.diary.open_day(self.msg, "15.01.2026 нет", DAY, "A")
        self.diary.reward.assert_awaited_once()
        await self.diary.open_day(self.msg, "15.01.2026 серый", DAY, "A")
        self.assertEqual(self.store.entry(DAY)["note_a"], "Разные планы")
        self.diary.reward.assert_awaited_once()

    async def test_moscow_poll_after_midnight_targets_previous_utc_date(self):
        with patch("pair_pause.diary.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 16, 0, 29, tzinfo=self.cfg.zone)
            self.diary.settings("00:30")
            clock.now.return_value = datetime(2026, 1, 16, 0, 30, tzinfo=self.cfg.zone)
            await self.diary.deliver(self.bot)
            clock.now.assert_called_with(self.cfg.zone)
        posted = self.bot.send_message.await_args.kwargs
        self.assertIn("15.01.2026 (UTC)", posted["text"])
        self.assertEqual(
            posted["reply_markup"].inline_keyboard[1][0].callback_data, "diary:2026-01-15:0:low"
        )
