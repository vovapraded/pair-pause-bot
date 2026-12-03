import asyncio
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import httpx
from telegram import ChatPermissions, Update
from telegram.error import BadRequest

from pair_pause.analysis import AI, InvalidAnswer, advice_key, agreements, journal_notes, read_advice
from pair_pause.bot import PairBot
from pair_pause.config import Config
from pair_pause.import_history import ingest, read_export
from pair_pause.journal import Journal
from pair_pause.memory import Memory
from pair_pause.quota import DailyQuotaExceeded

UTC = timezone.utc
STAMP = 1_800_000_000


class BotTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cfg = Config(
            -1000000000123,
            (20, 30),
            ("Первый", "Второй"),
            ZoneInfo("UTC"),
            Path(temp.name) / "db",
            5,
            "dummy",
            "dummy",
            "https://test.local/chat",
            "dummy",
        )
        self.mem = Memory(self.cfg.path, self.cfg.chat)
        self.addCleanup(self.mem.db.close)
        self.ai = AsyncMock()
        self.ai.screen.return_value = None, False
        self.app = PairBot(self.cfg, self.mem, self.ai)
        self.bot = AsyncMock()
        self.bot.id = 99
        self.bot.username = "test_pair_bot"
        self.members = {uid: NS(status="member", user=NS(id=uid)) for uid in self.cfg.people}
        self.members[99] = NS(status="administrator", can_restrict_members=True)
        self.bot.get_chat_member.side_effect = lambda chat, uid: self.members[uid]
        self.bot.restrict_chat_member.side_effect = self.restrict
        self.ctx = NS(bot=self.bot)
        self.clock = patch("pair_pause.bot.now", return_value=STAMP)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def update(self, mid, who, text, chat=None):
        msg = NS(
            chat_id=chat or self.cfg.chat,
            from_user=NS(id=who, is_bot=False),
            sender_chat=None,
            chat=NS(type="supergroup"),
            text=text,
            caption=None,
            message_id=mid,
            date=datetime.fromtimestamp(STAMP, UTC),
            reply_text=AsyncMock(return_value=NS(message_id=mid + 1000)),
        )
        return NS(message=msg, update_id=mid)

    def restrict(self, chat, uid, permissions, until_date=None, **kwargs):
        member = NS(status="member", user=NS(id=uid))
        if not permissions.can_send_messages:
            member = NS(
                status="restricted",
                until_date=until_date,
                can_send_messages=False,
                is_member=True,
                user=NS(id=uid),
            )
        self.members[uid] = member
        return True

    def manual_release(self, uid, update_id, stamp=STAMP, by=50):
        old = self.members[uid]
        new = self.members[uid] = NS(status="member", user=NS(id=uid))
        return NS(
            update_id=update_id,
            chat_member=NS(
                chat=NS(id=self.cfg.chat),
                date=datetime.fromtimestamp(stamp, UTC),
                old_chat_member=old,
                new_chat_member=new,
                from_user=NS(id=by),
            ),
        )

    def release_button(self, uid, update_id, announcement=1002, chat=None):
        return NS(
            update_id=update_id,
            callback_query=NS(
                from_user=NS(id=uid),
                message=NS(message_id=announcement, chat=NS(id=chat or self.cfg.chat)),
                answer=AsyncMock(),
                edit_message_reply_markup=AsyncMock(),
            ),
        )

    async def conversation(self, tips, items=None):
        await self.app.message(self.update(1, 20, "Первое сообщение"), self.ctx)
        self.ai.screen.return_value = "Второе сообщение", False
        self.ai.archive.return_value = items or [], []
        self.ai.guide.return_value = tips
        msg = self.update(2, 30, "Второе сообщение")
        await self.app.message(msg, self.ctx)
        return msg.message.reply_text.await_args_list

    async def test_personal_tips_are_two_escaped_spoilers_and_equal_deadlines(self):
        calls = await self.conversation((None, "Прочти <фразу>.", "Сделай паузу & подумай."))
        self.assertEqual(len(calls), 3)
        self.assertIn("<tg-spoiler>Прочти &lt;фразу&gt;.", calls[1].args[0])
        self.assertIn("&amp;", calls[2].args[0])
        restrictions = self.bot.restrict_chat_member.await_args_list
        self.assertEqual([x.args[1] for x in restrictions], [20, 30])
        self.assertEqual(restrictions[0].kwargs["until_date"], restrictions[1].kwargs["until_date"])

    async def test_shared_advice_and_owner_fallback(self):
        self.bot.get_chat_member.side_effect = [
            NS(can_restrict_members=True),
            NS(status="creator"),
            NS(status="member"),
        ]
        calls = await self.conversation(("Выберите время разговора.", None, None))
        self.assertEqual(len(calls), 2)
        self.assertIn("добровольную", calls[0].args[0])
        self.assertEqual(calls[1].args[0], "Выберите время разговора.")
        self.bot.restrict_chat_member.assert_not_awaited()

    async def test_confirmed_pause_starts_before_guidance_even_if_provider_fails(self):
        async def fail(*args):
            self.assertEqual(self.bot.restrict_chat_member.await_count, 2)
            raise httpx.ReadTimeout("test")

        self.ai.guide.side_effect = fail
        calls = await self.conversation(None)
        self.assertEqual(len(calls), 1)
        self.assertIn("на 5 мин.", calls[0].args[0])
        self.assertEqual(self.mem.state("pause_until"), STAMP + 300)

    async def test_failure_on_second_restriction_releases_first(self):
        deadline = None

        def restrict(chat, uid, permissions, **kwargs):
            nonlocal deadline
            if uid == 30:
                raise BadRequest("admin")
            if "until_date" in kwargs:
                deadline = kwargs["until_date"]

        def member(chat, uid):
            if uid == 99:
                return NS(can_restrict_members=True)
            return (
                NS(status="restricted", can_send_messages=False, until_date=deadline)
                if deadline
                else NS(status="member")
            )

        self.bot.restrict_chat_member.side_effect = restrict
        self.bot.get_chat_member.side_effect = member
        result = await self.app.mute_pair(self.bot, "supergroup", STAMP + 300)
        self.assertIn("добровольную", result)
        self.assertTrue(self.bot.restrict_chat_member.await_args.args[2].can_send_messages)

    async def test_no_other_chat_or_member_and_no_replay(self):
        for who, chat in ((40, self.cfg.chat), (20, -1234)):
            await self.app.message(self.update(1, who, "секрет", chat), self.ctx)
        self.assertEqual(self.mem.window(), [])
        calls = await self.conversation(("Дайте друг другу время.", None, None))
        self.assertTrue(calls)
        for mid in (2, 3):
            m = self.update(mid, 20, "Повтор")
            await self.app.message(m, self.ctx)
            m.message.reply_text.assert_not_awaited()
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)

    async def test_daily_quota_rejection_notifies_even_if_analytics_lags(self):
        req = httpx.Request("POST", "https://test.local/chat")
        res = httpx.Response(429, request=req)
        self.ai.screen.side_effect = DailyQuotaExceeded("quota", request=req, response=res)
        await self.app.message(self.update(1, 20, "Начало"), self.ctx)
        await self.app.message(self.update(2, 30, "Ответ"), self.ctx)
        self.bot.send_message.assert_awaited_once()
        self.assertIn("квота Workers AI исчерпана", self.bot.send_message.await_args.kwargs["text"])
        await self.app.quota.notify(self.bot)
        self.bot.send_message.assert_awaited_once()
        self.bot.restrict_chat_member.assert_not_awaited()

    async def test_mention_writes_memory_with_quota_backoff_and_is_never_moderated(self):
        self.app.backoff_until = STAMP + 100
        note = self.update(1, 20, "@TEST_PAIR_BOT, добавь что мы договорились не говорить «глупости».")
        for update in (note, note, self.update(2, 40, "@test_pair_bot запомни чужая запись")):
            await self.app.message(update, self.ctx)
        cmd = self.update(3, 30, "/memory")
        await self.app.command(cmd, self.ctx)
        answer = cmd.message.reply_text.await_args.args[0]
        self.assertIn("Первый", answer)
        self.assertEqual(answer.count("мы договорились"), 1)
        self.assertNotIn("чужая запись", answer)
        self.assertEqual(self.mem.window(), [])
        self.ai.screen.assert_not_awaited()

    async def test_neutral_target_after_a_gap_does_not_trigger_a_pause(self):
        prior = self.update(1, 20, "Ты опять всё испортил!")
        prior.message.date = datetime.fromtimestamp(STAMP - 720, UTC)
        await self.app.message(prior, self.ctx)
        update = self.update(2, 30, "Сегодня мы сравнивали оценки текстов на занятии.")
        await self.app.message(update, self.ctx)
        current, previous, _, _ = self.ai.screen.await_args.args
        self.assertEqual(current["id"], 2)
        self.assertNotIn(1, [row["id"] for row in previous])
        update.message.reply_text.assert_not_awaited()
        self.bot.restrict_chat_member.assert_not_awaited()
        self.assertEqual(self.mem.state("pause_until"), 0)

    async def test_feedback_two_people_can_change_vote_and_it_reaches_future_checks(self):
        calls = await self.conversation(("Выберите время.", None, None))
        buttons = calls[0].kwargs["reply_markup"].inline_keyboard[0]
        self.assertEqual([b.callback_data for b in buttons], ["pause:yes", "pause:no"])
        for uid, chat, vote in (
            (20, self.cfg.chat, "yes"),
            (20, self.cfg.chat, "no"),
            (30, self.cfg.chat, "yes"),
            (50, self.cfg.chat, "no"),
            (30, -400, "no"),
        ):
            q = NS(
                message=NS(chat=NS(id=chat), message_id=1002),
                from_user=NS(id=uid),
                data="pause:" + vote,
                answer=AsyncMock(),
            )
            await self.app.feedback(NS(callback_query=q), self.ctx)
        app = PairBot(self.cfg, self.mem, self.ai)
        with patch("pair_pause.bot.now", return_value=STAMP + 301):
            update = self.update(3, 30, "Продолжение спора")
            update.message.date = datetime.fromtimestamp(STAMP + 301, UTC)
            await app.message(update, self.ctx)
        self.assertEqual(
            self.ai.screen.await_args.args[2],
            [{"excerpt": "Второе сообщение", "appropriate": 1, "unnecessary": 1}],
        )

    async def test_classifier_cannot_mute_on_old_evidence(self):
        ai = AI(None, self.cfg)
        current = {"text": "На семинаре обсуждали отзывы покупателей."}
        ai.call = AsyncMock(return_value={"target": "partner", "cue": "Ты всё выдумал"})
        self.assertEqual(await ai.screen(current, [{"text": "Ты всё выдумал"}], []), (None, False))
        ai.call.return_value = {"target": "continuation", "cue": "отзывы"}
        self.assertEqual(await ai.screen(current, [], []), (None, False))

    async def test_failure_and_stale_dialogue_never_mute(self):
        await self.app.message(self.update(1, 20, "Начало"), self.ctx)
        self.ai.screen.side_effect = InvalidAnswer()
        await self.app.message(self.update(2, 30, "Ответ"), self.ctx)
        self.ai.screen.side_effect = None
        self.ai.screen.return_value = "Второе сообщение", False
        self.ai.review.return_value = True, [], []
        msg = self.update(3, 30, "Давнее")
        msg.message.date = datetime.fromtimestamp(STAMP - 121, UTC)
        await self.app.message(msg, self.ctx)
        self.bot.restrict_chat_member.assert_not_awaited()

    async def test_commands_survive_restart_and_forget(self):
        await self.app.message(
            self.update(1, 20, "@test_pair_bot добавь что завтра встречаемся у театра"), self.ctx
        )
        await self.app.message(
            self.update(2, 20, "@test_pair_bot добавь что предупреждаем заранее о поездках"), self.ctx
        )
        reopened = Memory(self.cfg.path, self.cfg.chat)
        self.addCleanup(reopened.db.close)
        journal = Journal(reopened)
        self.assertEqual(len(journal.entries()), 2)
        await self.app.command(self.update(3, 30, "/forget 2"), self.ctx)
        self.assertEqual(len(journal.entries()), 1)
        self.assertNotIn("предупреждаем", journal.path.read_text())
        with self.assertRaises(ValueError):
            Memory(self.cfg.path, -555)

    async def test_pause_survives_omitted_memory_flag(self):
        ai = AI(None, self.cfg)
        ai.call = AsyncMock(return_value={"target": "partner", "cue": "грубиян"})
        self.assertEqual(await ai.screen({"text": "Ты грубиян!"}, [], []), ("грубиян", False))
        ai.call.assert_awaited_once()

    async def test_freeform_clarification_persists_and_can_remove_more_than_one_note(self):
        j = self.app.journal
        for i in (1, 2):
            j.record([("manual", {"actor": "A", "id": i, "time": "2026-12-03"}, f"Настроить звонок {i}.")])
        self.ai.memory_request.side_effect = [
            {"op": "ask", "text": "Забыть оба звонка или только утренний?"},
            {"op": "delete", "ids": [1, 2]},
        ]
        req = self.update(10, 20, "@test_pair_bot поменяй записи о звонке")
        await self.app.message(req, self.ctx)
        self.assertIn("оба звонка", req.message.reply_text.await_args.args[0])
        self.assertEqual(len(j.entries()), 2)
        reply = self.update(11, 20, "Удали оба")
        reply.message.reply_to_message = NS(message_id=1010)
        await PairBot(self.cfg, self.mem, self.ai).message(reply, self.ctx)
        self.assertEqual(j.entries(), [])
        self.assertEqual(self.ai.memory_request.await_args.args[0][-2]["role"], "assistant")

    async def test_daily_compaction_expiry_dedup_trivial_and_protected_entries(self):
        j = self.app.journal
        notes = [
            ("moment", "Пакет доставили утром."),
            ("helped", "Совместная прогулка помогла."),
            ("manual", "В выходные получится позвонить."),
            ("manual", "В выходные получится позвонить."),
        ]
        for i, (kind, body) in enumerate(notes, 1):
            j.record([(kind, {"actor": "A", "id": i, "time": "2026-04-03"}, body)])
        j.agreements(
            [("Встретиться у театра", "2026-04-03", [1, 2])],
            [{"id": 1, "stamp": STAMP}, {"id": 2, "stamp": STAMP}],
            UTC,
        )
        self.ai.tidy.return_value = {"trivial": [1, 2, 4, 999], "duplicates": [{"remove": 2, "keep": 4}]}
        self.assertEqual(await j.compact(self.ai, "2026-05-01"), 3)
        self.assertEqual([r["id"] for r in j.entries()], [2, 4])
        self.assertEqual(
            j.record([("moment", {"actor": "A", "id": 1, "time": "2026-04-03"}, notes[0][1])]), 0
        )
        self.assertNotIn("театр", j.path.read_text())

    def test_existing_markdown_and_legacy_agreements_migrate_once(self):
        path = self.cfg.path.with_name("old") / "db"
        mem = Memory(path, self.cfg.chat)
        self.addCleanup(mem.db.close)
        md = path.with_name("memory.md")
        md.write_text("# Память разговора\n\n- 2026-01-01 · Важный момент · A · #30 — Смена работы.\n")
        with mem.db:
            mem.db.execute(
                "CREATE TABLE agreements(id INTEGER PRIMARY KEY,proof TEXT,day TEXT,recorded TEXT,text TEXT,removed INTEGER)"
            )
            mem.db.execute(
                "INSERT INTO agreements VALUES(1,'old-1',NULL,'2026-03-01','Звонить по воскресеньям',0)"
            )
            mem.db.execute("INSERT INTO agreements VALUES(2,'old-2',NULL,'2026-03-01','',1)")
        for _ in range(2):
            j = Journal(mem)
            self.assertEqual(len(j.entries()), 2)
            self.assertIn("Звонить по воскресеньям", md.read_text())
            self.assertIn("Смена работы", md.read_text())
        self.assertEqual(
            j.record([("moment", {"actor": "A", "id": 30, "time": "2026-01-01"}, "Смена работы.")]), 0
        )

    async def test_messages_and_edits_during_pause_are_analyzed_without_extending_mute(self):
        await self.conversation(("Выберите время разговора.", None, None))
        deadline = self.mem.state("pause_until")
        self.ai.screen.return_value = "Купить билеты", True
        self.ai.archive.return_value = [("Купить билеты", None, [2, 3])], []
        await self.app.message(self.update(3, 20, "Да, купим билеты."), self.ctx)
        self.assertEqual(self.app.journal.entries()[0]["body"], "Купить билеты")
        message = self.update(1, 20, "Уточняю про билеты.").message
        message.edit_date = datetime.fromtimestamp(STAMP + 1, UTC)
        update = NS(message=None, edited_message=message, update_id=4)
        await self.app.message(update, self.ctx)
        await self.app.message(update, self.ctx)
        self.assertEqual(self.ai.screen.await_args.args[0]["text"], message.text)
        self.assertIn("edited_at", self.ai.screen.await_args.args[0])
        self.assertEqual(self.ai.screen.await_count, 4)
        self.assertEqual(self.ai.guide.await_count, 1)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)
        self.assertEqual(self.mem.state("pause_until"), deadline)
        message.reply_text.assert_not_awaited()

    async def test_manual_unmute_rearms_for_new_update_in_same_second_after_restart(self):
        await self.conversation(None)
        old_event = self.manual_release(20, 10)
        fresh_db = Memory(self.cfg.path, self.cfg.chat)
        self.addCleanup(fresh_db.db.close)
        bot = PairBot(self.cfg, fresh_db, self.ai)
        await bot.member_changed(old_event, self.ctx)
        self.assertEqual(self.mem.state("pause_until"), STAMP)
        await bot.message(self.update(8, 30, "Предыдущая реплика"), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)
        self.ai.screen.return_value = None, False
        await bot.message(self.update(11, 20, "Спокойное сообщение"), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)
        self.ai.screen.return_value = "Новый выпад", False
        await bot.message(self.update(12, 20, "Новый выпад"), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 4)
        await bot.member_changed(old_event, self.ctx)
        self.assertEqual(self.mem.state("pause_until"), STAMP + 300)
        self.assertTrue(all(self.members[uid].status == "restricted" for uid in self.cfg.people))

    async def test_missing_membership_update_is_reconciled_on_new_attack(self):
        await self.conversation(None)
        self.manual_release(30, 2000)
        # Both messages were sent during the old window, only the second follows its announcement.
        await self.app.message(self.update(3, 30, "Запоздалая проверка"), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)
        with patch("pair_pause.bot.now", return_value=STAMP + 60):
            attack = self.update(1005, 30, "Ещё выпад")
            attack.message.date = datetime.fromtimestamp(STAMP + 60, UTC)
            await self.app.message(attack, self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 4)
        for uid in self.cfg.people:
            self.assertEqual(int(self.members[uid].until_date.timestamp()), STAMP + 360)

    async def test_inflight_decision_ignores_attack_before_telegram_release_event(self):
        await self.conversation(None)
        started, finish = asyncio.Event(), asyncio.Event()

        async def screen(*args):
            started.set()
            await finish.wait()
            return "Выпад", False

        self.ai.screen.side_effect = screen
        job = asyncio.create_task(self.app.message(self.update(3, 30, "Выпад"), self.ctx))
        try:
            await asyncio.wait_for(started.wait(), 1)
            self.manual_release(20, 4)
            user = {"id": 20, "is_bot": False, "first_name": "A"}
            restricted = {
                "status": "restricted",
                "user": user,
                "is_member": True,
                "until_date": STAMP + 300,
                **ChatPermissions.no_permissions().to_dict(),
            }
            event = Update.de_json(
                {
                    "update_id": 4,
                    "chat_member": {
                        "chat": {"id": self.cfg.chat, "type": "supergroup"},
                        "from": {"id": 50, "is_bot": False, "first_name": "Admin"},
                        "date": STAMP,
                        "old_chat_member": restricted,
                        "new_chat_member": {"status": "member", "user": user},
                    },
                },
                None,
            )
            await self.app.member_changed(event, self.ctx)
        finally:
            finish.set()
            await job
        self.assertEqual(self.mem.state("release_update"), 4)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)

    async def test_release_button_is_bound_to_current_pause_and_other_participant(self):
        calls = await self.conversation(None)
        button = calls[0].kwargs["reply_markup"].inline_keyboard[1][0]
        self.assertEqual((button.text, button.callback_data), ("Снять мут с обоих", "pause:release"))
        for uid, mid, chat in ((30, 1002, None), (40, 1002, None), (20, 1001, None), (20, 1002, -321)):
            update = self.release_button(uid, 10, mid, chat)
            await self.app.release(update, self.ctx)
            update.callback_query.answer.assert_awaited_once()
            self.assertEqual(self.bot.restrict_chat_member.await_count, 2)
        allowed = self.release_button(20, 11)
        await self.app.release(allowed, self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 4)
        self.assertTrue(all(self.members[uid].status == "member" for uid in self.cfg.people))
        keyboard = allowed.callback_query.edit_message_reply_markup.await_args.kwargs["reply_markup"]
        self.assertEqual(
            [b.callback_data for row in keyboard.inline_keyboard for b in row], ["pause:yes", "pause:no"]
        )
        await self.app.message(self.update(9, 20, "Старый выпад"), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 4)
        await self.app.message(self.update(12, 20, "Новый выпад"), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 6)
        for uid, mid in ((20, 1012), (30, 1002)):
            await self.app.release(self.release_button(uid, 14, mid), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 6)
        await self.app.release(self.release_button(30, 15, 1012), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 8)

    async def test_unrelated_or_bot_member_update_does_not_cancel_pause(self):
        await self.conversation(None)
        event = self.manual_release(20, 15, by=self.bot.id)
        await self.app.member_changed(event, self.ctx)
        event.chat_member.from_user = NS(id=50)
        event.chat_member.old_chat_member.until_date = datetime.fromtimestamp(STAMP + 800, UTC)
        await self.app.member_changed(event, self.ctx)
        self.assertEqual(self.mem.state("pause_until"), STAMP + 300)
        self.assertEqual(self.mem.state("release_update"), 0)

    async def test_button_preserves_external_mute_and_retries_partial_failure(self):
        await self.conversation(None)

        def restrict(chat, uid, permissions, **kwargs):
            if uid == 30:
                raise BadRequest("failed")
            return self.restrict(chat, uid, permissions, **kwargs)

        self.bot.restrict_chat_member.side_effect = restrict
        click = self.release_button(20, 10)
        await self.app.release(click, self.ctx)
        click.callback_query.edit_message_reply_markup.assert_not_awaited()
        self.assertEqual(self.members[20].status, "member")
        self.assertEqual(self.members[30].status, "restricted")
        self.assertEqual(self.mem.state("pause_message"), 1002)
        # A moderator replaced the remaining restriction with their own before the retry.
        self.members[30].until_date = datetime.fromtimestamp(STAMP + 800, UTC)
        await self.app.release(self.release_button(20, 11), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 4)
        self.assertEqual(self.members[30].status, "restricted")
        self.assertEqual(self.mem.state("pause_message"), 0)

    async def test_voluntary_pause_can_be_ended_by_recipient(self):
        self.members[20].status = "creator"
        calls = await self.conversation(None)
        self.assertEqual(calls[0].kwargs["reply_markup"].inline_keyboard[1][0].text, "Завершить паузу")
        await self.app.release(self.release_button(20, 10), self.ctx)
        self.assertEqual(self.mem.state("release_update"), 10)
        self.bot.restrict_chat_member.assert_not_awaited()

    async def test_unanswered_messages_can_trigger_pause_and_restart_at_deadline(self):
        for mid in (1, 2):
            await self.app.message(self.update(mid, 30, "Оставлю записку у двери."), self.ctx)
        self.assertEqual(self.ai.screen.await_count, 2)
        self.bot.restrict_chat_member.assert_not_awaited()
        self.ai.screen.return_value = "Второе сообщение", False
        self.ai.review.return_value = True, [], []
        self.ai.guide.return_value = ("Выберите, когда вернуться к разговору.", None, None)
        msg = self.update(3, 30, "Ты безнадёжный, всё портишь!")
        await self.app.message(msg, self.ctx)
        self.assertEqual(self.ai.screen.await_args.args[0]["actor"], "B")
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)
        self.assertEqual(msg.message.reply_text.await_count, 2)
        self.assertEqual(self.mem.state("pause_until"), STAMP + 300)
        with patch("pair_pause.bot.now", return_value=STAMP + 301):
            for mid, delta in [(4, 299), (5, 301)]:
                msg = self.update(mid, 30, "От тебя одни проблемы!")
                msg.message.date = datetime.fromtimestamp(STAMP + delta, UTC)
                await self.app.message(msg, self.ctx)
                self.assertEqual(self.bot.restrict_chat_member.await_count, 2 if mid == 4 else 4)

    async def test_slow_first_decision_does_not_hold_up_new_message_or_double_mute(self):
        slow_started, release = asyncio.Event(), asyncio.Event()
        tasks = []

        def submit(job, *, update):
            tasks.append(asyncio.create_task(job))

        async def screen(current, previous, ratings, parent):
            if current["id"] == 1:
                slow_started.set()
                await release.wait()
            return current["text"], False

        self.ctx.application = NS(create_task=submit)
        self.ai.screen.side_effect = screen
        self.ai.guide.return_value = None
        old = self.update(1, 20, "Первый выпад")
        new = self.update(2, 30, "Ответный выпад")
        new.message.reply_to_message = old.message
        await self.app.message(old, self.ctx, dispatch=True)
        await asyncio.wait_for(slow_started.wait(), 1)
        try:
            await self.app.message(new, self.ctx, dispatch=True)
            await asyncio.wait_for(tasks[1], 1)
            self.assertEqual(self.ai.screen.await_args.args[3], {"actor": "A", "text": "Первый выпад"})
            self.assertEqual(self.bot.restrict_chat_member.await_count, 2)
            new.message.reply_text.assert_awaited_once()
            self.assertFalse(tasks[0].done())
        finally:
            release.set()
            await asyncio.gather(*tasks)
        old.message.reply_text.assert_not_awaited()
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)

    async def test_slow_result_cannot_mute_for_a_replaced_message(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def screen(current, *args):
            if current["text"] == "Старая версия":
                started.set()
                await release.wait()
                return "Старая версия", False
            return None, False

        self.ai.screen.side_effect = screen
        job = asyncio.create_task(self.app.message(self.update(1, 20, "Старая версия"), self.ctx))
        await asyncio.wait_for(started.wait(), 1)
        try:
            edit = self.update(1, 20, "Исправленная версия").message
            edit.edit_date = datetime.fromtimestamp(STAMP + 1, UTC)
            await self.app.message(NS(message=None, edited_message=edit, update_id=2), self.ctx)
        finally:
            release.set()
            await job
        self.bot.restrict_chat_member.assert_not_awaited()

    def test_existing_cooldown_migrates_once_to_actual_pause_end(self):
        self.mem.state_set("next_pause", STAMP + 600)
        for _ in range(2):
            db = Memory(self.cfg.path, self.cfg.chat)
            self.assertEqual(db.state("pause_until"), STAMP + 300)
            self.assertEqual(db.state("next_pause"), 0)
            db.db.close()

    async def test_saved_outcome_is_used_on_first_hostile_message_after_restart(self):
        body = "Мне помогло сверить расписание поездов вместе."
        row = {"id": 1, "actor": "A", "time": "2026-04-15", "text": body}
        raw = {
            "kind": "helped",
            "id": 1,
            "quote": body,
            "action_id": 1,
            "action_quote": "сверить расписание поездов вместе",
        }
        self.ai.screen.return_value = None, True
        self.ai.archive.return_value = [], journal_notes([raw], [row], {1})
        await self.app.message(self.update(1, 20, body), self.ctx)
        path = self.cfg.path.with_name("memory.md")
        self.assertIn("Что помогло", path.read_text())
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(Journal(self.mem).record(self.ai.archive.return_value[1]), 0)
        self.ai.archive.reset_mock()
        self.ai.screen.return_value = "достало", False
        self.ai.guide.return_value = ("Сверьте расписание поездов.", None, None)
        app = PairBot(self.cfg, self.mem, self.ai)
        m = self.update(2, 30, "Как же достало, что ты опять врёшь про билеты!")
        await app.message(m, self.ctx)
        self.ai.archive.assert_not_awaited()
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)
        self.assertIn(body, self.ai.guide.await_args.args[1]["memory.md"][0])

    def test_journal_rejects_unconfirmed_outcomes_and_wrong_sources(self):
        action = {"id": 1, "actor": "A", "time": "2026-04-15", "text": "Посмотрим расписание вместе."}
        note = {"kind": "helped", "id": 2, "action_id": 1, "action_quote": "расписание вместе"}
        for body in ("Вдруг это поможет?", "Мне это не помогло.", "Мне это помогло бы."):
            reply = {**action, "id": 2, "actor": "B", "text": body}
            self.assertFalse(journal_notes([{**note, "quote": body}], [action, reply], {2}))
        reply = {**action, "id": 2, "actor": "B", "text": "Да, это помогло."}
        note["quote"] = reply["text"]
        rows = [action, reply]
        self.assertIn("расписание вместе", journal_notes([note], rows, {2})[0][2])
        self.assertFalse(journal_notes([note], rows, {1}))
        self.assertFalse(journal_notes([{**note, "action_quote": "переписать билет"}], rows, {2}))
        self.assertFalse(journal_notes([{**note, "action_id": None}], rows, {2}))

    def test_solo_advice_requires_real_evidence_only_from_present_speakers(self):
        for speaker, silent in (("A", "B"), ("B", "A")):
            rows = [{"actor": speaker, "text": "Вечно ты забываешь ключи!"}]
            data = {
                "anchor" + speaker: "забываешь ключи",
                "anchor" + silent: "",
                "A": "Выбери одно действие с ключами.",
                "B": "Выбери время для ответа.",
            }
            self.assertEqual(read_advice(data, rows, set()), (None, data["A"], data["B"]))
            for field in ("anchor" + speaker, "anchor" + silent):
                with self.assertRaises(InvalidAnswer):
                    read_advice({**data, field: "Я всё исправлю!"}, rows, set())

    async def test_generic_and_repeated_guidance_retried_or_suppressed(self):
        ai = AI(None, self.cfg)
        generic = {
            "anchorA": "билеты",
            "anchorB": "время отправления",
            "common": "Сделайте перерыв в обсуждении технических деталей. Дайте друг другу время остыть перед продолжением разговора.",
        }
        specific = {
            "anchorA": "билеты",
            "anchorB": "время отправления",
            "common": "",
            "A": "Уточни, на какой поезд нужны билеты.",
            "B": "Проверь время отправления до покупки.",
        }
        messages = [
            {"id": 1, "actor": "A", "text": "Кто купит билеты на поезд?"},
            {"id": 2, "actor": "B", "text": "Проверю время отправления."},
        ]
        ai.call = AsyncMock(side_effect=[generic, specific])
        self.assertEqual(await ai.guide(messages, [], set()), (None, specific["A"], specific["B"]))
        ai.call = AsyncMock(side_effect=[specific, {**specific, "anchorA": "время отправления"}])
        self.assertIsNone(await ai.guide(messages, [], {advice_key(specific["A"])}))
        self.assertEqual(ai.call.await_count, 2)

    def test_edit_can_refresh_old_message_without_advancing_live_cursor(self):
        self.mem.add_message(9, "A", STAMP, "Новое", STAMP)
        self.assertTrue(self.mem.add_message(4, "B", STAMP - 86400, "Уточнение", STAMP, edited_at=STAMP))
        self.assertFalse(
            self.mem.add_message(4, "B", STAMP - 86400, "Устаревшее", STAMP, edited_at=STAMP - 1)
        )
        self.assertEqual(self.mem.state("last_live"), 9)
        self.mem.remove_recent(4, "B")
        self.assertEqual([m["id"] for m in self.mem.window()], [9])

    async def test_ai_input_and_malformed_output(self):
        def reply(req):
            data = json.loads(req.content)
            self.assertEqual(data["messages"][0]["role"], "system")
            self.assertEqual(data["messages"][1]["role"], "user")
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"tension":"true"}'}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            with self.assertRaises(InvalidAnswer):
                await AI(client, self.cfg).screen({"text": "реплика"}, [], [])

    async def test_import_persistence_dedup_and_no_telegram(self):
        export = {
            "type": "private_supergroup",
            "id": 123,
            "messages": [
                {
                    "type": "message",
                    "id": i,
                    "from_id": f"user{u}",
                    "date_unixtime": str(STAMP),
                    "text": [{"type": "bold", "text": "реплика"}],
                }
                for i, u in [(10, 20), (11, 40), (12, 30)]
            ],
        }
        rows = read_export(export, self.cfg)
        self.assertEqual([r["id"] for r in rows], [10, 12])
        self.ai.archive.return_value = [("Бронировать заранее", None, [10, 12])], []
        self.assertEqual(await ingest(self.mem, self.ai, self.cfg, rows, "import:test"), 1)
        self.assertEqual(await ingest(self.mem, self.ai, self.cfg, rows, "import:test"), 0)
        self.assertEqual(self.ai.archive.await_count, 1)
        self.assertEqual(self.mem.window(), [])
        self.app.journal.remove(self.app.journal.entries())
        self.assertEqual(await ingest(self.mem, self.ai, self.cfg, rows, "import:other"), 0)
        with self.assertRaises(ValueError):
            read_export({**export, "id": 456}, self.cfg)

    def test_only_agreements_with_mutual_evidence(self):
        rows = [{"actor": "A", "id": 1}, {"actor": "A", "id": 2}, {"actor": "B", "id": 3}]
        items = [
            {"text": "Ужин в семь", "day": "2026-12-03", "ids": ids} for ids in ((1, 2), (1, 99), (1, 3))
        ]
        for item in items:
            item["ids"] = list(item["ids"])
        self.assertEqual(len(agreements(items, rows, {3})), 1)
        self.assertEqual(agreements(items, rows, {99}), [])
        self.mem.add_message(1, "A", STAMP, "Текст", STAMP)
        self.mem.prune(STAMP + 2701)
        self.assertEqual(self.mem.window(), [])
