import asyncio
import json
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import DEFAULT, AsyncMock, patch
from zoneinfo import ZoneInfo

import httpx
from telegram import ChatPermissions, MessageEntity, TextQuote, Update
from telegram.error import BadRequest, RetryAfter, TimedOut

from pair_pause.analysis import AI, InvalidAnswer, advice_key, read_advice
from pair_pause.bot import MuteResult, PairBot, focus_seconds
from pair_pause.config import Config
from pair_pause.import_history import read_export
from pair_pause.memory import Memory, Moderation
from pair_pause.quota import DailyQuotaExceeded
from pair_pause.semantic import DIM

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
        self.ai.screen.return_value = None
        self.app = PairBot(self.cfg, self.mem, self.ai)
        self.bot = AsyncMock()
        self.bot.id = 99
        self.bot.username = "test_pair_bot"
        self.members = {uid: NS(status="member", user=NS(id=uid)) for uid in self.cfg.people}
        self.members[99] = NS(status="administrator", can_restrict_members=True, can_delete_messages=True)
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
            reply_text=AsyncMock(return_value=NS(message_id=mid + 1000, edit_text=AsyncMock())),
            delete=AsyncMock(),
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
                id=str(update_id),
                data="focus:remember",
                from_user=NS(id=uid),
                message=NS(message_id=announcement, chat=NS(id=chat or self.cfg.chat)),
                answer=AsyncMock(),
                edit_message_reply_markup=AsyncMock(),
                edit_message_text=AsyncMock(),
            ),
        )

    async def conversation(self, tips):
        await self.app.message(self.update(1, 20, "Первое сообщение"), self.ctx)
        self.ai.screen.return_value = "Второе сообщение"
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
        plan = await self.app.mute_plan(self.bot, "supergroup")
        result = await self.app.mute_pair(self.bot, plan, STAMP + 300)
        self.assertIs(result, MuteResult.UNAVAILABLE)
        self.assertTrue(self.bot.restrict_chat_member.await_args.args[2].can_send_messages)

    async def test_mute_requires_a_confirmed_release_button(self):
        self.ai.screen.return_value = "Выпад"
        for mid, error in enumerate((RetryAfter(1), TimedOut(), BadRequest("deleted")), 1):
            update = self.update(mid, 20, "Выпад")
            update.message.reply_text.side_effect = error
            with self.assertRaises(type(error)):
                await self.app.message(update, self.ctx)
            self.bot.restrict_chat_member.assert_not_awaited()
            self.assertEqual(self.mem.state("pause_until"), 0)

    async def test_rejected_mute_updates_the_delivered_card(self):
        self.bot.restrict_chat_member.side_effect = BadRequest("cannot restrict")
        self.ai.screen.return_value = "Выпад"
        self.ai.guide.return_value = None
        update = self.update(1, 20, "Выпад")
        await self.app.message(update, self.ctx)
        edit = update.message.reply_text.return_value.edit_text.await_args
        self.assertIn("добровольную", edit.args[0])
        self.assertEqual(edit.kwargs["reply_markup"].inline_keyboard[-1][0].text, "Завершить паузу")

    async def test_edit_during_permission_check_or_first_mute_cancels_pause(self):
        self.ai.screen.return_value = "Выпад"

        def member(chat, uid):
            self.mem.add_message(1, "A", STAMP, "Спасибо", STAMP, edited_at=STAMP)
            return self.members[uid]

        self.bot.get_chat_member.side_effect = member
        first = self.update(1, 20, "Выпад")
        await self.app.message(first, self.ctx)
        self.bot.restrict_chat_member.assert_not_awaited()
        first.message.reply_text.assert_not_awaited()

        def restrict(*args, **kwargs):
            self.assertEqual(self.mem.state("pause_message"), 1002)
            self.mem.exclude_message(2, "A", STAMP, STAMP)
            return self.restrict(*args, **kwargs)

        self.bot.get_chat_member.side_effect = lambda chat, uid: self.members[uid]
        self.bot.restrict_chat_member.side_effect = restrict
        await self.app.message(self.update(2, 20, "Выпад"), self.ctx)
        self.assertEqual([c.args[1] for c in self.bot.restrict_chat_member.await_args_list], [20, 20])
        self.assertEqual(self.members[20].status, "member")
        self.assertEqual(self.mem.state("pause_message"), 0)

    async def test_moderation_sees_long_message_and_edit_after_1600_characters(self):
        prefix = "A" * 4000
        await self.app.message(self.update(1, 20, prefix + "Привет"), self.ctx)
        self.assertEqual(self.ai.screen.await_args.args[0]["text"], prefix + "Привет")
        msg = self.update(1, 20, prefix + "Выпад").message
        msg.edit_date = msg.date
        await self.app.message(NS(message=None, edited_message=msg, update_id=2), self.ctx)
        self.assertEqual(self.ai.screen.await_args.args[0]["text"], msg.text)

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

    async def test_diary_uses_the_sender_for_commands_and_prompt_replies(self):
        day = date(2026, 1, 15)
        store = self.app.diary.store
        store.save_status(day, 1, 0)
        store.remember_prompt(8, day, 1)
        first = self.update(10, 20, "/diary 15.01.2026 да Мне хотелось договорить")
        await self.app.command(first, self.ctx)
        second = self.update(11, 30, "Мне нужна была пауза")
        second.message.reply_to_message = NS(message_id=8)
        await self.app.message(second, self.ctx)
        page = second.message.reply_text.await_args.args[0]
        self.assertIn("Первый\nМне хотелось договорить", page)
        self.assertIn("Второй\nМне нужна была пауза", page)
        self.assertEqual(store.entry(day)["status"], 1)

    async def test_days_command_reads_only_inside_the_configured_group_for_its_partners(self):
        today = datetime.now(UTC).date()
        self.app.diary.store.save_status(today, 0, 0, actor="B", note="Вместе приготовили ужин")
        command = "/days@test_pair_bot месяц"
        for who, chat in ((40, self.cfg.chat), (20, -1234)):
            update = self.update(1, who, command, chat)
            await self.app.command(update, self.ctx)
            update.message.reply_text.assert_not_awaited()
        update = self.update(2, 20, command)
        await self.app.command(update, self.ctx)
        text = update.message.reply_text.await_args.args[0]
        self.assertIn("Все дни · месяц", text)
        self.assertIn("Второй\nВместе приготовили ужин", text)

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
        self.assertEqual(await ai.screen(current, [{"text": "Ты всё выдумал"}], []), None)
        ai.call.return_value = {"target": "continuation", "cue": "отзывы"}
        self.assertEqual(await ai.screen(current, [], []), None)

    async def test_failure_and_stale_dialogue_never_mute(self):
        await self.app.message(self.update(1, 20, "Начало"), self.ctx)
        self.ai.screen.side_effect = InvalidAnswer()
        await self.app.message(self.update(2, 30, "Ответ"), self.ctx)
        self.ai.screen.side_effect = None
        self.ai.screen.return_value = "Второе сообщение"
        self.ai.review.return_value = True, [], []
        msg = self.update(3, 30, "Давнее")
        msg.message.date = datetime.fromtimestamp(STAMP - 121, UTC)
        await self.app.message(msg, self.ctx)
        self.bot.restrict_chat_member.assert_not_awaited()

    async def test_pause_uses_grounded_cue(self):
        ai = AI(None, self.cfg)
        ai.call = AsyncMock(return_value={"target": "partner", "cue": "грубиян"})
        self.assertEqual(await ai.screen({"text": "Ты грубиян!"}, [], []), "грубиян")
        ai.call.assert_awaited_once()

    async def test_messages_and_edits_during_pause_are_analyzed_without_extending_mute(self):
        await self.conversation(("Выберите время разговора.", None, None))
        deadline = self.mem.state("pause_until")
        self.ai.screen.return_value = "Купить билеты"
        await self.app.message(self.update(3, 20, "Да, купим билеты."), self.ctx)
        self.assertEqual(self.mem.history_rows(0, STAMP + 1)[-1]["text"], "Да, купим билеты.")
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
        self.ai.screen.return_value = None
        await bot.message(self.update(11, 20, "Спокойное сообщение"), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)
        self.ai.screen.return_value = "Новый выпад"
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
            return "Выпад"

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

    async def test_automute_status_scope_and_invalid_argument(self):
        for who, chat in ((40, self.cfg.chat), (20, -1234)):
            update = self.update(1, who, "/automute выкл", chat)
            await self.app.command(update, self.ctx)
            update.message.reply_text.assert_not_awaited()
        for text in ("/automute", "/automute выкл вкл"):
            update = self.update(2, 30, text)
            await self.app.command(update, self.ctx)
            answer = update.message.reply_text.await_args
            rows = answer.kwargs["reply_markup"].inline_keyboard
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0][0].text, "✓ Мут и советы")
            if text != "/automute":
                self.assertIn("не изменилась", answer.args[0])
        self.assertEqual(self.mem.state("automute_command"), 0)

    async def test_automute_advice_survives_restart_and_keeps_voluntary_pause(self):
        soft = self.update(1, 20, "/automute@test_pair_bot СОВЕТЫ")
        await self.app.command(soft, self.ctx)
        self.assertIn("добровольную", soft.message.reply_text.await_args.args[0])
        fresh_db = Memory(self.cfg.path, self.cfg.chat)
        self.addCleanup(fresh_db.db.close)
        bot = PairBot(self.cfg, fresh_db, self.ai)
        self.ai.screen.return_value = "Выпад"
        self.ai.guide.return_value = ("Спроси, что случилось.", None, None)
        attack = self.update(2, 30, "Выпад")
        await bot.message(attack, self.ctx)
        pause, advice = attack.message.reply_text.await_args_list
        self.assertIn("добровольную", pause.args[0])
        self.assertEqual(pause.kwargs["reply_markup"].inline_keyboard[1][0].text, "Завершить паузу")
        self.assertEqual(advice.args[0], "Спроси, что случилось.")
        self.bot.get_chat_member.assert_not_awaited()
        self.bot.restrict_chat_member.assert_not_awaited()
        await bot.release(self.release_button(20, 3), self.ctx)
        await bot.command(self.update(4, 30, "/automute вкл"), self.ctx)
        await bot.command(soft, self.ctx)  # Redelivery of an older setting must not undo the change.
        await bot.message(self.update(5, 20, "Выпад"), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)

    async def test_automute_off_preserves_current_mute_and_release_rule(self):
        await self.conversation(None)
        off = self.update(3, 30, "/automute off")
        await self.app.command(off, self.ctx)
        self.assertIn("Текущий мут", off.message.reply_text.await_args.args[0])
        await self.app.release(self.release_button(30, 4), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)
        await self.app.release(self.release_button(20, 5), self.ctx)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 4)

    async def test_automute_off_does_not_disable_focus(self):
        await self.app.command(self.update(1, 20, "/automute off"), self.ctx)
        await self.app.command(self.update(2, 30, "/focus 30 минут"), self.ctx)
        update = self.update(3, 20, "До вечера")
        await self.app.message(update, self.ctx)
        update.message.delete.assert_awaited_once()
        await self.app.release(self.release_button(30, 4), self.ctx)
        self.bot.send_message.return_value = NS(message_id=5000)
        await self.app.focus.tick(self.bot)
        self.bot.send_message.assert_awaited_once()
        self.bot.restrict_chat_member.assert_not_awaited()
        self.assertEqual(self.mem.moderation, Moderation.OFF)

    async def test_automute_must_be_on_at_receipt_and_after_screening(self):
        async def screen(current, *args):
            mode = "advice" if current["id"] == 1 else "on"
            await self.app.command(self.update(current["id"] + 1, 20, f"/automute {mode}"), self.ctx)
            return current["text"]

        self.ai.screen.side_effect = screen
        self.ai.guide.return_value = None
        for mid in (1, 4):
            attack = self.update(mid, 30, "Выпад")
            await self.app.message(attack, self.ctx)
            self.assertIn("добровольную", attack.message.reply_text.await_args.args[0])
            await self.app.release(self.release_button(20, mid + 2, mid + 1000), self.ctx)
        self.assertEqual(self.mem.moderation, Moderation.MUTE)
        self.bot.restrict_chat_member.assert_not_awaited()

    async def test_automute_buttons_change_shared_mode_and_refresh_stale_menus(self):
        menu = self.update(1, 20, "/automute")
        await self.app.command(menu, self.ctx)
        rows = menu.message.reply_text.await_args.kwargs["reply_markup"].inline_keyboard

        async def click(button, uid=30, chat=None):
            query = NS(
                data=button.callback_data, from_user=NS(id=uid), message=NS(chat=NS(id=chat or self.cfg.chat)),
                answer=AsyncMock(), edit_message_text=AsyncMock(),
            )
            await self.app.moderation_callback(NS(callback_query=query), self.ctx)
            query.answer.assert_awaited_once()
            return query

        for uid, chat in ((40, self.cfg.chat), (20, -1234)):
            rejected = await click(rows[2][0], uid, chat)
            rejected.edit_message_text.assert_not_awaited()
        same = await click(rows[0][0])
        same.edit_message_text.assert_not_awaited()
        self.assertEqual(self.mem.moderation, Moderation.MUTE)
        soft = await click(rows[1][0])
        self.assertEqual(self.mem.moderation, Moderation.ADVICE)
        self.assertIn("добровольную", soft.edit_message_text.await_args.args[0])
        stale = await click(rows[2][0], 20)
        self.assertEqual(self.mem.moderation, Moderation.ADVICE)
        refreshed = stale.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard
        self.assertEqual(refreshed[1][0].text, "✓ Пауза и советы без мута")
        off = await click(refreshed[2][0], 20)
        self.assertEqual(self.mem.moderation, Moderation.OFF)
        self.assertIn("выключена", off.edit_message_text.await_args.args[0])
        updated = off.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard
        await click(updated[0][0])
        self.assertEqual(self.mem.moderation, Moderation.MUTE)

    async def test_automute_off_keeps_history_and_edits_without_moderation_after_restart(self):
        await self.app.command(self.update(1, 30, "/automute выкл"), self.ctx)
        fresh_db = Memory(self.cfg.path, self.cfg.chat)
        self.addCleanup(fresh_db.db.close)
        bot = PairBot(self.cfg, fresh_db, self.ai)
        self.ai.screen.return_value = "Выпад"
        self.ai.guide.return_value = None
        msg = self.update(2, 20, "Выпад")
        await bot.message(msg, self.ctx, dispatch=True)
        edit = self.update(2, 20, "Новая версия").message
        edit.edit_date = datetime.fromtimestamp(STAMP, UTC)
        await bot.message(NS(message=None, edited_message=edit, update_id=3), self.ctx)
        self.assertEqual(fresh_db.history_rows(0, STAMP + 1)[0]["text"], "Новая версия")
        self.assertEqual(fresh_db.window(), [])
        self.ai.screen.assert_not_awaited()
        self.ai.guide.assert_not_awaited()
        self.bot.restrict_chat_member.assert_not_awaited()
        msg.message.reply_text.assert_not_awaited()
        edit.reply_text.assert_not_awaited()
        await bot.command(self.update(4, 30, "/automute on"), self.ctx)
        await bot.message(self.update(5, 30, "Выпад"), self.ctx)
        self.assertEqual(self.ai.screen.await_args.args[1], [])
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)

    async def test_automute_off_discards_pending_check_even_after_reenabling(self):
        async def screen(*args):
            await self.app.command(self.update(2, 20, "/automute off"), self.ctx)
            await self.app.command(self.update(3, 30, "/automute on"), self.ctx)
            return "Выпад"

        self.ai.screen.side_effect = screen
        attack = self.update(1, 30, "Выпад")
        await self.app.message(attack, self.ctx)
        self.bot.restrict_chat_member.assert_not_awaited()
        self.ai.guide.assert_not_awaited()
        attack.message.reply_text.assert_not_awaited()
        self.assertEqual(self.mem.history_count(0, STAMP + 1), 1)

    async def test_automute_off_discards_inflight_guidance(self):
        async def guide(*args):
            await self.app.command(self.update(3, 20, "/automute off"), self.ctx)
            return ("Запоздалый совет", None, None)

        self.ai.guide.side_effect = guide
        calls = await self.conversation(None)
        self.assertEqual(len(calls), 1)
        self.assertIn("на 5 мин.", calls[0].args[0])

    def test_focus_duration(self):
        for arg, seconds in (
            ("1 минуту", 60), ("2 минуты", 120), ("30 МИНУТ", 1800), ("15мин", 900),
            ("1 час", 3600), ("2 часа", 7200), ("5 часов", 18000), ("8784 ч", 366 * 86400),
            ("", 0), ("30", 0), ("-1 час", 0), ("0 минут", 0), ("1.5 часа", 0),
            ("2 часа назад", 0), ("527041 мин", 0), ("9" * 1000 + " минут", 0),
        ):
            with self.subTest(arg=arg):
                self.assertEqual(focus_seconds(arg), seconds)

    def restart(self):
        memory = Memory(self.cfg.path, self.cfg.chat)
        self.addCleanup(memory.db.close)
        return PairBot(self.cfg, memory, self.ai)

    async def gap_message(self, mid, who, seconds, *, warn=False, voice=False):
        update = self.update(mid, who, None if voice else "Привет")
        msg = update.message
        msg.date = datetime.fromtimestamp(STAMP + seconds, UTC)
        if voice:
            msg.voice = NS(file_id="sample", duration=3)
        with patch("pair_pause.bot.now", return_value=STAMP + seconds):
            await self.app.message(update, self.ctx)
        if warn:
            msg.reply_text.assert_awaited_once()
            result = msg.reply_text.await_args
            self.assertIn("прерванный диалог", result.args[0])
            self.assertIn("полноценно пообщаться", result.args[0])
            self.assertFalse(result.kwargs["do_quote"])
        else:
            msg.reply_text.assert_not_awaited()
        return update

    async def test_gaps_default_counts_and_resets_each_partner_separately_across_restart(self):
        for mid in range(1, 14):
            if mid == 6:
                self.app = self.restart()
            await self.gap_message(mid, 30 if mid % 2 else 20, (mid - 1) * 121, warn=mid in {6, 7, 12, 13})
        self.assertEqual(self.ai.screen.await_count, 13)
        self.bot.restrict_chat_member.assert_not_awaited()

    async def test_gaps_bursts_use_last_message_and_exact_threshold_breaks_streak(self):
        for mid, (sender, seconds) in enumerate((
            (30, 0), (20, 121), (30, 122), (20, 243),  # Two slow replies from A.
            (30, 244), (30, 400), (20, 520),           # Exactly 120 s after B's latest.
            (30, 521), (20, 642), (20, 800),           # Still just one slow reply.
            (30, 801), (20, 922), (30, 923), (20, 1044),
        ), 1):
            await self.gap_message(mid, sender, seconds, warn=mid == 14)

    async def test_gaps_repeat_off_and_reenable_are_independent_of_moderation(self):
        await self.app.command(self.update(1, 20, "/automute off"), self.ctx)
        await self.app.command(self.update(2, 30, "/gaps@test_pair_bot 1 2 ПОВТОР"), self.ctx)
        for mid, seconds in enumerate((0, 60, 61, 122, 123, 184, 185, 246), 3):
            await self.gap_message(mid, 20 if mid % 2 else 30, seconds, warn=mid in {8, 10})
        off = self.update(11, 20, "/gaps выкл")
        await self.app.command(off, self.ctx)
        self.app = self.restart()
        for mid in range(12, 16):
            await self.gap_message(mid, 20 if mid % 2 == 0 else 30, 247 + (mid - 12) * 61)
        await self.app.command(self.update(16, 30, "/gaps on"), self.ctx)
        await self.app.command(off, self.ctx)  # Old command cannot turn warnings off again.
        for mid, seconds in enumerate((500, 561, 562, 623, 624, 685), 17):
            await self.gap_message(mid, 20 if mid % 2 else 30, seconds, warn=mid in {20, 22})
        self.assertEqual(self.mem.history_count(STAMP, STAMP + 700), 18)
        self.ai.screen.assert_not_awaited()

    async def test_gaps_ignore_edits_questions_commands_and_replays_but_count_voice(self):
        await self.app.command(self.update(1, 20, "/gaps 1 1"), self.ctx)
        original = await self.gap_message(2, 30, 0)
        self.app.history_reply = AsyncMock()
        for mid, who, text, chat in (
            (3, 40, "Привет", None), (4, 20, "Привет", -123), (5, 20, "/help", None),
            (6, 20, "@test_pair_bot вопрос", None),
        ):
            update = self.update(mid, who, text, chat)
            update.message.date = datetime.fromtimestamp(STAMP + 70, UTC)
            await self.app.message(update, self.ctx)
            update.message.reply_text.assert_not_awaited()
        edit = self.update(7, 20, "Правка").message
        edit.date = edit.edit_date = datetime.fromtimestamp(STAMP + 71, UTC)
        await self.app.message(NS(message=None, edited_message=edit, update_id=8), self.ctx)
        edit.reply_text.assert_not_awaited()
        voice = await self.gap_message(9, 20, 72, warn=True, voice=True)
        await self.app.message(original, self.ctx)
        await self.app.message(voice, self.ctx)
        voice.message.reply_text.assert_awaited_once()
        await self.gap_message(10, 30, 133, warn=True)

    async def test_gaps_focus_breaks_a_streak_even_after_timer_expires(self):
        await self.app.command(self.update(1, 20, "/gaps 1 2"), self.ctx)
        await self.gap_message(2, 30, -62)
        await self.gap_message(3, 20, -1)
        await self.gap_message(4, 30, 0)
        await self.app.command(self.update(5, 20, "/focus 2 минуты"), self.ctx)
        queued = await self.gap_message(6, 20, 65)
        queued.message.delete.assert_awaited_once()
        await self.gap_message(7, 20, 130)
        await self.gap_message(8, 30, 131)
        await self.gap_message(9, 20, 192)
        await self.gap_message(10, 30, 193)
        await self.gap_message(11, 20, 254, warn=True)

    async def test_gaps_menu_scope_invalid_input_and_stale_buttons(self):
        menu = self.update(1, 20, "/gaps")
        await self.app.command(menu, self.ctx)
        rows = menu.message.reply_text.await_args.kwargs["reply_markup"].inline_keyboard

        async def click(button, uid=30, chat=None):
            click = self.release_button(uid, 10, chat=chat)
            query = click.callback_query
            query.data = button.callback_data
            await self.app.gaps.callback(click, self.ctx)
            return query

        for uid, chat in ((40, self.cfg.chat), (20, -1234)):
            command = self.update(2, uid, "/gaps off", chat)
            await self.app.command(command, self.ctx)
            command.message.reply_text.assert_not_awaited()
            (await click(rows[-1][0], uid, chat)).edit_message_text.assert_not_awaited()
        for arg in ("0 3", "2 -1", "3 0", "1 1 ошибка", "9" * 1000 + " 1"):
            command = self.update(3, 30, "/gaps " + arg)
            await self.app.command(command, self.ctx)
            self.assertIn("не изменились", command.message.reply_text.await_args.args[0])
        for row, col in ((0, 1), (1, 0), (2, 0), (3, 0)):
            query = await click(rows[row][col])
            updated = query.edit_message_text.await_args.kwargs["reply_markup"].inline_keyboard
            stale = await click(rows[0][0])
            self.assertIn("уже изменились", stale.answer.await_args.args[0])
            rows = updated
        settings = self.restart().gaps.settings()
        self.assertEqual((settings.minutes, settings.count, settings.reset, settings.enabled),
                         (3, 2, False, False))

    async def test_gaps_telegram_failure_does_not_skip_history_or_moderation(self):
        await self.app.command(self.update(1, 20, "/gaps 1 1 сброс"), self.ctx)
        await self.gap_message(2, 30, 0)
        reply = self.update(3, 20, "Да")
        reply.message.date = datetime.fromtimestamp(STAMP + 61, UTC)
        reply.message.reply_text.side_effect = TimedOut()
        await self.app.message(reply, self.ctx)
        reply.message.reply_text.assert_awaited_once()
        self.assertEqual(self.mem.history_count(STAMP, STAMP + 62), 2)
        self.assertEqual(self.ai.screen.await_count, 2)

    async def test_focus_without_timer_waits_for_manual_exit_even_after_restart(self):
        command = self.update(1, 20, "/focus")
        await self.app.command(command, self.ctx)
        reply = command.message.reply_text.await_args
        self.assertIn("Фокус без таймера", reply.args[0])
        self.assertEqual(reply.kwargs["reply_markup"].inline_keyboard[-1][0].callback_data, "pause:release")
        self.assertIsNone(self.app.focus.next_delay())
        delayed = self.update(2, 20, "На потом")
        delayed.message.delete.side_effect = TimedOut()
        await self.app.message(delayed, self.ctx)
        self.assertEqual(self.app.focus.next_delay(), 10)

        later = STAMP + 367 * 86400
        with patch("pair_pause.bot.now", return_value=later):
            restarted = self.restart()
            await restarted.focus.tick(self.bot)
            self.bot.delete_message.assert_awaited_once_with(self.cfg.chat, 2)
            self.assertIsNone(restarted.focus.next_delay())
            await restarted.command(self.update(3, 30, "/focus 1 минуту"), self.ctx)
            self.assertEqual(restarted.focus.active(), 1001)
            message = self.update(4, 30, "И ещё")
            message.message.date = datetime.fromtimestamp(later, UTC)
            await restarted.message(message, self.ctx)
            message.message.delete.assert_awaited_once()
            await restarted.focus.tick(self.bot)
            active = self.bot.edit_message_text.await_args.kwargs["text"]
            self.assertIn("Фокус без таймера", active)
            self.assertIn("Первый — 1\nВторой — 1", active)
            self.bot.send_message.assert_not_awaited()
            self.ai.screen.assert_not_awaited()

            self.bot.send_message.side_effect = [NS(message_id=2001), NS(message_id=2002)]
            await restarted.release(self.release_button(30, 5, 1001), self.ctx)
            await self.restart().focus.tick(self.bot)
            await restarted.focus.tick(self.bot)
            self.assertIsNone(restarted.focus.active())
            self.assertEqual(self.bot.edit_message_text.await_args.kwargs["text"], "🎯 Фокус завершён.")
            sent = [call.kwargs["text"].splitlines()[-1] for call in self.bot.send_message.await_args_list]
            self.assertEqual(sent, ["На потом", "И ещё"])
            await restarted.command(self.update(6, 20, "/focus 1 минуту"), self.ctx)
            self.assertEqual(restarted.focus.next_delay(), 60)

    async def test_repeated_focus_keeps_the_original_announcement_and_queue(self):
        await self.app.command(self.update(1, 30, "/focus@test_pair_bot  "), self.ctx)
        await self.app.message(self.update(2, 20, "Вернусь позже"), self.ctx)
        repeat = self.update(3, 20, "/focus")
        await self.app.command(repeat, self.ctx)
        notice = repeat.message.reply_text.await_args
        self.assertIn("уже идёт пауза", notice.args[0])
        self.assertNotIn("reply_markup", notice.kwargs)
        self.assertEqual(self.app.focus.active(), 1001)
        await self.app.focus.tick(self.bot)
        self.assertIn("Первый — 1", self.bot.edit_message_text.await_args.kwargs["text"])
        self.bot.send_message.assert_not_awaited()
        await self.app.release(self.release_button(20, 4, 1003), self.ctx)
        self.assertEqual(self.app.focus.active(), 1001)

    async def test_focus_either_can_end_after_restart_and_stale_buttons_are_ignored(self):
        for mid, arg, seconds, clicker in ((1, "2 часа", 7200, 20), (5, "30 минут", 1800, 30)):
            command = self.update(mid, 20, f"/focus@test_pair_bot {arg}")
            await self.app.command(command, self.ctx)
            self.assertEqual(self.mem.state("pause_until"), STAMP + seconds)
            keyboard = command.message.reply_text.await_args.kwargs["reply_markup"].inline_keyboard
            self.assertEqual(
                [row[0].callback_data for row in keyboard], ["focus:remember", "focus:clear", "pause:release"]
            )
            self.assertIn("Я помню о тебе", keyboard[0][0].text)
            self.assertEqual(keyboard[1][0].text, "Стереть всё")
            self.assertEqual(keyboard[2][0].text, "Выйти из фокуса")
            restarted = self.restart()
            for who, message_id, chat in ((40, mid + 1000, None), (30, mid + 1000, -321), (20, 999, None)):
                await restarted.release(self.release_button(who, mid + 1, message_id, chat), self.ctx)
                self.assertEqual(self.mem.state("pause_until"), STAMP + seconds)
            click = self.release_button(clicker, mid + 1, mid + 1000)
            await restarted.release(click, self.ctx)
            await restarted.focus.tick(self.bot)
            self.assertEqual(self.mem.state("pause_message"), 0)
            card = self.bot.edit_message_text.await_args.kwargs
            self.assertIn("досрочно", card["text"])
            self.assertIsNone(card["reply_markup"])
            await self.app.command(command, self.ctx)
            self.assertEqual(command.message.reply_text.await_count, 1)
        self.bot.restrict_chat_member.assert_not_awaited()

    async def test_focus_expiry_restores_messages_in_order_once_with_visible_history_ids(self):
        self.members[20].status = "administrator"
        self.members[99].can_restrict_members = False
        await self.app.command(self.update(1, 30, "/focus 1 минуту"), self.ctx)
        await self.app.command(self.update(2, 20, "/focus 2 часа"), self.ctx)
        self.assertEqual(self.mem.state("pause_until"), STAMP + 60)
        for mid, who, text in [(3, 30, "Куплю чай"), (4, 20, "И мёд")]:
            update = self.update(mid, who, text)
            def saved_before_deletion(mid=mid, text=text):
                self.assertEqual(self.mem.db.execute(
                    "SELECT body FROM focus_messages WHERE id=?", (mid,)
                ).fetchone()[0], text)
            update.message.delete.side_effect = saved_before_deletion
            await self.app.message(update, self.ctx)
            await self.app.message(update, self.ctx)
            update.message.delete.assert_awaited_once()
        self.ai.screen.assert_not_awaited()
        self.assertEqual(self.mem.window(), [])
        self.assertEqual(self.mem.history_rows(0, STAMP + 1), [])
        restarted = self.restart()
        with patch("pair_pause.bot.now", return_value=STAMP + 59):
            await restarted.focus.tick(self.bot)
            self.bot.send_message.assert_not_awaited()
        self.bot.send_message.side_effect = [NS(message_id=1002), NS(message_id=1003)]
        with patch("pair_pause.bot.now", return_value=STAMP + 60):
            await restarted.focus.tick(self.bot)
            await self.restart().focus.tick(self.bot)
            await restarted.release(self.release_button(30, 5, 1001), self.ctx)
            sent = [c.kwargs["text"] for c in self.bot.send_message.await_args_list]
            self.assertEqual(len(sent), 2)
            self.assertIn("Второй\nКуплю чай", sent[0])
            self.assertIn("Первый\nИ мёд", sent[1])
            rows = self.mem.history_rows(0, STAMP + 1)
            self.assertEqual([(r["id"], r["actor"], r["text"]) for r in rows],
                             [(1002, "B", "Куплю чай"), (1003, "A", "И мёд")])
            self.assertEqual(self.mem.history_hits(0, STAMP + 1, "Куплю"), [1002])
            self.assertEqual(self.mem.window(), [])
            await restarted.message(update, self.ctx)
            self.assertEqual(self.mem.history_count(0, STAMP + 1), 2)
            question = self.update(5, 30, "@test_pair_bot Что купим?")
            question.message.reply_to_message = self.update(1002, 99, sent[0]).message
            restarted.history.ask = AsyncMock(return_value="Чай")
            await restarted.message(question, self.ctx)
            self.assertEqual(restarted.history.ask.await_args.kwargs["reply_id"], 1002)
            await restarted.command(self.update(6, 30, "/focus 30 минут"), self.ctx)
            await restarted.release(self.release_button(30, 7, 1001), self.ctx)
            self.assertEqual(self.mem.state("pause_until"), STAMP + 60 + 1800)

    async def test_focus_replies_retarget_quoted_media_and_text_after_restart(self):
        self.cfg = replace(self.cfg, names=("🌞 Солнышко", "Котик"))
        app = self.restart()
        await app.command(self.update(10, 20, "/focus 1 минуту"), self.ctx)
        first = self.update(11, 20, None)
        first.message.photo = [NS(file_id="photo")]
        first.message.caption = "🍎 Чай с мёдом"
        first.message.caption_entities = (MessageEntity("bold", 3, 3),)
        first.message.reply_to_message = self.update(8, 30, "Выбери напиток").message
        first.message.quote = TextQuote("напиток", 7)
        second = self.update(12, 30, "Давай")
        second.message.reply_to_message = first.message
        second.message.quote = TextQuote("Чай", 3, [MessageEntity("bold", 0, 3)])
        third = self.update(13, 20, None)
        third.message.voice = NS(file_id="voice")
        third.message.reply_to_message = second.message
        for item in (first, second, third):
            await app.message(item, self.ctx)
        self.bot.send_photo.return_value = NS(message_id=2001)
        self.bot.send_message.side_effect = [RetryAfter(5), NS(message_id=2002)]
        self.bot.send_voice.return_value = NS(message_id=2003)
        with patch("pair_pause.bot.now", return_value=STAMP + 60):
            await self.restart().focus.tick(self.bot)
        self.bot.send_voice.assert_not_awaited()
        with patch("pair_pause.bot.now", return_value=STAMP + 65):
            await self.restart().focus.tick(self.bot)
        self.bot.send_photo.assert_awaited_once()
        photo = self.bot.send_photo.await_args.kwargs
        first_reply = photo["reply_parameters"]
        self.assertEqual((first_reply.message_id, first_reply.quote, first_reply.quote_position), (8, "напиток", 7))
        position = len(photo["caption"].split("Чай")[0].encode("utf-16-le")) // 2
        for call in self.bot.send_message.await_args_list:
            reply = call.kwargs["reply_parameters"]
            self.assertEqual((reply.message_id, reply.quote, reply.quote_position), (2001, "Чай", position))
            self.assertEqual(reply.quote_entities, (MessageEntity("bold", 0, 3),))
        self.assertEqual(self.bot.send_voice.await_args.kwargs["reply_parameters"].message_id, 2002)
        self.assertEqual(self.mem.db.execute("SELECT COUNT(*) FROM focus_replies").fetchone()[0], 0)
        self.assertEqual([r["text"] for r in self.mem.history_rows(0, STAMP + 1)], ["🍎 Чай с мёдом", "Давай"])
        self.assertIn((2002, 2001), [tuple(r) for r in self.mem.db.execute("SELECT * FROM history_replies")])

    async def test_only_local_replies_to_history_are_linked_even_with_moderation_off(self):
        self.mem.set_moderation(Moderation.OFF)
        first = self.update(1, 20, "Примерим коньки?")
        await self.app.message(first, self.ctx)
        for mid, parent in ((2, first), (3, self.update(1, 20, "Другая группа", -321))):
            update = self.update(mid, 30, "Хочу")
            update.message.reply_to_message = parent.message
            await self.app.message(update, self.ctx)
        self.assertEqual(dict(self.mem.db.execute("SELECT * FROM history_replies")), {2: 1})

    async def test_focus_quote_or_target_gone_still_delivers_and_ignores_outside_chat(self):
        await self.app.command(self.update(10, 20, "/focus 1 минуту"), self.ctx)
        for mid, chat in ((11, self.cfg.chat), (12, self.cfg.chat), (13, -321)):
            update = self.update(mid, 20, "Пойдём")
            update.message.reply_to_message = self.update(7, 30, "В парк", chat).message
            update.message.quote = TextQuote("парк", 2)
            await self.app.message(update, self.ctx)
        self.bot.send_message.side_effect = [
            BadRequest("Quote not found"), NS(message_id=2001),
            BadRequest("Message to be replied not found"), NS(message_id=2002), NS(message_id=2003),
        ]
        await self.app.release(self.release_button(30, 14, 1010), self.ctx)
        await self.app.focus.tick(self.bot)
        calls = self.bot.send_message.await_args_list
        self.assertEqual(len(calls), 5)
        self.assertEqual(calls[0].kwargs["reply_parameters"].quote, "парк")
        self.assertIsNone(calls[1].kwargs["reply_parameters"].quote)
        self.assertEqual(calls[1].kwargs["reply_parameters"].message_id, 7)
        self.assertTrue(calls[2].kwargs["reply_parameters"].allow_sending_without_reply)
        for call in calls[-2:]:
            self.assertNotIn("reply_parameters", call.kwargs)
        self.assertEqual(self.mem.history_count(0, STAMP + 1), 3)

    async def clear_focus(self, uid, token, card=1001, chat=None):
        click = self.release_button(uid, token, card, chat)
        click.callback_query.data = "focus:clear"
        await self.app.focus.callback(click, self.ctx)
        return click.callback_query.answer.await_args

    async def test_focus_clear_is_scoped_does_not_leak_quotes_and_keeps_timer_and_taps(self):
        command = self.update(1, 20, "/focus 1 минуту")
        await self.app.command(command, self.ctx)
        self.assertIn("Первый — 0\nВторой — 0", command.message.reply_text.await_args.args[0])
        await self.app.focus.callback(self.release_button(20, 2, 1001), self.ctx)
        parent = self.update(3, 20, "Загадка")
        child = self.update(4, 30, "Отгадка")
        child.message.reply_to_message = parent.message
        child.message.quote = TextQuote("Загадка", 0)
        sticker = self.update(5, 20, None)
        sticker.message.sticker = NS(file_id="sticker")
        for update in (parent, child, sticker):
            await self.app.message(update, self.ctx)
        await self.app.focus.tick(self.bot)
        self.assertIn("Первый — 2\nВторой — 1", self.bot.edit_message_text.await_args.kwargs["text"])
        self.assertTrue((await self.clear_focus(20, 6)).kwargs["show_alert"])
        await self.clear_focus(20, 6)  # Redelivery of the same click is not confirmation.
        await self.clear_focus(30, 7)
        await self.clear_focus(20, 8, 555)
        await self.clear_focus(20, 9, chat=-555)
        await self.clear_focus(50, 10)
        self.assertEqual(self.mem.db.execute("SELECT COUNT(*) FROM focus_messages").fetchone()[0], 3)
        await self.clear_focus(20, 11)
        await self.app.focus.tick(self.bot)
        active = self.bot.edit_message_text.await_args.kwargs["text"]
        self.assertIn("Первый — 0\nВторой — 1", active)
        self.assertIn("· Первый", active)
        self.assertEqual(self.app.focus.active(), 1001)
        self.assertEqual(self.mem.db.execute("SELECT COUNT(*) FROM focus_replies").fetchone()[0], 0)
        self.app = self.restart()
        await self.app.message(parent, self.ctx)
        parent.message.delete.assert_awaited_once()
        self.bot.send_message.return_value = NS(message_id=2000)
        with patch("pair_pause.bot.now", return_value=STAMP + 60):
            await self.clear_focus(30, 12)
            await self.app.focus.tick(self.bot)
        self.bot.send_message.assert_awaited_once()
        self.assertNotIn("reply_parameters", self.bot.send_message.await_args.kwargs)
        self.bot.send_sticker.assert_not_awaited()
        self.assertEqual([r["text"] for r in self.mem.history_rows(0, STAMP + 1)], ["Отгадка"])
        self.assertEqual(self.mem.history_hits(0, STAMP + 1, "Загадка"), [])

    async def test_focus_clear_requires_fresh_confirmation_if_own_queue_changes(self):
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        await self.app.message(self.update(2, 30, "Один"), self.ctx)
        await self.clear_focus(30, 3)
        await self.app.message(self.update(4, 30, "Два"), self.ctx)
        self.assertTrue((await self.clear_focus(30, 5)).kwargs["show_alert"])
        with patch("pair_pause.bot.now", return_value=STAMP + 16):
            self.assertTrue((await self.clear_focus(30, 6)).kwargs["show_alert"])
            self.assertEqual(self.mem.db.execute("SELECT COUNT(*) FROM focus_messages").fetchone()[0], 2)
            await self.clear_focus(30, 7)
        self.assertEqual(self.mem.db.execute("SELECT COUNT(*) FROM focus_messages").fetchone()[0], 0)

    async def test_focus_rag_indexes_only_delivered_words_and_captions_by_visible_id(self):
        self.cfg = replace(self.cfg, semantic_search=True)
        self.app = self.restart()
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        await self.app.message(self.update(2, 20, "Черновик"), self.ctx)
        await self.clear_focus(20, 3)
        await self.clear_focus(20, 4)
        await self.app.message(self.update(5, 20, "Мечтаю увидеть маяк"), self.ctx)
        photo = self.update(6, 30, None)
        photo.message.photo = [NS(file_id="photo")]
        photo.message.caption = "Зелёный берег"
        await self.app.message(photo, self.ctx)
        voice = self.update(7, 30, None)
        voice.message.voice = NS(file_id="voice")
        await self.app.message(voice, self.ctx)
        index = self.app.history.semantic
        self.assertFalse(index.pending())
        self.assertEqual(self.mem.history_hits(0, STAMP + 1, "маяк"), [])
        self.bot.send_message.return_value = NS(message_id=3001)
        self.bot.send_photo.return_value = NS(message_id=3002)
        self.bot.send_voice.return_value = NS(message_id=3003)
        await self.app.release(self.release_button(30, 8, 1001), self.ctx)
        await self.app.focus.tick(self.bot)
        self.assertEqual(self.mem.history_hits(0, STAMP + 1, "маяк", actor="A"), [3001])
        self.assertEqual(self.mem.history_hits(0, STAMP + 1, "берег", actor="B"), [3002])
        pending = index.pending()
        self.assertEqual([(r["id"], r["text"]) for r in pending],
                         [(3002, "Зелёный берег"), (3001, "Мечтаю увидеть маяк")])
        # Only the model response is synthetic. Exercise the real vector store and retrieval path.
        coast, lighthouse = [1] + [0] * (DIM - 1), [0, 1] + [0] * (DIM - 2)
        self.ai.post.side_effect = [
            httpx.Response(200, json={"result": {"data": vectors}})
            for vectors in ([coast, lighthouse], [lighthouse], [coast])
        ]
        await index.index(pending)
        self.assertFalse(index.pending())
        history = self.restart().history
        self.assertEqual(await history.candidates(["башня"], 0, STAMP + 1), [3001, 3002])
        found = await history.retrieve(["побережье"], 0, STAMP + 1, {}, None)
        self.assertEqual([(r["id"], r["actor"]) for r in found], [(3001, "A"), (3002, "B")])

    async def test_focus_slow_counter_edit_does_not_delay_deletion_or_lose_the_next_refresh(self):
        started, finish = asyncio.Event(), asyncio.Event()

        async def edit(**kwargs):
            started.set()
            await finish.wait()

        self.bot.edit_message_text.side_effect = edit
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        await self.app.message(self.update(2, 20, "Первое"), self.ctx)
        tick = asyncio.create_task(self.app.focus.tick(self.bot))
        try:
            await asyncio.wait_for(started.wait(), 1)
            second = self.update(3, 30, "Второе")
            await asyncio.wait_for(self.app.message(second, self.ctx), 1)
            second.message.delete.assert_awaited_once()
        finally:
            finish.set()
            await tick
        await self.app.focus.tick(self.bot)
        self.assertIn("Первый — 1\nВторой — 1", self.bot.edit_message_text.await_args.kwargs["text"])

    async def test_focus_tap_log_is_scoped_ordered_and_kept_on_exit(self):
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        for click in (
            self.release_button(50, 2, 1001),
            self.release_button(20, 3, 1001, -456),
            self.release_button(30, 4, 4444),
        ):
            await self.app.focus.callback(click, self.ctx)
        await self.app.focus.tick(self.bot)
        self.bot.edit_message_text.assert_not_awaited()
        first = self.release_button(30, 5, 1001)
        await self.app.focus.callback(first, self.ctx)
        await self.app.focus.callback(first, self.ctx)
        await self.app.focus.tick(self.bot)
        active = self.bot.edit_message_text.await_args.kwargs
        self.assertEqual(active["message_id"], 1001)
        self.assertEqual(active["text"].count("· Второй"), 1)
        self.assertEqual(len(active["reply_markup"].inline_keyboard), 3)
        restarted = self.restart()
        with patch("pair_pause.bot.now", return_value=STAMP + 12):
            for idx in (6, 7):
                await restarted.focus.callback(self.release_button(20, idx, 1001), self.ctx)
            await restarted.release(self.release_button(30, 8, 1001), self.ctx)
            await restarted.focus.tick(self.bot)
            await restarted.focus.callback(self.release_button(20, 9, 1001), self.ctx)
            await restarted.focus.tick(self.bot)
        final = self.bot.edit_message_text.await_args.kwargs
        self.assertEqual(self.bot.edit_message_text.await_count, 2)
        self.assertIn("досрочно", final["text"])
        self.assertIsNone(final["reply_markup"])
        self.assertEqual(final["text"].splitlines()[-3:], [
            "15.01 08:00:00 · Второй", "15.01 08:00:12 · Первый", "15.01 08:00:12 · Первый",
        ])
        self.bot.send_message.assert_not_awaited()

    async def test_focus_long_timeline_is_pageable_after_expiry(self):
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        with self.mem.db:
            self.mem.db.executemany(
                "INSERT INTO focus_taps VALUES (?,1001,?,?)",
                [(str(i), STAMP, "A") for i in range(250)] + [("last", STAMP + 10, "B")],
            )
        with patch("pair_pause.bot.now", return_value=STAMP + 60):
            await self.app.focus.tick(self.bot)
            latest = self.bot.edit_message_text.await_args.kwargs
            self.assertLessEqual(len(latest["text"]), 4096)
            self.assertIn("Второй", latest["text"])
            self.assertEqual(len(latest["reply_markup"].inline_keyboard), 1)
            click = self.release_button(30, 302, 1001)
            click.callback_query.data = latest["reply_markup"].inline_keyboard[0][0].callback_data
            await self.app.focus.callback(click, self.ctx)
            await self.app.focus.tick(self.bot)
            previous = self.bot.edit_message_text.await_args.kwargs
            self.assertLessEqual(len(previous["text"]), 4096)
            self.assertNotIn("Второй", previous["text"])
            self.assertIn("Первый", previous["text"])
            self.assertIn("завершён", previous["text"])

    async def test_focus_worker_wakes_on_remember_and_exit_without_more_chat_messages(self):
        edited = asyncio.Event()
        delivered = asyncio.Event()

        async def edit(**kwargs):
            edited.set()

        async def send(**kwargs):
            delivered.set()
            return NS(message_id=3000)

        self.bot.edit_message_text.side_effect = edit
        self.bot.send_message.side_effect = send
        worker = asyncio.create_task(self.app.focus.run(self.bot))
        try:
            await asyncio.sleep(0)
            await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
            await self.app.message(self.update(2, 20, "На потом"), self.ctx)
            await self.app.focus.callback(self.release_button(30, 3, 1001), self.ctx)
            await asyncio.wait_for(edited.wait(), 2)
            self.assertFalse(delivered.is_set())
            await self.app.release(self.release_button(30, 4, 1001), self.ctx)
            await asyncio.wait_for(delivered.wait(), 2)
            self.bot.send_message.assert_awaited_once()
            self.assertEqual(self.mem.history_count(0, STAMP + 1), 1)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    async def test_focus_only_captures_new_pair_messages_and_replayable_content(self):
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        older = self.update(2, 30, "Правка").message
        older.edit_date = older.date
        await self.app.message(NS(message=None, edited_message=older, update_id=3), self.ctx)
        older.delete.assert_not_awaited()
        for update in (self.update(4, 20, "Текст", -1), self.update(5, 40, "Текст"), self.update(6, 20, None)):
            await self.app.message(update, self.ctx)
            update.message.delete.assert_not_awaited()
        voice = self.update(7, 30, None)
        voice.message.voice = NS(file_id="voice-id")
        await self.app.message(voice, self.ctx)
        voice.message.delete.assert_awaited_once()
        self.bot.send_voice.return_value = NS(message_id=1002)
        with patch("pair_pause.bot.now", return_value=STAMP + 60):
            await self.app.focus.tick(self.bot)
        self.assertEqual(self.bot.send_voice.await_args.kwargs["voice"], "voice-id")
        self.assertIn("Второй", self.bot.send_voice.await_args.kwargs["caption"])

    async def test_speech_after_focus_uses_visible_id_and_never_queues_erased_media(self):
        self.cfg = replace(self.cfg, speech_recognition=True)
        app = self.restart()
        await app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        for mid, who, kind in [(2, 20, "video_note"), (3, 20, "voice"), (4, 30, "voice")]:
            update = self.update(mid, who, None)
            setattr(update.message, kind, NS(file_id=str(mid), duration=7))
            await app.message(update, self.ctx)
        self.assertFalse(self.mem.db.execute("SELECT id FROM speech").fetchall())
        app.focus.clear_queue(1001, "B", "x")
        app.focus.clear_queue(1001, "B", "y")
        self.bot.send_message.return_value = NS(message_id=5000)
        self.bot.send_video_note.return_value = NS(message_id=5001)
        self.bot.send_voice.return_value = NS(message_id=5002)
        with patch("pair_pause.bot.now", return_value=STAMP + 60):
            await self.restart().focus.tick(self.bot)
        jobs = self.mem.db.execute("SELECT * FROM speech ORDER BY id").fetchall()
        self.assertEqual([(r["id"], r["kind"], r["actor"], r["stamp"]) for r in jobs],
                         [(5001, "video_note", "A", STAMP), (5002, "voice", "A", STAMP)])
        self.mem.finish_speech(jobs[0], "Возьми билет на поезд")
        self.assertEqual(self.mem.history_hits(0, STAMP + 1, "билет"), [5001])
        self.assertFalse(self.mem.window())

    async def test_speech_live_pair_only_and_caption_edits(self):
        self.cfg = replace(self.cfg, speech_recognition=True)
        app = self.restart()
        for mid, who, caption in [(1, 20, None), (2, 30, "Маршрут"), (3, 40, None),
                                  (4, 20, "/help")]:
            update = self.update(mid, who, None)
            update.message.voice = NS(file_id=str(mid), duration=5)
            update.message.caption = caption
            await app.message(update, self.ctx)
        jobs = self.mem.db.execute("SELECT * FROM speech ORDER BY id").fetchall()
        self.assertEqual([r["id"] for r in jobs], [1, 2])
        self.assertEqual([r["text"] for r in self.mem.window()], ["Маршрут"])
        self.mem.finish_speech(jobs[1], "Пойдём в парк")
        self.assertEqual(self.mem.history_rows(0, STAMP + 1)[0]["text"], "Маршрут\nПойдём в парк")
        msg = self.update(2, 30, None).message
        msg.voice = NS(file_id="2", duration=5)
        msg.edit_date = msg.date
        for caption in ("Прогулка", None):
            msg.caption = caption
            await app.message(NS(message=None, edited_message=msg, update_id=5), self.ctx)
            self.assertEqual(self.mem.history_hits(0, STAMP + 1, "парк"), [2])
        self.assertEqual(self.mem.history_rows(0, STAMP + 1)[0]["text"], "Пойдём в парк")
        self.assertFalse(self.mem.history_hits(0, STAMP + 1, "Маршрут"))

    async def test_focus_deletion_refusal_and_timeout_do_not_lose_or_duplicate_text(self):
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        refused = self.update(2, 20, "Останется в чате")
        refused.message.delete.side_effect = BadRequest("not enough rights")
        await self.app.message(refused, self.ctx)
        refused.message.reply_text.assert_awaited_once()
        delayed = self.update(3, 30, "Вернётся позже")
        delayed.message.delete.side_effect = TimedOut()
        await self.app.message(delayed, self.ctx)
        self.bot.delete_message.side_effect = BadRequest("Message to delete not found")
        self.bot.edit_message_text.side_effect = BadRequest("Message to edit not found")
        self.bot.send_message.return_value = NS(message_id=5000)
        with patch("pair_pause.bot.now", return_value=STAMP + 66):
            await self.restart().focus.tick(self.bot)
        self.bot.delete_message.assert_awaited_once_with(self.cfg.chat, 3)
        self.bot.send_message.assert_awaited_once()
        self.assertIn("Вернётся позже", self.bot.send_message.await_args.kwargs["text"])
        self.assertEqual([r["id"] for r in self.mem.history_rows(0, STAMP + 1)], [2, 5000])

    async def test_focus_retry_preserves_edited_media_and_caption_across_restart(self):
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        old = self.update(2, 20, None)
        old.message.photo, old.message.caption = [NS(file_id="old")], "Старое"
        old.message.delete.side_effect = TimedOut()
        await self.app.message(old, self.ctx)
        msg = self.update(2, 20, None).message
        msg.photo, msg.caption, msg.edit_date = [NS(file_id="new")], "Новое", msg.date
        await self.app.message(NS(message=None, edited_message=msg, update_id=3), self.ctx)
        self.bot.send_photo.return_value = NS(message_id=5000)
        with patch("pair_pause.bot.now", return_value=STAMP + 60):
            await self.restart().focus.tick(self.bot)
        sent = self.bot.send_photo.await_args.kwargs
        self.assertEqual(sent["photo"], "new")
        self.assertTrue(sent["caption"].endswith("Новое"))
        self.assertEqual(self.mem.history_rows(0, STAMP + 1)[0]["text"], "Новое")

    async def test_focus_retries_locked_database_without_resending(self):
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        await self.app.message(self.update(2, 20, "На потом"), self.ctx)
        self.bot.send_message.return_value = NS(message_id=5000)
        with (
            patch("pair_pause.bot.now", return_value=STAMP + 60),
            patch.object(self.mem, "finish_focus_message", wraps=self.mem.finish_focus_message,
                         side_effect=[sqlite3.OperationalError("database is locked"), DEFAULT]),
            patch("pair_pause.focus.asyncio.sleep", new_callable=AsyncMock),
        ):
            await self.app.focus.tick(self.bot)
        self.bot.send_message.assert_awaited_once()
        self.assertEqual(self.mem.history_hits(0, STAMP + 1, "потом"), [5000])

    async def test_focus_worker_retries_a_locked_tick(self):
        failures = [sqlite3.OperationalError("database is locked"), asyncio.CancelledError()]
        with (
            patch.object(self.app.focus, "tick", side_effect=failures) as tick,
            patch("pair_pause.focus.retry_delay", return_value=0),
        ):
            with self.assertRaises(asyncio.CancelledError):
                await self.app.focus.run(self.bot)
        self.assertEqual(tick.await_count, 2)

    async def test_import_ignores_erased_queued_and_restored_focus_sources(self):
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        await self.app.message(self.update(2, 20, "Стереть"), self.ctx)
        await self.app.message(self.update(3, 30, "Оставить"), self.ctx)
        await self.clear_focus(20, 4)
        await self.clear_focus(20, 5)
        rows = [dict(id=i, actor=actor, stamp=STAMP, text="Архив", edited_at=None, reply_to=1)
                for i, actor in [(2, "A"), (3, "B")]]
        self.assertEqual(self.mem.import_history(rows), 0)
        self.assertFalse(self.app.history.semantic.pending())
        self.bot.send_message.return_value = NS(message_id=5000)
        with patch("pair_pause.bot.now", return_value=STAMP + 60):
            await self.app.focus.tick(self.bot)
        self.assertEqual(self.mem.import_history(rows), 0)
        self.assertFalse(self.mem.db.execute("SELECT 1 FROM history_replies").fetchone())
        self.assertEqual([r["id"] for r in self.app.history.semantic.pending()], [5000])

    async def test_focus_retry_resumes_from_first_unsent_message_and_preserves_format(self):
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        photo = self.update(2, 20, None)
        photo.message.photo = [NS(file_id="small"), NS(file_id="large")]
        photo.message.caption = "Кот"
        photo.message.caption_entities = (MessageEntity("bold", 0, 3),)
        photo.message.has_media_spoiler = True
        photo.message.is_topic_message = True
        photo.message.message_thread_id = 17
        await self.app.message(photo, self.ctx)
        photo.message.delete.assert_awaited_once()
        await self.app.message(self.update(3, 30, "Д" * 4096), self.ctx)
        await self.app.message(self.update(4, 30, "Конец"), self.ctx)
        self.bot.send_photo.return_value = NS(message_id=2001)
        self.bot.send_message.side_effect = [
            NS(message_id=2002), RetryAfter(12), NS(message_id=2003), NS(message_id=2004)
        ]
        with patch("pair_pause.bot.now", return_value=STAMP + 60):
            await self.app.focus.tick(self.bot)
            await self.restart().focus.tick(self.bot)
        self.assertEqual(self.bot.send_message.await_count, 2)
        with patch("pair_pause.bot.now", return_value=STAMP + 72):
            await self.restart().focus.tick(self.bot)
        self.bot.send_photo.assert_awaited_once()
        kwargs = self.bot.send_photo.await_args.kwargs
        self.assertEqual(kwargs["photo"], "large")
        self.assertTrue(kwargs["has_spoiler"])
        self.assertEqual(kwargs["message_thread_id"], 17)
        self.assertEqual(kwargs["caption_entities"][0].offset, kwargs["caption"].index("Кот"))
        texts = [call.kwargs["text"] for call in self.bot.send_message.await_args_list]
        self.assertEqual(len(texts), 4)
        self.assertIn("Второй", texts[0])
        self.assertEqual(texts[1:3], ["Д" * 4096] * 2)
        self.assertIn("Конец", texts[3])
        self.assertEqual([r["id"] for r in self.mem.history_rows(0, STAMP + 1)], [2001, 2003, 2004])

    async def test_focus_rejected_media_does_not_block_queue_or_repeat_long_caption(self):
        await self.app.command(self.update(1, 20, "/focus 1 минуту"), self.ctx)
        doc = self.update(2, 20, None)
        doc.message.document = NS(file_id="file")
        doc.message.caption = "А" * 1500
        await self.app.message(doc, self.ctx)
        await self.app.message(self.update(3, 30, "Ответ"), self.ctx)
        self.bot.send_document.side_effect = [BadRequest("file unavailable"), NS(message_id=5004)]
        self.bot.send_message.side_effect = [NS(message_id=i) for i in (5001, 5002, 5003)]
        with patch("pair_pause.bot.now", return_value=STAMP + 60):
            await self.app.focus.tick(self.bot)
        self.assertIn("А" * 1500, self.bot.send_message.await_args_list[0].kwargs["text"])
        self.assertIn("Ответ", self.bot.send_message.await_args.kwargs["text"])
        with patch("pair_pause.bot.now", return_value=STAMP + 3660):
            await self.restart().focus.tick(self.bot)
        self.assertEqual(self.bot.send_message.await_count, 3)
        self.assertEqual(self.bot.send_document.await_count, 2)
        self.assertEqual(self.mem.history_count(0, STAMP + 1), 2)

    async def test_focus_rejects_bad_input_foreign_chat_and_missing_rights(self):
        for who, chat in ((20, -1234), (40, self.cfg.chat)):
            msg = self.update(1, who, "/focus 2 часа", chat)
            await self.app.command(msg, self.ctx)
            msg.message.reply_text.assert_not_awaited()
        invalid = self.update(2, 20, "/focus 0 минут")
        await self.app.command(invalid, self.ctx)
        self.assertIn("/focus 30 минут", invalid.message.reply_text.await_args.args[0])
        self.bot.get_chat_member.assert_not_awaited()
        self.members[99].can_delete_messages = False
        msg = self.update(3, 20, "/focus")
        await self.app.command(msg, self.ctx)
        self.bot.restrict_chat_member.assert_not_awaited()
        self.assertIn("Удаление сообщений", msg.message.reply_text.await_args.args[0])
        self.assertEqual(self.mem.state("pause_message"), 0)
        self.assertLessEqual(self.mem.state("pause_until"), STAMP)

    async def test_focus_preserves_conflict_pause_and_its_release_rule(self):
        await self.conversation(None)
        await self.app.command(self.update(3, 30, "/focus 2 часа"), self.ctx)
        await self.app.release(self.release_button(30, 4), self.ctx)
        self.assertEqual(self.mem.state("pause_until"), STAMP + 300)
        self.assertEqual(self.mem.state("pause_message"), 1002)
        self.assertEqual(self.bot.restrict_chat_member.await_count, 2)

    async def test_focus_requires_a_delivered_exit_button(self):
        msg = self.update(1, 20, "/focus 30 минут")
        msg.message.reply_text.side_effect = BadRequest("message not sent")
        with self.assertRaises(BadRequest):
            await self.app.command(msg, self.ctx)
        self.bot.restrict_chat_member.assert_not_awaited()
        self.assertEqual(self.mem.state("pause_until"), 0)

    async def test_legacy_partial_focus_exit_can_be_retried_without_restarting_moderation(self):
        # A previous release stored Telegram restrictions without a delivery queue.
        self.mem.set_states(pause_message=1001, pause_is_focus=1, pause_until=STAMP + 7200)
        plan = await self.app.mute_plan(self.bot, "supergroup")
        await self.app.mute_pair(self.bot, plan, STAMP + 7200)
        self.bot.restrict_chat_member.side_effect = [True, BadRequest("failed")]
        click = self.release_button(20, 2, 1001)
        await self.app.release(click, self.ctx)
        click.callback_query.edit_message_text.assert_not_awaited()
        await self.app.member_changed(self.manual_release(20, 3), self.ctx)
        self.ai.screen.return_value = "Новый выпад"
        await self.app.message(self.update(1005, 20, "Новый выпад"), self.ctx)
        self.assertEqual(self.mem.state("pause_until"), STAMP + 7200)
        self.bot.restrict_chat_member.side_effect = self.restrict
        await self.app.release(self.release_button(30, 1006, 1001), self.ctx)
        self.assertEqual(self.members[30].status, "member")
        self.assertEqual(self.mem.state("pause_message"), 0)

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
        self.ai.screen.return_value = "Второе сообщение"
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
            return current["text"]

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
                return "Старая версия"
            return None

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
        self.assertEqual(await ai.guide(messages, set()), (None, specific["A"], specific["B"]))
        ai.call = AsyncMock(side_effect=[specific, {**specific, "anchorA": "время отправления"}])
        self.assertIsNone(await ai.guide(messages, {advice_key(specific["A"])}))
        self.assertEqual(ai.call.await_count, 2)

    def test_edit_can_refresh_old_message_without_advancing_live_cursor(self):
        self.mem.add_message(9, "A", STAMP, "Новое", STAMP)
        self.assertTrue(self.mem.add_message(4, "B", STAMP - 86400, "Уточнение", STAMP, edited_at=STAMP))
        self.assertFalse(
            self.mem.add_message(4, "B", STAMP - 86400, "Устаревшее", STAMP, edited_at=STAMP - 1)
        )
        self.assertEqual(self.mem.state("last_live"), 9)
        self.mem.exclude_message(4, "B", STAMP - 86400, STAMP + 1)
        self.assertEqual([m["id"] for m in self.mem.window()], [9])

    async def test_summary_and_questions_reach_only_the_pair_without_triggering_pauses(self):
        await self.app.message(self.update(1, 20, "Встречаемся у театра."), self.ctx)
        point = {"points": [{"id": 1, "text": "Встреча у театра.", "quote": "у театра"}]}
        self.ai.call.side_effect = [point, {"start": None, "end": None, "queries": ["театр"]}, point, point]
        summary = self.update(2, 30, "/summary@test_pair_bot")
        await self.app.command(summary, self.ctx)
        self.assertIn("Итоги за", summary.message.reply_text.await_args.args[0])
        mention = self.update(3, 30, "@TEST_PAIR_BOT, где встречаемся?")
        mention.message.reply_to_message = self.update(1, 20, "Встречаемся у театра.").message
        await self.app.message(mention, self.ctx)
        self.assertEqual(self.ai.call.await_args.args[1]["reply_to"]["id"], 1)
        self.assertIn("Встреча у театра.", mention.message.reply_text.await_args.args[0])
        for uid, chat in ((40, self.cfg.chat), (20, -1234)):
            foreign = self.update(4, uid, "@test_pair_bot где?", chat)
            await self.app.message(foreign, self.ctx)
            await self.app.command(self.update(4, uid, "/summary", chat), self.ctx)
            foreign.message.reply_text.assert_not_awaited()
        self.assertEqual(self.ai.call.await_count, 4)
        self.assertEqual(self.ai.screen.await_count, 1)
        self.assertEqual(self.mem.history_count(0, STAMP + 1), 1)
        self.assertFalse(self.cfg.path.with_name("memory.md").exists())

    async def test_self_gift_uses_telegram_sender_without_a_planning_request(self):
        self.mem.add_message(1, "A", STAMP, "Обожаю театр", STAMP)
        self.mem.add_message(2, "B", STAMP, "Давно хочу телескоп", STAMP)
        self.ai.call.return_value = {
            "points": [{"id": 2, "quote": "хочу телескоп", "text": "Второй советовал тебе телескоп."}],
            "advice": [{"idea": "Телескоп", "why": "Можно рассмотреть кратеры Луны."}],
        }
        question = self.update(3, 30, "@test_pair_bot что подарить себе на нг")
        await self.app.message(question, self.ctx)
        self.ai.call.assert_awaited_once()
        payload = self.ai.call.await_args.args[1]
        self.assertEqual((payload["asked_by"], payload["target"], payload["reader"]), ("B", "B", "Второй"))
        self.assertEqual([m["id"] for m in payload["messages"]], [2])
        answer = question.message.reply_text.await_args.args[0]
        self.assertIn("Второй, ", answer)
        self.assertIn("Телескоп", answer)
        self.assertIn("«Давно хочу телескоп»", answer)
        self.assertNotIn("советовал тебе", answer)
        self.assertEqual(self.mem.history_count(0, STAMP + 1), 2)

    async def test_self_gift_handles_cloud_errors_without_exposing_http_details(self):
        self.mem.add_message(1, "A", STAMP, "Мечтаю о поездке", STAMP)
        self.mem.add_message(2, "B", STAMP, "Давно хочу телескоп", STAMP)
        req = httpx.Request("POST", "https://test.local/private")
        self.ai.call.side_effect = httpx.HTTPStatusError(
            "secret detail", request=req, response=httpx.Response(503, request=req)
        )
        question = self.update(3, 30, "@test_pair_bot что подарить себе на нг")
        with self.assertLogs("pair_pause", level="WARNING") as logs:
            await self.app.message(question, self.ctx)
        answer = question.message.reply_text.await_args.args[0]
        self.assertIn("Второй", answer)
        self.assertIn("«Давно хочу телескоп»", answer)
        self.assertNotIn("поездке", answer)
        self.assertNotIn("Попробуй ещё раз", answer)
        self.assertIn("stage=recommend", " ".join(logs.output))
        self.assertIn("status=503", " ".join(logs.output))
        for value in ("secret detail", "test.local", "телескоп", "подарить"):
            self.assertNotIn(value, " ".join(logs.output))
        self.bot.send_message.assert_not_awaited()

    async def test_history_quota_error_notifies_and_preserves_messages(self):
        await self.app.message(self.update(1, 20, "Сообщение"), self.ctx)
        req = httpx.Request("POST", "https://test.local/chat")
        self.ai.call.side_effect = DailyQuotaExceeded(
            "quota", request=req, response=httpx.Response(429, request=req)
        )
        update = self.update(2, 30, "/summary")
        await self.app.command(update, self.ctx)
        self.assertIn("квота", update.message.reply_text.await_args.args[0])
        self.bot.send_message.assert_awaited_once()
        self.assertEqual(self.mem.history_count(0, STAMP + 1), 1)

    async def test_translate_takes_only_next_text_from_command_author(self):
        order = []

        async def send(text, **kwargs):
            self.assertEqual(text, "Я пойду спать. Доброй ночи!")
            self.assertFalse(kwargs["do_quote"])
            order.append("send")

        await self.app.command(self.update(1, 20, "/translate@test_pair_bot"), self.ctx)
        await self.app.message(self.update(2, 30, "Иду домой"), self.ctx)
        media = self.update(3, 20, None)
        media.message.caption = "Фото с прогулки"
        await self.app.message(media, self.ctx)
        self.ai.translate.return_value = "Я пойду спать. Доброй ночи!"
        draft = self.update(4, 20, "я спать")
        draft.message.reply_text.side_effect = send
        draft.message.delete.side_effect = lambda: order.append("delete")
        await self.app.message(draft, self.ctx)
        await self.app.message(draft, self.ctx)
        self.assertEqual(order, ["send", "delete"])
        self.ai.translate.assert_awaited_once_with("я спать")
        await self.app.message(self.update(5, 20, "До завтра"), self.ctx)
        self.assertEqual(self.ai.screen.await_count, 3)
        self.assertEqual([row["id"] for row in self.mem.history_rows(0, STAMP + 1)], [2, 3, 5])
        self.assertEqual(
            self.mem.import_history([dict(id=4, actor="A", text="я спать", stamp=STAMP, edited_at=None)]), 0
        )

    async def test_translate_command_scope_and_expiry(self):
        for uid, chat in ((40, self.cfg.chat), (20, -1234)):
            for cmd in ("/translate", "/translate фраза", "/horoscope 10:00"):
                update = self.update(1, uid, cmd, chat)
                await self.app.command(update, self.ctx)
                update.message.reply_text.assert_not_awaited()
        self.assertEqual(self.app.horoscope.minute, 8 * 60)
        await self.app.command(self.update(2, 20, "/translate"), self.ctx)
        later = self.update(3, 20, "Обычная реплика")
        with patch("pair_pause.bot.now", return_value=STAMP + 301):
            await self.app.message(later, self.ctx)
        self.ai.translate.assert_not_awaited()
        later.message.delete.assert_not_awaited()
        self.ai.screen.assert_awaited_once()

    async def test_translate_delivery_failures_keep_original(self):
        self.ai.translate.side_effect = [InvalidAnswer(), "Доброй ночи", "Доброй ночи"]
        failed = self.update(1, 20, "/translate я спать")
        await self.app.command(failed, self.ctx)
        failed.message.delete.assert_not_awaited()
        unsent = self.update(2, 20, "/translate я спать")
        unsent.message.reply_text.side_effect = BadRequest("rejected")
        with self.assertRaises(BadRequest):
            await self.app.command(unsent, self.ctx)
        unsent.message.delete.assert_not_awaited()
        refused = self.update(3, 20, "/translate я спать")
        refused.message.delete.side_effect = BadRequest("missing permission")
        await self.app.command(refused, self.ctx)
        self.assertEqual(refused.message.reply_text.await_args_list[0].args[0], "Доброй ночи")
        self.assertIn("Удаление сообщений", refused.message.reply_text.await_args.args[0])

    async def test_translation_keeps_edited_message(self):
        entered, finish = asyncio.Event(), asyncio.Event()

        async def translate(text):
            entered.set()
            await finish.wait()
            return "Перевод старой версии"

        self.ai.translate.side_effect = translate
        await self.app.command(self.update(1, 20, "/translate"), self.ctx)
        draft = self.update(2, 20, "Старая версия")
        work = asyncio.create_task(self.app.message(draft, self.ctx))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            edit = self.update(2, 20, "Новая версия").message
            await self.app.message(NS(message=None, edited_message=edit), self.ctx)
        finally:
            finish.set()
            await work
        draft.message.delete.assert_not_awaited()
        self.assertIn("изменилась", draft.message.reply_text.await_args.args[0])
        self.ai.screen.assert_not_awaited()
        self.assertEqual(self.mem.history_count(0, STAMP + 1), 0)

    async def test_ai_input_and_malformed_output(self):
        def reply(req):
            data = json.loads(req.content)
            self.assertEqual(data["messages"][0]["role"], "system")
            self.assertEqual(data["messages"][1]["role"], "user")
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"tension":"true"}'}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            with self.assertRaises(InvalidAnswer):
                await AI(client, self.cfg).screen({"text": "реплика"}, [], [])

    async def test_history_diagnostics_distinguish_rejections_without_model_content(self):
        private = "private-api-payload"
        self.mem.add_message(1, "B", STAMP, "Давно хочу телескоп", STAMP)
        client = AsyncMock()
        self.app.history.ai = AI(client, self.cfg)
        for choice, reason in (
            ({"finish_reason": "length", "message": {"content": private}}, "truncated"),
            ({"message": {"content": private}}, "invalid_json"),
            ({"message": {"content": "[]"}}, "invalid_object"),
            ({"message": {}}, "invalid_model_response"),
            ({"message": {"content": json.dumps({"points": [{"id": 1, "quote": private}]})}}, "quote_mismatch"),
            ({"message": {"content": json.dumps({"advice": [{"ref": "m1", "idea": private, "why": ""}]})}},
             "empty_text field=why"),
            ({"message": {"content": json.dumps({"advice": [{"ref": "m1", "idea": private * 10}]})}},
             "text_too_long field=idea"),
        ):
            with self.subTest(reason=reason):
                client.post.return_value = httpx.Response(
                    200, json={"choices": [choice]}, request=httpx.Request("POST", self.cfg.ai_url)
                )
                msg = self.update(3, 30, "@test_pair_bot что подарить себе на нг")
                with self.assertLogs("pair_pause.history", level="INFO") as logs:
                    await self.app.message(msg, self.ctx)
                self.assertEqual(len(logs.records), 2)
                self.assertEqual([r.levelname for r in logs.records], ["INFO", "WARNING"])
                self.assertIn("attempt=2", logs.output[-1])
                self.assertIn("fallback=wishes", logs.output[-1])
                for entry in logs.output:
                    self.assertIn("reason=" + reason, entry)
                    for value in (private, "телескоп", "подарить", "test.local", "dummy"):
                        self.assertNotIn(value, entry)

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
        export["messages"][-1]["reply_to_message_id"] = 10
        rows = read_export(export, self.cfg)
        self.assertEqual([r["id"] for r in rows], [10, 12])
        self.assertEqual(self.mem.import_history(rows), 2)
        self.assertEqual(self.mem.import_history(rows), 0)
        self.assertEqual(dict(self.mem.db.execute("SELECT * FROM history_replies")), {12: 10})
        self.assertEqual(self.mem.window(), [])
        self.assertEqual(self.mem.history_count(0, STAMP + 1), 2)
        with self.assertRaises(ValueError):
            read_export({**export, "id": 456}, self.cfg)
