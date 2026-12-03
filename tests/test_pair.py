import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import httpx
from telegram.error import BadRequest

from pair_pause.analysis import AI, InvalidAnswer, agreements
from pair_pause.bot import PairBot
from pair_pause.config import Config
from pair_pause.import_history import ingest, read_export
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
        self.app = PairBot(self.cfg, self.mem, self.ai)
        self.bot = AsyncMock()
        self.bot.id = 99
        self.bot.get_chat_member.side_effect = lambda chat, uid: (
            NS(status="administrator", can_restrict_members=True) if uid == 99 else NS(status="member")
        )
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
            reply_text=AsyncMock(),
        )
        return NS(message=msg)

    async def conversation(self, tips, items=None):
        self.ai.screen.return_value = {"tension": True, "agreement": False}
        self.ai.review.return_value = tips, items or []
        await self.app.message(self.update(1, 20, "Первое сообщение"), self.ctx)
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
        self.bot.get_chat_member.side_effect = [NS(can_restrict_members=True), NS(status="creator")]
        calls = await self.conversation(("Выберите время разговора.", None, None))
        self.assertEqual(len(calls), 1)
        self.assertIn("добровольную", calls[0].args[0])
        self.assertNotIn("spoiler", calls[0].args[0])
        self.bot.restrict_chat_member.assert_not_awaited()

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
            return NS(status="restricted", until_date=deadline) if deadline else NS(status="member")

        self.bot.restrict_chat_member.side_effect = restrict
        self.bot.get_chat_member.side_effect = member
        result = await self.app.mute_pair(self.bot, "supergroup")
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

    async def test_failure_and_stale_dialogue_never_mute(self):
        await self.app.message(self.update(1, 20, "Начало"), self.ctx)
        self.ai.screen.side_effect = InvalidAnswer()
        await self.app.message(self.update(2, 30, "Ответ"), self.ctx)
        self.ai.screen.side_effect = None
        self.ai.screen.return_value = {"tension": True, "agreement": False}
        self.ai.review.return_value = (("Совет", None, None), [])
        msg = self.update(3, 30, "Давнее")
        msg.message.date = datetime.fromtimestamp(STAMP - 121, UTC)
        await self.app.message(msg, self.ctx)
        self.bot.restrict_chat_member.assert_not_awaited()

    async def test_commands_survive_restart_and_forget(self):
        for n, body in enumerate(
            ("/remember завтра Встретиться у театра", "/remember Предупреждать заранее"), 1
        ):
            await self.app.command(self.update(n, 20, body), self.ctx)
        reopened = Memory(self.cfg.path, self.cfg.chat)
        self.addCleanup(reopened.db.close)
        self.assertEqual(len(reopened.list()), 2)
        self.assertTrue(reopened.list("театр")[0]["day"])
        self.assertEqual(reopened.list("предупреждать")[0]["day"], None)
        m = self.update(3, 30, "/forget 2")
        await self.app.command(m, self.ctx)
        self.assertEqual(len(reopened.list()), 1)
        with self.assertRaises(ValueError):
            Memory(self.cfg.path, -555)

    async def test_advice_survives_omitted_agreements(self):
        ai = AI(None, self.cfg)
        ai.call = AsyncMock(return_value={
            "pause": True, "common": "Сделайте паузу.", "A": "", "B": "",
            "agreements_on_record": ["Старое решение"],
        })
        tips, new_items = await ai.review([{"id": 1}], ["Старое решение"])
        self.assertEqual(tips, ("Сделайте паузу.", None, None))
        self.assertEqual(new_items, [])

    async def test_ai_input_and_malformed_output(self):
        def reply(req):
            data = json.loads(req.content)
            self.assertEqual(data["messages"][0]["role"], "system")
            self.assertEqual(data["messages"][1]["role"], "user")
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"tension":"true"}'}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            with self.assertRaises(InvalidAnswer):
                await AI(client, self.cfg).screen([{"text": "реплика"}])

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
        self.ai.archive.return_value = [("Бронировать заранее", None, [10, 12])]
        self.assertEqual(await ingest(self.mem, self.ai, self.cfg, rows, "import:test"), 1)
        self.assertEqual(await ingest(self.mem, self.ai, self.cfg, rows, "import:test"), 0)
        self.assertEqual(self.ai.archive.await_count, 1)
        self.assertEqual(self.mem.window(), [])
        self.mem.forget(1)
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
