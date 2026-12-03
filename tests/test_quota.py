import asyncio
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import httpx
from telegram.error import NetworkError

from pair_pause.analysis import AI
from pair_pause.bot import PairBot
from pair_pause.memory import Memory
from pair_pause.quota import DailyQuotaExceeded, Quota, rejects_daily_quota


def usage(n):
    rows = [{"sum": {"totalNeurons": n}}] if n is not None else []
    return {"data": {"viewer": {"accounts": [{"aiInferenceAdaptiveGroups": rows}]}}}


class QuotaTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "bot.sqlite3"
        self.db = Memory(self.path, -1000123)
        self.addCleanup(self.db.db.close)
        self.cfg = SimpleNamespace(
            account="account",
            analytics_key="analytics",
            ai_key="inference",
            chat=-1000123,
            zone=ZoneInfo("Europe/Moscow"),
            ai_url="https://invalid.test/chat",
            model="model",
            author=lambda uid: "A",
        )
        self.day = date(2026, 12, 3)
        self.clock = patch("pair_pause.quota.utc_day", return_value=self.day).start()
        self.addCleanup(patch.stopall)
        self.client = AsyncMock()
        self.bot = AsyncMock()
        self.quota = Quota(self.client, self.cfg, self.db)

    def respond(self, doc):
        self.client.post.return_value = httpx.Response(
            200, json=doc, request=httpx.Request("POST", "https://test")
        )

    async def test_command_queries_analytics_without_inference(self):
        self.respond(usage(1200.25))
        pair = PairBot(self.cfg, self.db, AI(self.client, self.cfg))
        msg = SimpleNamespace(
            chat_id=self.cfg.chat,
            from_user=SimpleNamespace(is_bot=False, id=1),
            sender_chat=None,
            text="/quota@pair_bot",
            reply_text=AsyncMock(),
        )
        await pair.command(SimpleNamespace(message=msg), SimpleNamespace(bot=self.bot))
        answer = msg.reply_text.await_args.args[0]
        self.assertIn("8 799", answer)
        self.assertIn("88,0%", answer)
        self.assertIn("03:00 МСК", answer)
        args, kwargs = self.client.post.await_args
        self.assertEqual(args, ("https://api.cloudflare.com/client/v4/graphql",))
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer analytics")
        self.assertEqual(kwargs["json"]["variables"], {"account": "account", "day": "2026-12-03"})
        self.bot.send_message.assert_not_awaited()

    async def test_no_usage_vs_no_statistics(self):
        self.respond(usage(None))
        self.assertEqual(await self.quota.remaining(self.day), 10000)
        for doc in (
            {"errors": [{"message": "denied"}]},
            {"data": {"viewer": {"accounts": []}}},
            usage(-1),
            {"data": None},
        ):
            self.respond(doc)
            self.assertIsNone(await self.quota.remaining(self.day))
            self.assertFalse(self.quota.is_empty(self.day))

    async def test_exhaustion_persists_retries_and_resets(self):
        self.respond(usage(10003.5))
        self.assertEqual(await self.quota.remaining(self.day), 0)
        self.bot.send_message.side_effect = NetworkError("offline")
        await self.quota.notify(self.bot)
        self.assertEqual(self.db.state("quota_notified"), 0)
        self.bot.send_message.side_effect = None
        await asyncio.gather(self.quota.notify(self.bot), self.quota.notify(self.bot))
        self.assertEqual(self.bot.send_message.await_count, 2)
        self.assertEqual(self.bot.send_message.await_args.kwargs["chat_id"], self.cfg.chat)
        reopened = Memory(self.path, self.cfg.chat)
        self.addCleanup(reopened.db.close)
        new = Quota(self.client, self.cfg, reopened)
        await new.notify(self.bot)
        self.assertEqual(self.bot.send_message.await_count, 2)
        tomorrow = self.day + timedelta(days=1)
        self.clock.return_value = tomorrow
        self.respond(usage(10))
        self.assertEqual(await new.remaining(tomorrow), 9990)
        await new.notify(self.bot)
        self.bot.send_message.reset_mock()
        self.respond(usage(10000))
        await new.remaining(tomorrow)
        await new.notify(self.bot)
        self.bot.send_message.assert_awaited_once()

    async def test_immediate_quota_error_vs_temporary_rate_limit(self):
        req = httpx.Request("POST", "https://test")
        for status, body, daily in [
            (429, {"errors": [{"code": 3036}]}, True),
            (
                429,
                {
                    "error": {
                        "message": "AiError: 4006: You have used up your daily free allocation of 10,000 neurons."
                    }
                },
                True,
            ),
            (400, {"error": {"message": "invalid input, length 3036"}}, False),
            (429, {"errors": [{"code": 3040}]}, False),
            (429, {"error": {"message": "Too many requests"}}, False),
        ]:
            res = httpx.Response(status, json=body, request=req)
            self.assertEqual(rejects_daily_quota(res), daily)
            self.client.post.return_value = res
            with self.assertRaises(httpx.HTTPStatusError) as ctx:
                await AI(self.client, self.cfg).screen({"text": "test"}, [], [])
            self.assertEqual(isinstance(ctx.exception, DailyQuotaExceeded), daily)
