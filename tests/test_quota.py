import asyncio
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import httpx
from telegram.error import NetworkError

from pair_pause.analysis import AI
from pair_pause.bot import PairBot
from pair_pause.memory import Memory
from pair_pause.quota import DailyQuotaExceeded, Quota, QuotaBlocked, rejects_daily_quota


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
            names=("Май", "Июль"),
            author=lambda uid: "A",
        )
        self.day = date(2026, 12, 3)
        self.clock = patch("pair_pause.quota.utc_day", return_value=self.day).start()
        patch("pair_pause.analysis.utc_day", self.clock).start()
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

    async def test_estimate_blocks_inference_but_refresh_restores_it(self):
        pair = PairBot(self.cfg, self.db, AI(self.client, self.cfg))
        msg = SimpleNamespace(date=datetime.now(self.cfg.zone), reply_text=AsyncMock())
        self.respond(usage(10001))
        self.assertEqual(await pair.quota.remaining(self.day), 0)
        self.client.post.reset_mock()
        await pair.answer_question(msg, self.bot, "A", None, "Где встречаемся?")
        self.assertIn("квота", msg.reply_text.await_args.args[0])
        self.assertEqual(self.db.state("quota_rejected"), 0)
        await pair.answer_question(msg, self.bot, "A", None, "Кто я?")
        self.assertIn("Май", msg.reply_text.await_args.args[0])
        self.client.post.assert_not_awaited()

        for doc in (usage(None), {"errors": [{"message": "offline"}]}):
            self.respond(doc)
            self.assertIsNone(await pair.quota.remaining(self.day))
            self.assertTrue(pair.quota.is_empty(self.day))
        self.respond(usage(6700))
        self.assertIn("3 300", await pair.quota.report())
        self.assertFalse(pair.quota.is_empty(self.day))
        self.respond({"choices": [{"message": {"content": '{"answer":"Ответ модели"}'}}]})
        await pair.answer_question(msg, self.bot, "A", None, "Расскажи про космос")
        self.assertEqual(msg.reply_text.await_args.args[0], "Ответ модели")
        self.bot.send_message.assert_awaited_once()

    async def test_api_refusal_wins_over_pending_analytics_and_survives_restart(self):
        pair = PairBot(self.cfg, self.db, AI(self.client, self.cfg))
        msg = SimpleNamespace(date=datetime.now(self.cfg.zone), reply_text=AsyncMock())
        req = httpx.Request("POST", "https://test")

        async def respond(url, **kwargs):
            if url.endswith("/graphql"):
                await pair.answer_question(msg, self.bot, "A", None, "Расскажи про космос")
                return httpx.Response(200, json=usage(1100), request=req)
            return httpx.Response(429, json={"errors": [{"code": 3036}]}, request=req)

        self.client.post.side_effect = respond
        self.assertEqual(await pair.quota.remaining(self.day), 0)
        self.assertIn("квота", msg.reply_text.await_args.args[0])
        reopened = Memory(self.path, self.cfg.chat)
        self.addCleanup(reopened.db.close)
        new = PairBot(self.cfg, reopened, AI(self.client, self.cfg))
        self.assertEqual(await new.quota.remaining(self.day), 0)
        self.assertIn("отклонил запрос", await new.quota.report())
        with self.assertRaises(QuotaBlocked):
            await new.ai.post("https://test", {})
        self.assertEqual(self.client.post.await_count, 2)
        self.clock.return_value += timedelta(days=1)
        self.client.post.side_effect = None
        self.respond(usage(15))
        self.assertEqual(await new.quota.remaining(self.clock.return_value), 9985)
        self.assertFalse(new.quota.is_empty(self.clock.return_value))

    async def test_communication_metrics_survive_quota_refusal_and_local_block(self):
        pair = PairBot(self.cfg, self.db, AI(self.client, self.cfg))
        now = datetime(2026, 12, 3, 10, tzinfo=self.cfg.zone)
        msg = SimpleNamespace(date=now, reply_text=AsyncMock())
        for mid, ago in enumerate((17, 1), 1):
            stamp = int((now - timedelta(days=ago)).timestamp())
            self.db.add_message(mid, "B", stamp, "Привет", stamp)
        self.client.post.return_value = httpx.Response(
            429, json={"errors": [{"code": 3036}]}, request=httpx.Request("POST", "https://test")
        )
        for _ in range(2):
            await pair.answer_question(msg, self.bot, "A", None, "Как изменилось наше общение за последний месяц?")
            self.assertIn("Активность в переписке", msg.reply_text.await_args.args[0])
            self.assertTrue(pair.quota.rejected(self.day))
        self.client.post.assert_awaited_once()

    async def test_limit_reached_between_attempts_cancels_retry(self):
        pair = PairBot(self.cfg, self.db, AI(self.client, self.cfg))
        self.client.post.return_value = httpx.Response(503, request=httpx.Request("POST", "https://test"))

        async def hit_limit(seconds):
            self.db.state_set("quota_empty", self.day.toordinal())

        with patch("pair_pause.analysis.asyncio.sleep", side_effect=hit_limit):
            with self.assertRaises(QuotaBlocked):
                await pair.ai.post("https://test", {})
        self.client.post.assert_awaited_once()

    async def test_self_gift_distinguishes_temporary_errors_from_daily_refusal(self):
        pair = PairBot(self.cfg, self.db, AI(self.client, self.cfg))
        msg = SimpleNamespace(date=datetime.now(self.cfg.zone), reply_text=AsyncMock())
        self.db.add_message(1, "B", 100, "Хочу себе телескоп", 100)
        req = httpx.Request("POST", "https://test")
        self.client.post.side_effect = [
            httpx.Response(502, request=req),
            httpx.Response(502, request=req),
            httpx.Response(429, json={"errors": [{"code": 3036}]}, request=req),
        ]
        with patch("pair_pause.analysis.asyncio.sleep", new_callable=AsyncMock):
            await pair.answer_question(msg, self.bot, "B", None, "что подарить себе на нг")
        self.assertIn("Хочу себе телескоп", msg.reply_text.await_args.args[0])
        self.assertFalse(pair.quota.is_empty(self.day))
        self.assertEqual(self.client.post.await_count, 2)
        await pair.answer_question(msg, self.bot, "B", None, "что подарить себе на нг")
        self.assertIn("квота", msg.reply_text.await_args.args[0])
        self.assertTrue(pair.quota.rejected(self.day))
        self.assertEqual(self.client.post.await_count, 3)

    async def test_refusal_across_utc_midnight_does_not_block_the_new_day(self):
        pair = PairBot(self.cfg, self.db, AI(self.client, self.cfg))
        msg = SimpleNamespace(date=datetime.now(self.cfg.zone), reply_text=AsyncMock())

        async def delayed(*args, **kwargs):
            self.clock.return_value += timedelta(days=1)
            return httpx.Response(429, json={"errors": [{"code": 3036}]},
                                  request=httpx.Request("POST", "https://test"))

        self.client.post.side_effect = delayed
        await pair.answer_question(msg, self.bot, "A", None, "Расскажи про космос")
        self.assertFalse(pair.quota.is_empty(self.clock.return_value))
        self.bot.send_message.assert_not_awaited()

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
