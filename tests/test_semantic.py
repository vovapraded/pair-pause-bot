import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import httpx

from pair_pause.analysis import AI, InvalidAnswer
from pair_pause.memory import Memory
from pair_pause.profiles import memories
from pair_pause.quota import DailyQuotaExceeded
from pair_pause.semantic import DIM, SemanticIndex, embed


def response(body, status=200):
    return httpx.Response(status, json=body, request=httpx.Request("POST", "https://test.local"))


def vector(i):
    return [int(j == i) for j in range(DIM)]


class IndexTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Memory(Path(tmp.name) / "pair.sqlite3", -123)
        self.addCleanup(self.db.db.close)
        self.cfg = NS(account="test", ai_key="test", semantic_search=True)
        self.client = AsyncMock()
        self.ai = AI(self.client, self.cfg)
        self.index = SemanticIndex(self.cfg, self.db, self.ai)
        self.db.add_message(1, "A", 10, "Давно мечтаю о керамике", 10)
        self.db.add_message(2, "B", 20, "Не люблю поезда", 20)

    async def test_cosine_ranking_date_filter_and_edit(self):
        self.client.post.side_effect = [
            response({"result": {"data": [vector(0), vector(1)]}}),
            response({"result": {"data": [vector(1)]}}),
            response({"result": {"data": [vector(1)]}}),
            response({"result": {"data": [vector(1)]}}),
        ]
        await self.index.index(self.index.pending())
        self.assertFalse(self.index.pending())
        self.assertEqual(await self.index.search(["лепка"], 0, 21), [[1, 2]])
        self.assertEqual(await self.index.search(["лепка"], 11, 21), [[2]])
        self.assertEqual(await self.index.search(["лепка"], 0, 21, actor="B"), [[2]])
        self.db.add_message(1, "A", 10, "Передумала", 30, edited_at=30)
        self.assertEqual([r["id"] for r in self.index.pending()], [1])
        self.assertEqual([r["kind"] for r in memories(self.db.db, 0, 21, "A")], ["change"])
        self.db.exclude_message(2, "B", 20, 31)
        self.assertFalse(memories(self.db.db, 0, 21, "B"))
        self.assertEqual(await self.index.search(["лепка"], 0, 21), [])

    async def test_inflight_embedding_does_not_revive_a_replaced_message(self):
        rows = self.index.pending()
        self.client.post.return_value = response({"result": {"data": [vector(0), vector(1)]}})
        self.db.exclude_message(2, "B", 20, 31)
        self.db.add_message(1, "A", 10, "Другое", 31, edited_at=31)
        await self.index.index(rows)
        self.assertEqual(self.db.db.execute("SELECT count(*) FROM bge_m3").fetchone()[0], 0)

    async def test_search_http_failure_logs_status_without_question_or_credentials(self):
        self.client.post.return_value = response({"result": {"data": [vector(0), vector(1)]}})
        await self.index.index(self.index.pending())
        self.client.post.return_value = response({"error": "private details"}, 400)
        with self.assertLogs("pair_pause.semantic", level="WARNING") as logs:
            self.assertEqual(await self.index.search(["секрет"], 0, 21), [])
        self.assertIn("stage=search status=400", logs.output[0])
        for value in ("private details", "секрет", "account", "token"):
            self.assertNotIn(value, logs.output[0])

    async def test_bad_batch_is_not_saved_and_opt_out_makes_no_request(self):
        self.client.post.return_value = response({"result": {"data": [[0]]}})
        with self.assertRaises(InvalidAnswer):
            await self.index.index(self.index.pending())
        self.assertEqual(len(self.index.pending()), 2)
        self.index.enabled = False
        await self.index.run(None)
        self.assertEqual(await self.index.search(["тест"], 0, 50), [])
        self.client.post.assert_awaited_once()

    @patch("pair_pause.analysis.asyncio.sleep", new_callable=AsyncMock)
    async def test_retry_transient_errors_only(self, sleep):
        for transient in (httpx.ReadTimeout("test"), response({}, 503), response({}, 429)):
            self.client.post.side_effect = [transient, response({"result": {"data": [vector(0)]}})]
            self.assertEqual((await embed(self.ai, ["тест"])).shape, (1, DIM))
        self.client.post.side_effect = [response({"errors": [{"code": 3036}]}, 429)]
        with self.assertRaises(DailyQuotaExceeded):
            await embed(self.ai, ["тест"])
        self.assertEqual(sleep.await_count, 3)

    def test_memory_reopened_and_updates_kept_per_person(self):
        self.db.add_message(3, "A", 30, "Уже купила набор для керамики", 30)
        for i in range(4, 25):
            self.db.add_message(i, "A", 30 + i, "Купила чай", 30 + i)
        db = Memory(self.db.path, -123)
        self.addCleanup(db.db.close)
        a = {r["id"]: r["kind"] for r in memories(db.db, 0, 200, "A")}
        self.assertEqual((a[1], a[3]), ("wish", "change"))
        self.assertNotIn(2, a)
        self.assertEqual([r["kind"] for r in memories(db.db, 0, 200, "B")], ["dislike"])
