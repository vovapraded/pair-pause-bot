import asyncio
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from telegram.error import TimedOut

from pair_pause.alerts import AlertHandler, background, enqueue
from pair_pause.bot import PairBot
from pair_pause.monitor import Health, deliver


class AlertTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        handler = AlertHandler(self.folder)
        logger = logging.getLogger("pair_pause")
        logger.addHandler(handler)
        self.addCleanup(logger.removeHandler, handler)

    @patch("pair_pause.monitor.httpx.post")
    async def test_each_update_error_goes_to_private_chat_without_payload(self, post):
        post.return_value = httpx.Response(200, json={"ok": True})
        context = SimpleNamespace(error=TimedOut("private text"))
        for _ in range(2):
            await PairBot.error(None, object(), context)
        await PairBot.error(None, None, context)
        for path in sorted(self.folder.iterdir()):
            deliver(path, "dummy", 222)
        self.assertEqual(post.call_count, 3)
        for call in post.call_args_list:
            self.assertTrue(call.args[0].endswith("/sendMessage"))
            self.assertEqual(call.kwargs["json"]["chat_id"], 222)
            self.assertNotIn("private", call.kwargs["json"]["text"])
            self.assertIn("TimedOut", call.kwargs["json"]["text"])
        self.assertIn("Получение обновлений", post.call_args.kwargs["json"]["text"])
        self.assertFalse(list(self.folder.iterdir()))

    async def test_handled_http_error_and_crashed_worker_but_not_cancellation(self):
        try:
            req = httpx.Request("GET", "https://example.org/secret")
            httpx.Response(503, request=req).raise_for_status()
        except httpx.HTTPStatusError:
            logging.getLogger("pair_pause.history").warning("Search failed")

        async def fail():
            raise RuntimeError("secret")

        crashed = background("focus", fail())
        cancelled = background("diary", asyncio.sleep(10))
        cancelled.cancel()
        await asyncio.gather(crashed, cancelled, return_exceptions=True)
        self.assertCountEqual(
            [p.name.partition(" ")[2] for p in self.folder.iterdir()],
            ["Поиск по истории — HTTP 503", "Фокус — RuntimeError"],
        )

    def test_bad_configuration_queues_startup_error_without_polling(self):
        result = subprocess.run(
            [sys.executable, "-m", "pair_pause"],
            env={"ALERT_DIRECTORY": str(self.folder), "PATH": os.environ["PATH"]},
            capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("Запуск или работа бота — KeyError", next(self.folder.iterdir()).name)

    @patch("pair_pause.monitor.httpx.post")
    def test_retries_without_group_fallback(self, post):
        enqueue(self.folder, "Сбой")
        path = next(self.folder.iterdir())
        with self.assertRaises(ValueError):
            deliver(path, "dummy", -123)
        post.assert_not_called()
        post.side_effect = [
            httpx.ReadTimeout("private"),
            httpx.Response(429, json={"ok": False, "parameters": {"retry_after": 73}}),
            httpx.Response(200, json={"ok": True}),
        ]
        for delay in (60, 73):
            self.assertEqual(deliver(path, "dummy", 222), delay)
            self.assertTrue(path.exists())
        deliver(path, "dummy", 222)
        self.assertFalse(path.exists())
        self.assertTrue(all(c.kwargs["json"]["chat_id"] == 222 for c in post.call_args_list))


class HealthTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.proc = Path(tmp.name)
        self.health = Health(self.proc, self.proc)
        self.disk = SimpleNamespace(f_blocks=100, f_bavail=40, f_frsize=1024**2, f_files=100, f_favail=20)
        self.sample(100)

    def sample(self, busy, idle=100, free=512, kills=2):
        (self.proc / "meminfo").write_text(f"MemTotal: 1024000 kB\nMemAvailable: {free * 1024} kB\n")
        (self.proc / "vmstat").write_text(f"oom_kill {kills}\n")
        (self.proc / "stat").write_text(f"cpu  {busy} 0 0 {idle} 0 0 0 0 0 0\n")

    def check(self, state="active", restarts=0, result="success"):
        status = f"ActiveState={state}\nNRestarts={restarts}\nResult={result}\n"
        with (
            patch("pair_pause.monitor.subprocess.run", return_value=SimpleNamespace(stdout=status)),
            patch("pair_pause.monitor.os.statvfs", return_value=self.disk),
        ):
            return list(self.health.changes())

    def test_thresholds_recovery_and_oom(self):
        self.assertEqual(self.check(), [])
        self.disk.f_bavail = self.disk.f_favail = 3
        self.sample(200, free=80, kills=3)
        warnings = self.check()
        self.assertEqual(len(warnings), 4)
        for hint in ("80 МБ", "3 МБ", "inode", "OOM"):
            self.assertIn(hint, " ".join(warnings))
        self.sample(300, free=70, kills=3)
        self.assertIn("CPU", self.check()[0])
        self.sample(400, free=70, kills=3)
        self.assertEqual(self.check(), [])
        self.sample(405, idle=200, kills=3)
        self.assertEqual(self.check(), [])
        self.sample(410, idle=300, free=60, kills=4)
        self.assertEqual(len(self.check()), 2)

    def test_service_failure_and_restart_between_checks(self):
        self.assertEqual(self.check(), [])
        self.assertEqual(self.check("deactivating"), [])
        self.assertEqual(self.check(), [])
        self.assertIn("перезапустился", self.check(restarts=1)[0])
        self.assertEqual(self.check(restarts=1), [])
        self.assertIn("OOM", self.check("failed", 1, "oom-kill")[0])
        self.assertEqual(self.check("failed", 1, "oom-kill"), [])
        self.assertEqual(self.check(), [])
        self.assertIn("аварийно", self.check("failed", 0, "exit-code")[0])
