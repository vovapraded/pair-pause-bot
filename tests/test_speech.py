import base64
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch
from zoneinfo import ZoneInfo

import httpx
from imageio_ffmpeg import get_ffmpeg_exe

from pair_pause.history import ALL_TIME, History, source_quotes
from pair_pause.import_speech import enqueue, manifest, resolve, restored
from pair_pause.memory import Memory
from pair_pause.quota import DailyQuotaExceeded
from pair_pause.semantic import DIM
from pair_pause.speech import MODEL, SpeechWorker, audio_track

AUDIO = b"mock audio"
MEDIA = dict(identity="sample", kind="voice", duration=3, file_id="sample-id")


class SpeechTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cfg = NS(chat=-1001234567890, zone=ZoneInfo("Europe/Moscow"), account="test",
                      names=("Май", "Июль"), semantic_search=True)
        self.mem = Memory(self.root / "archive.db", self.cfg.chat)
        self.addCleanup(self.mem.db.close)
        self.db = self.mem.db
        self.ai = AsyncMock(cfg=self.cfg)
        self.quota = NS(is_empty=Mock(return_value=False), remaining=AsyncMock(return_value=8000))
        self.worker = SpeechWorker(self.mem, self.ai, self.quota)

    def test_extract_real_audio_from_round_video(self):
        path = self.root / "untrusted"
        subprocess.run([get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "color=s=64x64",
                        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", "1",
                        "-c:v", "mpeg4", "-c:a", "aac", "-f", "mp4", str(path)], check=True)
        output = audio_track(path)
        self.assertTrue(5500 < len(output) < 7500)
        self.assertNotIn(b"ftyp", output)

    async def test_live_whisper_to_history_vectors_and_verified_source(self):
        with self.db:
            self.mem.queue_speech(123, "A", 10, MEDIA)
        self.ai.post.return_value = httpx.Response(200, json={"result": {"text": "Я хочу увидеть маяк"}})
        bot = AsyncMock()
        with patch("pair_pause.speech.audio_track", return_value=AUDIO):
            await self.worker.step(bot)
        bot.get_file.assert_awaited_once_with("sample-id")
        url, payload = self.ai.post.await_args.args
        self.assertTrue(url.endswith(MODEL))
        self.assertEqual((payload["language"], payload["task"]), ("ru", "transcribe"))
        self.assertEqual(base64.b64decode(payload["audio"]), AUDIO)
        self.assertEqual(self.mem.history_hits(*ALL_TIME, "маяк"), [123])
        self.assertTrue(self.db.execute("SELECT 1 FROM personal_cues WHERE id=123").fetchone())
        self.assertFalse(self.mem.window())
        history = History(self.cfg, self.mem, self.ai)
        self.ai.post.return_value = httpx.Response(200, json={"result": {"data": [[1] * DIM]}})
        await history.semantic.index(history.semantic.pending())
        self.assertEqual(await history.candidates(["башня"], *ALL_TIME), [123])
        self.assertFalse(history.semantic.pending())
        rows = self.mem.history_context(123, *ALL_TIME)
        self.assertIn("расшифровка голосового", source_quotes(self.cfg, rows))
        self.ai.call.return_value = {"points": [{"id": 123, "quote": "хочу увидеть маяк", "text": "Маяк"}]}
        answer = await history.report(rows, "поиск", datetime.now(), "A", check=True)
        self.assertIn("расшифровка голосового", answer)
        self.assertIn("/123", answer)
        self.assertIsNone(self.db.execute("SELECT file_id FROM speech").fetchone()[0])

    async def test_budget_retry_and_silence(self):
        with self.db:
            self.mem.queue_speech(1, "B", 2, {**MEDIA, "file_id": None}, audio=AUDIO)
        self.quota.remaining.return_value = None
        await self.worker.step(None)
        self.quota.remaining.return_value = 3001
        await self.worker.step(None)
        self.ai.post.assert_not_awaited()
        self.quota.remaining.return_value = 8000
        worker = SpeechWorker(self.mem, self.ai, self.quota)
        self.ai.post.side_effect = [httpx.ReadTimeout("timeout"),
                                    httpx.Response(200, json={"result": {"text": ""}})]
        await worker.step(None)
        row = self.db.execute("SELECT * FROM speech").fetchone()
        self.assertIsNone(row["transcript"])
        self.assertEqual(row["attempts"], 1)
        with self.db:
            self.db.execute("UPDATE speech SET retry_at=0")
        await worker.step(None)
        self.assertEqual(tuple(self.db.execute("SELECT audio, transcript FROM speech").fetchone()), (None, ""))
        self.assertEqual(self.mem.history_count(*ALL_TIME), 0)

    async def test_revised_zero_does_not_freeze_speech_budget_for_the_day(self):
        self.quota.remaining.side_effect = [8000, 0, 7500]
        self.assertEqual(await self.worker.budget(), 5000)
        self.worker.refresh = 0
        self.assertEqual(await self.worker.budget(), 0)
        self.assertEqual(await self.worker.budget(), 4500)

    async def test_quota_exceeded_keeps_pending_audio(self):
        with self.db:
            self.mem.queue_speech(1, "A", 1, {**MEDIA, "file_id": None}, audio=AUDIO)
        self.ai.post.side_effect = DailyQuotaExceeded("quota", request=Mock(), response=Mock())
        await self.worker.step(None)
        self.assertTrue(self.mem.state("quota_empty"))
        self.assertEqual(self.db.execute("SELECT audio FROM speech").fetchone()[0], AUDIO)

    def test_inflight_replacement_and_exclusion(self):
        with self.db:
            self.mem.queue_speech(1, "A", 1, MEDIA)
        old = self.db.execute("SELECT * FROM speech").fetchone()
        with self.db:
            self.mem.queue_speech(1, "A", 1, {**MEDIA, "identity": "v2"}, edited_at=2)
        self.mem.finish_speech(old, "Устаревший текст")
        new = self.db.execute("SELECT * FROM speech").fetchone()
        self.mem.exclude_message(1, "A", 1, 3)
        self.mem.finish_speech(new, "Исключённый текст")
        self.assertEqual(self.mem.history_count(*ALL_TIME), 0)

    def test_import_resume_and_duplicates(self):
        rows = {42: ("A", 90, "video_note")}
        line = json.dumps([42, base64.b64encode(AUDIO).decode()])
        with self.assertRaises(ValueError):
            enqueue(self.mem, rows, [line])
        job = self.db.execute("SELECT * FROM speech").fetchone()
        self.mem.finish_speech(job, "Планы на завтра")
        enqueue(self.mem, rows, io.StringIO(line + "\nnull\n"))
        self.assertEqual(self.mem.history_count(*ALL_TIME), 1)
        self.assertEqual(self.mem.history_hits(*ALL_TIME, "планы"), [42])
        self.assertIsNone(self.db.execute("SELECT audio FROM speech").fetchone()[0])
        self.assertIn("расшифровка кружка", source_quotes(self.cfg, self.mem.history_rows(*ALL_TIME)))

    def test_html_joined_notes_and_traversal(self):
        folder = self.root / "voice_messages"
        folder.mkdir()
        (folder / "test file.ogg").write_bytes(AUDIO)
        page = self.root / "messages.html"
        date = '<div class="pull_right date details" title="12 December 2026, 11:22:33"></div>'
        sample = (f'<div class="message default clearfix" id="message3">{date}'
                  '<div class="from_name">Человек</div></div>'
                  f'<div class="message default clearfix joined" id="message5">{date}'
                  '<a href="voice_messages/test%20file.ogg"></a></div>')
        page.write_text(sample, encoding="utf-8")
        data, paths = manifest(self.root, self.cfg.zone)
        self.assertEqual(data["notes"][0][1], data["anchors"][0][1])
        self.assertNotIn("Человек", str(data))
        self.assertEqual(paths[5].read_bytes(), AUDIO)
        page.write_text(sample.replace("test%20file.ogg", "../archive.db"), encoding="utf-8")
        with self.assertRaises(ValueError):
            manifest(self.root, self.cfg.zone)

    def test_import_requires_matching_group_authors_and_focus_header(self):
        self.db.executescript("""
            CREATE TABLE focus_delivered (visible INTEGER);
            INSERT INTO focus_delivered VALUES (52);
            CREATE TABLE focus_erased (id INTEGER);
            CREATE TABLE focus_messages (id INTEGER);
        """)
        anchors = []
        for i in range(20):
            self.mem.add_message(i, "AB"[i % 2], 100 + i, "Тест", 150)
            anchors.append((i, i % 2, 100 + i))
        digest = hashlib.sha256(self.cfg.names[1].encode()).hexdigest()
        header = (2, "31.12 23:59:50", digest)
        stamp = int(datetime(2026, 1, 1, 0, 0, 1, tzinfo=self.cfg.zone).timestamp())
        data = {"anchors": anchors, "notes": [(50, 0, 200, "voice", None), (52, 2, stamp, "video_note", header)]}
        rows = resolve(self.db, self.cfg, data)
        self.assertEqual(rows[52], ("B", stamp - 11, "video_note"))
        with self.assertRaises(ValueError):
            restored(header, 7, stamp, self.cfg)
        with self.assertRaises(ValueError):
            resolve(self.db, self.cfg, {**data, "anchors": anchors[:15]})
