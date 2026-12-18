"""Resumable speech recognition for Telegram voice and round video messages."""

import asyncio
import base64
import logging
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
from imageio_ffmpeg import get_ffmpeg_exe
from telegram.error import TelegramError

from .analysis import InvalidAnswer, failure_details
from .quota import DailyQuotaExceeded, QuotaBlocked, record_quota_error, utc_day
from .semantic import RESERVE

LOG = logging.getLogger(__name__)
MODEL = "@cf/openai/whisper-large-v3-turbo"
NEURONS_PER_MINUTE = 46.63
BYTES_PER_SECOND = 6000  # 48 kbit/s constant bitrate, including a small encoder delay.


def speech_media(msg):
    for kind in ("voice", "video_note"):
        media = getattr(msg, kind, None)
        if media:
            duration = getattr(media, "duration", 0)
            return dict(kind=kind, file_id=media.file_id,
                        identity=getattr(media, "file_unique_id", None) or media.file_id,
                        duration=duration.total_seconds() if hasattr(duration, "total_seconds") else duration)
    return None


def audio_track(path):
    """Use a seekable input for MP4. Strip video, cover art and identifying metadata."""
    result = subprocess.run(
        [get_ffmpeg_exe(), "-nostdin", "-v", "error", "-protocol_whitelist", "file",
         "-format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2,ogg,mp3,wav,aac,matroska,webm",
         "-threads", "1", "-i", str(path), "-map", "0:a:0", "-map_metadata", "-1",
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "48k",
         "-f", "mp3", "pipe:1"],
        capture_output=True, timeout=120,
    )
    if result.returncode or not result.stdout:
        raise ValueError("unreadable audio")
    return result.stdout


async def transcribe(ai, audio):
    url = f"https://api.cloudflare.com/client/v4/accounts/{ai.cfg.account}/ai/run/{MODEL}"
    response = await ai.post(url, {
        "audio": base64.b64encode(audio).decode("ascii"),
        "language": "ru", "task": "transcribe", "vad_filter": True,
        "condition_on_previous_text": False,
    })
    try:
        result = response.json()["result"]
        text = result["text"]
        if not isinstance(text, str):
            raise TypeError
        if result.get("transcription_info", {}).get("duration_after_vad") == 0:
            return ""
        return " ".join(text.split())
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise InvalidAnswer("invalid speech response") from exc


class SpeechWorker:
    """One consumer per bot. Keep live notes ahead of the historical import."""

    def __init__(self, memory, ai, quota):
        self.memory, self.db, self.ai, self.quota = memory, memory.db, ai, quota
        self.day = None
        self.left = 0
        self.refresh = 0

    async def budget(self):
        day = utc_day()
        if self.quota.is_empty(day):
            return 0
        if self.day != day or time.monotonic() >= self.refresh:
            left = await self.quota.remaining(day)
            if left is None or left == 0:
                return 0
            # Analytics can lag behind a fast import. Only a new UTC day refills the budget.
            self.left = min(left, self.left) if self.day == day else left
            self.day = day
            self.refresh = time.monotonic() + 60
        return self.left - RESERVE

    async def step(self, bot):
        now = int(time.time())
        if not self.db.execute(
            "SELECT 1 FROM speech WHERE transcript IS NULL AND retry_at<=? LIMIT 1", (now,)
        ).fetchone():
            return 5
        budget = await self.budget()
        if budget <= 0:
            return 60
        job = self.db.execute(
            """SELECT * FROM speech WHERE id=(
               SELECT id FROM speech WHERE transcript IS NULL AND retry_at<=? AND duration<=?
               ORDER BY file_id IS NULL, id DESC LIMIT 1)""",
            (now, budget * 60 / NEURONS_PER_MINUTE),
        ).fetchone()
        if not job:
            return 60
        try:
            audio = job["audio"]
            if audio is None:
                file = await bot.get_file(job["file_id"])
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "media"
                    await file.download_to_drive(custom_path=path)
                    audio = await asyncio.to_thread(audio_track, path)
            duration = len(audio) / BYTES_PER_SECOND
            cost = duration * NEURONS_PER_MINUTE / 60
            if cost > budget:
                with self.db:
                    self.db.execute("UPDATE speech SET duration=? WHERE id=? AND identity=?",
                                    (duration, job["id"], job["identity"]))
                return 1
            self.left -= cost
            text = await transcribe(self.ai, audio)
            self.memory.finish_speech(job, text)
        except (DailyQuotaExceeded, QuotaBlocked) as exc:
            record_quota_error(self.memory, exc)
            return 300
        except (httpx.HTTPError, InvalidAnswer, TelegramError, OSError, ValueError, subprocess.SubprocessError) as exc:
            # Do not log request URLs, media identifiers, server responses or transcripts.
            delay = min(3600, 30 * 2 ** min(job["attempts"], 7))
            with self.db:
                self.db.execute(
                    """UPDATE speech SET retry_at=?,attempts=attempts+1
                       WHERE id=? AND identity=? AND transcript IS NULL""",
                    (now + delay, job["id"], job["identity"]),
                )
            LOG.warning("Speech processing delayed attempt=%d retry_s=%d error=%s",
                        job["attempts"] + 1, delay, failure_details(exc))
            return 30 if isinstance(exc, (httpx.HTTPError, InvalidAnswer)) else 1
        return 0.25

    async def run(self, bot):
        while True:
            try:
                delay = await self.step(bot)
            except sqlite3.Error as exc:
                LOG.warning("Speech queue delayed (%s)", type(exc).__name__)
                delay = 30
            await asyncio.sleep(delay)
