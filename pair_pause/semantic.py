"""Compact BGE-M3 vectors, resumable backfill and bounded-memory cosine search."""

import asyncio
import logging
import sqlite3
import time

import httpx
import numpy as np

from . import dialogue
from .analysis import InvalidAnswer
from .dialogue import DIM
from .quota import DailyQuotaExceeded, QuotaBlocked, record_quota_error, utc_day

LOG = logging.getLogger(__name__)
BATCH = 96
RESERVE = 3000


async def embed(ai, texts):
    url = f"https://api.cloudflare.com/client/v4/accounts/{ai.cfg.account}/ai/run/@cf/baai/bge-m3"
    response = await ai.post(url, {"text": texts, "truncate_inputs": True})
    try:
        values = np.asarray(response.json()["result"]["data"], dtype=np.float32)
        if values.shape != (len(texts), DIM) or not np.isfinite(values).all():
            raise ValueError
        scale = np.abs(values).max(axis=1, keepdims=True)
        if not scale.all():
            raise ValueError
        # One byte per dimension. Normalize again after quantization when taking cosines.
        return np.rint(values / scale * 127).astype(np.int8)
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise InvalidAnswer("invalid embedding batch") from exc


def _rank(rows, vectors, limit):
    best = [[] for _ in vectors]
    while batch := rows.fetchmany(512):
        matrix = np.frombuffer(b"".join(r[1] for r in batch), dtype=np.int8)
        matrix = matrix.reshape(-1, DIM).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1)
        scores = np.einsum("ij,kj->ki", matrix, vectors) / np.maximum(norms, 1)
        for ranking, similarities in zip(best, scores, strict=True):
            top = np.argsort(similarities)[-limit:]
            ranking.extend((float(similarities[i]), batch[i][0]) for i in top)
            ranking.sort(reverse=True)
            del ranking[limit:]
    return [[mid for _, mid in ranking] for ranking in best]


def nearest(path, start, end, queries, limit=48, *, actor=None, context=False):
    vectors = queries.astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        # Use the same query embedding and database snapshot for both rankings.
        db.execute("BEGIN")
        rows = db.execute(
            """SELECT v.id,v.vec FROM bge_m3 v JOIN history h ON h.id=v.id
               WHERE h.stamp>=? AND h.stamp<? AND length(v.vec)=?
                 AND (? IS NULL OR h.actor=?)""", (start, end, DIM, actor, actor)
        )
        results = _rank(rows, vectors, limit)
        if context:
            rows = db.execute(
                """SELECT v.id,v.vec FROM dialogue_vectors v JOIN history h ON h.id=v.id
                   WHERE v.first_stamp>=? AND v.last_stamp<? AND length(v.vec)=?
                     AND (? IS NULL OR h.actor=?)""", (start, end, DIM, actor, actor)
            )
            results.extend(hits for hits in _rank(rows, vectors, limit) if hits)
        return results
    finally:
        db.close()


class SemanticIndex:
    def __init__(self, cfg, db, ai):
        self.db, self.ai = db, ai
        self.enabled = getattr(cfg, "semantic_search", False)

    async def search(self, queries, start, end, *, actor=None, context=False):
        if not self.enabled or not self.db.db.execute("SELECT 1 FROM bge_m3 LIMIT 1").fetchone():
            return []
        try:
            texts = list(dict.fromkeys(q[:600] for q in queries if q.strip()))[:5]
            if not texts:
                return []
            vectors = await asyncio.wait_for(embed(self.ai, texts), timeout=12)
            return await asyncio.to_thread(nearest, self.db.path, start, end, vectors, actor=actor, context=context)
        except DailyQuotaExceeded:
            raise
        except (httpx.HTTPError, InvalidAnswer, asyncio.TimeoutError, sqlite3.Error) as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else "-"
            LOG.warning("Vector search unavailable (%s) stage=search status=%s", type(exc).__name__, status)
            return []

    def pending(self):
        return self.db.db.execute(
            """SELECT h.id,h.text FROM history h LEFT JOIN bge_m3 v ON h.id=v.id
               WHERE h.text!='' AND v.id IS NULL ORDER BY h.id DESC LIMIT ?""", (BATCH,)
        ).fetchall()

    async def index(self, rows):
        # A Telegram edit may arrive during inference, including a second edit in the same second.
        vectors = await embed(self.ai, [r["text"] for r in rows])
        with self.db.db:
            self.db.db.executemany(
                """INSERT OR IGNORE INTO bge_m3(id,vec)
                   SELECT id,? FROM history WHERE id=? AND text=? AND text!=''""",
                ((v.tobytes(), r["id"], r["text"]) for r, v in zip(rows, vectors, strict=True)),
            )
            dialogue.refresh_embeddings(self.db.db, [r["id"] for r in rows])

    async def run(self, quota):
        checked_until = 0
        while self.enabled:
            try:
                rows = self.pending()
                if not rows or quota.is_empty(utc_day()):
                    await asyncio.sleep(60)
                    continue
                if time.monotonic() >= checked_until:
                    left = await quota.remaining(utc_day())
                    if left is None or left <= RESERVE:
                        await asyncio.sleep(300)
                        continue
                    checked_until = time.monotonic() + 60
                await self.index(rows)
                await asyncio.sleep(0.25)
            except (DailyQuotaExceeded, QuotaBlocked) as exc:
                record_quota_error(self.db, exc)
            except (httpx.HTTPError, InvalidAnswer, sqlite3.Error) as exc:
                LOG.warning("Embedding backfill paused (%s)", type(exc).__name__)
                await asyncio.sleep(60)
