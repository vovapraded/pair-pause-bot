"""Extract shared agreements from a single Telegram Desktop JSON export."""

import argparse
import asyncio
import hashlib
import json
from datetime import datetime
from pathlib import Path

import httpx

from .analysis import AI, InvalidAnswer
from .bot import store_findings
from .config import Config
from .journal import Journal
from .memory import Memory, ai_rows
from .quota import DailyQuotaExceeded, utc_day

BATCH = 14
OVERLAP = 6


def read_export(data, cfg):
    kind = data.get("type")
    group = int(data["id"])
    if kind not in {"private_group", "public_group", "private_supergroup", "public_supergroup"}:
        raise ValueError("Нужен экспорт одной группы из Telegram Desktop.")
    ids = {group} if group < 0 else {-group, -1_000_000_000_000 - group}
    if cfg.chat not in ids:
        raise ValueError("Группа в экспорте не совпадает с GROUP_ID.")
    result = {}
    for row in data["messages"]:
        sender = str(row.get("from_id", ""))
        if row.get("type") != "message" or not sender.startswith("user") or not sender[4:].isdigit():
            continue
        actor = cfg.author(int(sender[4:]))
        if not actor:
            continue
        body = row.get("text", "")
        if isinstance(body, list):
            body = "".join(p if isinstance(p, str) else p.get("text", "") for p in body)
        if not isinstance(body, str) or not body.strip() or body.startswith("/"):
            continue
        if row.get("date_unixtime"):
            ts = int(row["date_unixtime"])
        else:
            local = datetime.fromisoformat(row["date"])
            ts = int((local if local.tzinfo else local.replace(tzinfo=cfg.zone)).timestamp())
        mid = int(row["id"])
        result[mid] = {"id": mid, "actor": actor, "stamp": ts, "text": body[:1600]}
    return sorted(result.values(), key=lambda m: m["id"])


async def ingest(db, ai, cfg, rows, key):
    journal = Journal(db)
    start = db.state(key)
    added = 0
    for pos in range(start, len(rows), BATCH):
        batch = rows[max(0, pos - OVERLAP) : pos + BATCH]
        new_ids = {row["id"] for row in rows[pos : pos + BATCH]}
        items, notes = await ai.archive(ai_rows(batch, cfg.zone, length=1100), new_ids)
        added += store_findings(db, items, batch, cfg.zone)
        if notes:
            journal.record(notes)
        db.state_set(key, min(pos + BATCH, len(rows)))
    return added


async def run(path):
    cfg = Config.load(telegram=False)
    raw = path.read_bytes()
    key = "import:journal:" + hashlib.sha256(raw).hexdigest()
    rows = read_export(json.loads(raw), cfg)
    db = Memory(cfg.path, cfg.chat)
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            added = await ingest(db, AI(client, cfg), cfg, rows, key)
            print(f"Реплик участников: {len(rows)}. Новых договорённостей: {added}.")
    except DailyQuotaExceeded:
        db.state_set("quota_empty", utc_day().toordinal())
        raise
    finally:
        db.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    try:
        asyncio.run(run(parser.parse_args().export))
    except (httpx.HTTPError, InvalidAnswer) as exc:
        raise SystemExit(f"Импорт прерван ({type(exc).__name__}). Повторите с тем же файлом.") from None


if __name__ == "__main__":
    main()
