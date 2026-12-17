"""Import two participants' messages from one Telegram Desktop JSON group export."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from .config import Config
from .memory import Memory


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
        if not isinstance(body, str):
            continue
        if row.get("date_unixtime"):
            ts = int(row["date_unixtime"])
        else:
            local = datetime.fromisoformat(row["date"])
            ts = int((local if local.tzinfo else local.replace(tzinfo=cfg.zone)).timestamp())
        mid = int(row["id"])
        edited = int(row["edited_unixtime"]) if row.get("edited_unixtime") else None
        if not body.strip() or body.startswith("/") or re.match(r"^\s*@\w*bot\b", body, re.I):
            if not edited:
                continue
            body = ""
        result[mid] = {"id": mid, "actor": actor, "stamp": ts, "text": body, "edited_at": edited}
        parent = row.get("reply_to_message_id")
        if body and type(parent) is int and 0 < parent < mid and not row.get("reply_to_peer_id"):
            result[mid]["reply_to"] = parent
    return sorted(result.values(), key=lambda m: m["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    path = parser.parse_args().export
    cfg = Config.load(telegram=False)
    rows = read_export(json.loads(path.read_bytes()), cfg)
    db = Memory(cfg.path, cfg.chat)
    try:
        changed = db.import_history(rows)
        print(f"Обработано реплик: {len(rows)}. Добавлено или обновлено: {changed}.")
    finally:
        db.db.close()


if __name__ == "__main__":
    main()
