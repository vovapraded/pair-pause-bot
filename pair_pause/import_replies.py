"""Recover Telegram reply links from an HTML export without copying chat or media."""

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

from . import dialogue
from .import_speech import match_authors, message_blocks

REPLY = re.compile(r'<div class="reply_to details">\s*[^<]*<a href="(?:messages\d*\.html)?#go_to_message(\d+)"')


def manifest(root, zone):
    anchors, links = [], []
    for mid, sender, stamp, block in message_blocks(root, zone):
        anchors.append((mid, sender, stamp))
        reply = REPLY.search(block)
        if reply:
            links.append((mid, int(reply[1])))
    return {"anchors": anchors, "links": links}


def verified_links(db, group, data):
    if db.execute("SELECT group_id FROM instance").fetchone()[0] != group:
        raise ValueError("Другая группа.")
    history = {i: (actor, stamp) for i, actor, stamp in db.execute(
        "SELECT id,actor,stamp FROM history WHERE text!=''"
    )}
    focus = set()
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='focus_delivered'").fetchone():
        focus = {r[0] for r in db.execute("SELECT visible FROM focus_delivered")}
    mapping, matches = match_authors(data["anchors"], history, focus)
    seen, trusted = set(), set()
    for mid, sender, stamp in data["anchors"]:
        if mid in seen:
            raise ValueError("Дублирующийся ID.")
        seen.add(mid)
        # Focus uses a new visible ID, a bot sender and the original timestamp in history.
        if mid in history and (mid in focus or history[mid] == (mapping.get(sender), stamp)):
            trusted.add(mid)
    links = {}
    for child, parent in data["links"]:
        if child not in trusted or parent not in trusted or not 0 < parent < child:
            continue
        if child in links and links[child] != parent:
            raise ValueError("Неоднозначная связь.")
        links[child] = parent
    print(f"Совпали по ID и времени {len(matches)}, проверено связей {len(links)} из {len(data['links'])}.")
    return links


def load(db, group, data, check):
    with db:
        db.execute("BEGIN" if check else "BEGIN IMMEDIATE")
        links = verified_links(db, group, data)
        if check:
            return
        existing = dict(db.execute("SELECT child,parent FROM history_replies"))
        if any(existing.get(child, parent) != parent for child, parent in links.items()):
            raise ValueError("Расхождение с сохранённой связью.")
        added = db.executemany("INSERT OR IGNORE INTO history_replies VALUES(?,?)", links.items()).rowcount
        dialogue.rebuild(db)
        print(f"Добавлено связей {added}. Контекст пересобран.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("prepare")
    pack.add_argument("folder", type=Path)
    pack.add_argument("--zone", default="Europe/Moscow")
    commands.add_parser("load").add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        if sys.stdout.isatty():
            raise ValueError("Передайте поток команде load напрямую.")
        json.dump(manifest(args.folder, ZoneInfo(args.zone)), sys.stdout, separators=(",", ":"))
        return
    data = json.load(sys.stdin)
    path = Path(os.getenv("DATABASE_PATH", "data/pair.sqlite3"))
    mode = "ro" if args.check else "rw"
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, uri=True, timeout=15)
    try:
        load(db, int(os.environ["GROUP_ID"]), data, args.check)
    finally:
        db.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Импорт связей прерван ({type(exc).__name__}). Проверьте экспорт и сопоставление авторов.")
