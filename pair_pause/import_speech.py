"""Stream Telegram Desktop HTML voice/video notes into the bot's speech queue."""

import argparse
import base64
import hashlib
import html
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote
from zoneinfo import ZoneInfo

from .config import Config
from .memory import Memory
from .speech import BYTES_PER_SECOND, audio_track

FOLDERS = {"voice_messages": "voice", "round_video_messages": "video_note"}
HEADER = re.compile(r"(\d\d\.\d\d \d\d:\d\d:\d\d) · ([^\n]+)")


def timestamp(value, zone):
    for fmt in ("%d %B %Y, %H:%M:%S", "%d.%m.%Y %H:%M:%S UTC%z", "%d.%m.%Y %H:%M:%S"):
        try:
            date = datetime.strptime(value, fmt)
            return int((date if date.tzinfo else date.replace(tzinfo=zone)).timestamp())
        except ValueError:
            pass
    raise ValueError("Неизвестный формат времени экспорта.")


def message_blocks(root, zone):
    """Yield anonymous sender aliases, timestamps and local HTML for one export."""
    aliases = {}
    pages = [p for p in root.glob("messages*.html") if re.fullmatch(r"messages\d*\.html", p.name)]
    for page in sorted(pages, key=lambda p: (len(p.name), p.name)):
        if page.is_symlink():
            raise ValueError("Недопустимая ссылка на страницу.")
        sender = None
        for block in re.split(r'<div class="message ', page.read_text(encoding="utf-8"))[1:]:
            if not block.startswith("default"):
                continue
            mid = int(re.search(r'id="message(\d+)"', block)[1])
            date = re.search(r'date details" title="([^"]+)"', block)[1]
            stamp = timestamp(date, zone)
            opening = block.split(">", 1)[0]
            if "joined" not in opening:
                name = re.search(r'<div class="from_name">(.*?)</div>', block, re.S)
                sender = aliases.setdefault(name[1].strip(), len(aliases)) if name else None
            if sender is None:
                raise ValueError("Нет автора сообщения.")
            yield mid, sender, stamp, block


def manifest(root, zone):
    """HTML lacks numeric sender IDs. Assign opaque aliases and send matching anchors only."""
    root = root.resolve()
    anchors, notes, paths, headers = [], [], {}, {}
    for mid, sender, stamp, block in message_blocks(root, zone):
        anchors.append((mid, sender, stamp))
        # The bot sends a separate header immediately before a restored video note.
        body = re.search(r'<div class="text">(.*?)</div>', block, re.S)
        label = HEADER.fullmatch(html.unescape(body[1]).strip().split("<br>")[0]) if body else None
        if label:
            headers[mid] = (sender, label[1], hashlib.sha256(label[2].encode()).hexdigest())
        link = re.search(r'href="((voice_messages|round_video_messages)/[^"]+)"', block)
        if not link:
            continue
        path = (root / unquote(html.unescape(link[1]))).resolve()
        if path.parent != root / link[2] or not path.is_file() or mid in paths:
            raise ValueError("Недоступный файл или повторяющийся ID.")
        paths[mid] = path
        header = headers.get(mid if link[2] == "voice_messages" else mid - 1)
        notes.append((mid, sender, stamp, FOLDERS[link[2]], header))
    files = {f for folder in FOLDERS for f in (root / folder).glob("*")
             if f.suffix.lower() in {".ogg", ".opus", ".mp4", ".m4a", ".mp3"}}
    if not notes or set(paths.values()) != files:
        raise ValueError("Не удалось сопоставить все файлы с сообщениями.")
    return {"anchors": anchors, "notes": notes}, paths


def restored(header, sender, stamp, cfg):
    if not header or header[0] != sender:
        raise ValueError("Нет служебной подписи фокуса.")
    actors = [a for a, name in zip("AB", cfg.names, strict=True)
              if hashlib.sha256(name.encode()).hexdigest() == header[2]]
    when = datetime.fromtimestamp(stamp, cfg.zone)
    if len(actors) == 1:
        for year in (when.year, when.year - 1, when.year - 2):
            try:
                local = datetime.strptime(f"{year} {header[1]}", "%Y %d.%m %H:%M:%S").replace(tzinfo=cfg.zone)
            except ValueError:
                continue
            if 0 <= (when - local).total_seconds() <= 367 * 86400:
                return actors[0], int(local.timestamp())
    raise ValueError("Не удалось подтвердить автора и время фокуса.")


def match_authors(anchors, history, focus):
    votes = defaultdict(Counter)
    matches = set()
    for mid, sender, stamp in anchors:
        if mid in history and mid not in focus and mid not in matches:
            actor, original = history[mid]
            if stamp == original:
                votes[sender][actor] += 1
                matches.add(mid)
    # Require independent exact ID + timestamp pairs for both people. Never guess from names.
    mapping = {s: next(iter(c)) for s, c in votes.items() if len(c) == 1 and sum(c.values()) >= 10}
    if sorted(mapping.values()) != ["A", "B"]:
        raise ValueError("Не удалось однозначно сверить обоих авторов с историей группы.")
    return mapping, matches


def resolve(db, cfg, data):
    if db.execute("SELECT group_id FROM instance").fetchone()[0] != cfg.chat:
        raise ValueError("Другая группа.")
    history = {mid: (actor, stamp) for mid, actor, stamp in db.execute("SELECT id,actor,stamp FROM history")}
    focus = {r[0] for r in db.execute("SELECT visible FROM focus_delivered")}
    excluded = {r[0] for r in db.execute(
        "SELECT id FROM translation_drafts UNION SELECT id FROM focus_erased UNION SELECT id FROM focus_messages"
    )}
    mapping, matches = match_authors(data["anchors"], history, focus)
    rows = {}
    for mid, sender, stamp, kind, header in data["notes"]:
        if mid in excluded or mid in rows or kind not in FOLDERS.values():
            raise ValueError("Недопустимое сообщение.")
        if mid in focus:
            actor, stamp = history[mid] if mid in history else restored(header, sender, stamp, cfg)
        else:
            actor = mapping.get(sender)
        if not actor or (mid in history and history[mid] != (actor, stamp)):
            raise ValueError("Автор или время сообщения не подтверждены.")
        rows[mid] = (actor, stamp, kind)
    print(f"Совпадений с историей {len(matches)}, записей {len(rows)}, из фокуса {len(focus & rows.keys())}.")
    return rows


def prepare(root, zone, check, out):
    if out.isatty():
        raise ValueError("Передайте поток напрямую команде load через защищённый канал.")
    data, paths = manifest(root, zone)
    print(json.dumps(data, separators=(",", ":")), file=out, flush=True)
    if check:
        return
    for mid, path in paths.items():
        audio = audio_track(path)
        print(json.dumps([mid, base64.b64encode(audio).decode("ascii")]), file=out)
    print("null", file=out)


def enqueue(memory, rows, stream):
    remaining = set(rows)
    added = 0
    for line in stream:
        item = json.loads(line)
        if item is None:
            if remaining:
                break
            print(f"Добавлено в очередь {added}, уже учтено {len(rows) - added}.")
            return
        mid, encoded = item
        remaining.remove(mid)
        actor, stamp, kind = rows[mid]
        audio = base64.b64decode(encoded, validate=True)
        if not audio:
            raise ValueError("Пустое аудио.")
        media = dict(kind=kind, identity=hashlib.sha256(audio).hexdigest(),
                     duration=len(audio) / BYTES_PER_SECOND)
        with memory.db:
            if memory.queue_speech(mid, actor, stamp, media, audio=audio):
                added += 1
            elif not memory.db.execute(
                "SELECT 1 FROM speech WHERE id=? AND actor=? AND stamp=? AND kind=?",
                (mid, actor, stamp, kind),
            ).fetchone():
                raise ValueError("Конфликт с сохранённым сообщением.")
    raise ValueError("Неполный поток. Повторите импорт.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("prepare")
    pack.add_argument("folder", type=Path)
    pack.add_argument("--zone", default="Europe/Moscow")
    pack.add_argument("--check", action="store_true")
    commands.add_parser("load").add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.folder, ZoneInfo(args.zone), args.check, sys.stdout)
        return
    cfg = Config.load(telegram=False)
    db = sqlite3.connect(cfg.path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = resolve(db, cfg, json.loads(sys.stdin.readline()))
    finally:
        db.close()
    if not args.check:
        memory = Memory(cfg.path, cfg.chat)
        try:
            enqueue(memory, rows, sys.stdin)
        finally:
            memory.db.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Even filesystem errors and invalid JSON can contain personal data.
        sys.exit(f"Импорт прерван ({type(exc).__name__}). Проверьте экспорт и сопоставление авторов.")
