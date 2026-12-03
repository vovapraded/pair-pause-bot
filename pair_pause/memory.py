import hashlib
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

WINDOW_SECONDS = 45 * 60


def words(text):
    return {w[:5] for w in re.findall(r"[^\W\d_]{3,}", text.casefold())}


class Memory:
    """One configured Telegram group per database."""

    def __init__(self, path: Path, group: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=15)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS instance (group_id INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS recent (
                id INTEGER PRIMARY KEY, actor TEXT NOT NULL, stamp INTEGER NOT NULL, text TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS agreements (
                id INTEGER PRIMARY KEY, text TEXT NOT NULL, day TEXT, recorded TEXT NOT NULL,
                proof TEXT UNIQUE, fingerprint TEXT NOT NULL UNIQUE, removed INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS state (k TEXT PRIMARY KEY, v INTEGER NOT NULL);
        """)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute(
                "INSERT INTO instance SELECT ? WHERE NOT EXISTS (SELECT 1 FROM instance)", (group,)
            )
            configured_group = self.db.execute("SELECT group_id FROM instance").fetchone()[0]
        if configured_group != group:
            self.db.close()
            raise ValueError("Эта база принадлежит другой группе.")

    def state(self, name):
        row = self.db.execute("SELECT v FROM state WHERE k=?", (name,)).fetchone()
        return row[0] if row else 0

    def state_set(self, name, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO state VALUES (?,?)", (name, value))

    def prune(self, now):
        with self.db:
            self.db.execute("DELETE FROM recent WHERE stamp < ?", (now - WINDOW_SECONDS,))

    def add_message(self, mid, actor, stamp, body, now):
        self.prune(now)
        if stamp < now - WINDOW_SECONDS or mid <= self.state("last_live"):
            return False
        with self.db:
            self.db.execute("INSERT INTO recent VALUES (?,?,?,?)", (mid, actor, stamp, body[:1600]))
            self.db.execute("INSERT OR REPLACE INTO state VALUES ('last_live',?)", (mid,))
            self.db.execute(
                "DELETE FROM recent WHERE id NOT IN (SELECT id FROM recent ORDER BY id DESC LIMIT 16)"
            )
        return True

    def window(self):
        return [dict(row) for row in self.db.execute("SELECT * FROM recent ORDER BY id")]

    def remember(self, text, day, recorded, evidence):
        normalized = " ".join(text.casefold().split())
        fingerprint = hashlib.sha256(json.dumps([day, normalized], ensure_ascii=False).encode()).hexdigest()
        with self.db:
            added = self.db.execute(
                "INSERT OR IGNORE INTO agreements(text,day,recorded,proof,fingerprint) VALUES (?,?,?,?,?)",
                (text, day, recorded, evidence, fingerprint),
            )
        return added.rowcount == 1

    def list(self, query="", day=None, limit=10, *, active_on=None, offset=0):
        conditions, params = ["removed=0"], []
        if day:
            conditions.append("day=?")
            params.append(day)
        elif active_on:
            conditions.append("(day IS NULL OR day=?)")
            params.append(active_on)
        sql = "SELECT id,text,day,recorded FROM agreements WHERE " + " AND ".join(conditions)
        rows = [dict(row) for row in self.db.execute(sql + " ORDER BY recorded DESC,id DESC", params)]
        if query:
            wanted = words(query)
            ranked = [(len(wanted & words(row["text"])), row) for row in rows]
            ranked.sort(key=lambda hit: hit[0], reverse=True)
            rows = [row for score, row in ranked if score]
        return rows[offset : offset + limit]

    def forget(self, number):
        with self.db:
            result = self.db.execute(
                "UPDATE agreements SET removed=1,text='',fingerprint='removed:' || id WHERE id=? AND removed=0",
                (number,),
            )
        return bool(result.rowcount)

    def applicable(self, messages, today):
        query = " ".join(m["text"] for m in messages[-4:])
        ranked = self.list(query, active_on=today, limit=4)
        dated = self.list(day=today, limit=3)
        recent = self.list(active_on=today, limit=3)
        return list({m["id"]: m["text"] for m in dated + ranked + recent}.values())[:6]


def ai_rows(messages, zone, *, length=550):
    return [
        {
            "id": m["id"],
            "actor": m["actor"],
            "time": datetime.fromtimestamp(m["stamp"], zone).isoformat(timespec="minutes"),
            "text": m["text"][:length],
        }
        for m in messages
    ]
