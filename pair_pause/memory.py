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
        self.path = path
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
            CREATE TABLE IF NOT EXISTS delivered_advice (
                id INTEGER PRIMARY KEY, fingerprints TEXT NOT NULL);
        """)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if "edited_at" not in {r["name"] for r in self.db.execute("PRAGMA table_info(recent)")}:
                self.db.execute("ALTER TABLE recent ADD COLUMN edited_at INTEGER")
            # Older versions included an additional five minutes after the mute.
            self.db.execute(
                """INSERT INTO state(k,v) SELECT 'pause_until', MAX(0,v-300) FROM state WHERE k='next_pause'
                   ON CONFLICT(k) DO UPDATE SET v=MAX(state.v,excluded.v)"""
            )
            self.db.execute("DELETE FROM state WHERE k='next_pause'")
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
            self.db.execute(
                "DELETE FROM recent WHERE COALESCE(edited_at,stamp) < ?", (now - WINDOW_SECONDS,)
            )

    def add_message(self, mid, actor, stamp, body, now, *, edited_at=None):
        self.prune(now)
        if (edited_at or stamp) < now - WINDOW_SECONDS:
            return False
        with self.db:
            if edited_at is None:
                if mid <= self.state("last_live"):
                    return False
                self.db.execute("INSERT OR REPLACE INTO state VALUES ('last_live',?)", (mid,))
                result = self.db.execute(
                    "INSERT OR IGNORE INTO recent(id,actor,stamp,text) VALUES (?,?,?,?)",
                    (mid, actor, stamp, body[:1600]),
                )
            else:
                result = self.db.execute(
                    """INSERT INTO recent(id,actor,stamp,text,edited_at) VALUES (?,?,?,?,?)
                       ON CONFLICT(id) DO UPDATE SET text=excluded.text, edited_at=excluded.edited_at
                       WHERE recent.actor=excluded.actor AND recent.text!=excluded.text
                         AND COALESCE(recent.edited_at,recent.stamp)<=excluded.edited_at""",
                    (mid, actor, stamp, body[:1600], edited_at),
                )
            self.db.execute(
                """DELETE FROM recent WHERE id NOT IN
                   (SELECT id FROM recent ORDER BY COALESCE(edited_at,stamp) DESC,id DESC LIMIT 16)"""
            )
        return result.rowcount == 1

    def window(self):
        return [
            dict(row)
            for row in self.db.execute("SELECT * FROM recent ORDER BY COALESCE(edited_at,stamp),id")
        ]

    def remove_recent(self, mid, actor):
        with self.db:
            self.db.execute("DELETE FROM recent WHERE id=? AND actor=?", (mid, actor))

    def previous_advice(self):
        return {
            key
            for row in self.db.execute("SELECT fingerprints FROM delivered_advice")
            for key in json.loads(row[0])
        }

    def remember_advice(self, keys):
        with self.db:
            self.db.execute("INSERT INTO delivered_advice(fingerprints) VALUES (?)", (json.dumps(keys),))
            self.db.execute(
                "DELETE FROM delivered_advice WHERE id NOT IN (SELECT id FROM delivered_advice ORDER BY id DESC LIMIT 4)"
            )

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
            **(
                {"edited_at": datetime.fromtimestamp(m["edited_at"], zone).isoformat(timespec="minutes")}
                if m.get("edited_at")
                else {}
            ),
        }
        for m in messages
    ]
