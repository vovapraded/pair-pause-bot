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
            CREATE TABLE IF NOT EXISTS journal_notes (
                id INTEGER PRIMARY KEY, source TEXT NOT NULL UNIQUE, kind TEXT NOT NULL,
                recorded TEXT NOT NULL, actor TEXT NOT NULL, due TEXT, body TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS state (k TEXT PRIMARY KEY, v INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS delivered_advice (
                id INTEGER PRIMARY KEY, fingerprints TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pause_feedback (
                message_id INTEGER PRIMARY KEY, cue TEXT NOT NULL, vote_a INTEGER, vote_b INTEGER);
            CREATE TABLE IF NOT EXISTS memory_questions (
                actor TEXT PRIMARY KEY, message_id INTEGER, expires INTEGER, conversation TEXT);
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
        self.set_states(**{name: value})

    def set_states(self, **values):
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO state VALUES (?,?)", values.items())

    def prune(self, now):
        with self.db:
            self.db.execute("DELETE FROM memory_questions WHERE expires<?", (now,))
            self.db.execute(
                "DELETE FROM recent WHERE COALESCE(edited_at,stamp) < ?", (now - WINDOW_SECONDS,)
            )

    def question(self, actor, message_id, current):
        row = self.db.execute(
            "SELECT conversation FROM memory_questions WHERE actor=? AND message_id=? AND expires>=?",
            (actor, message_id, current),
        ).fetchone()
        return json.loads(row[0]) if row else []

    def set_question(self, actor, message_id, current, conversation):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO memory_questions VALUES (?,?,?,?)",
                (actor, message_id, current + 1800, json.dumps(conversation, ensure_ascii=False)),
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

    def is_current(self, row):
        return (
            self.db.execute(
                "SELECT 1 FROM recent WHERE id=? AND edited_at IS ? AND text=?",
                (row["id"], row.get("edited_at"), row["text"]),
            ).fetchone()
            is not None
        )

    def remove_recent(self, mid, actor):
        with self.db:
            self.db.execute("DELETE FROM recent WHERE id=? AND actor=?", (mid, actor))

    def previous_advice(self):
        return {
            key
            for row in self.db.execute("SELECT fingerprints FROM delivered_advice")
            for key in json.loads(row[0])
        }

    def record_pause(self, message_id, cue):
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO pause_feedback(message_id,cue) VALUES (?,?)", (message_id, cue)
            )
            self.db.execute("""DELETE FROM pause_feedback WHERE message_id NOT IN
                            (SELECT message_id FROM pause_feedback ORDER BY message_id DESC LIMIT 100)""")

    def vote(self, message_id, actor, helpful):
        column = {"A": "vote_a", "B": "vote_b"}[actor]
        with self.db:
            return (
                self.db.execute(
                    f"UPDATE pause_feedback SET {column}=? WHERE message_id=?", (int(helpful), message_id)
                ).rowcount
                == 1
            )

    def feedback_examples(self, text):
        rows = self.db.execute("""SELECT cue,vote_a,vote_b FROM pause_feedback
             WHERE vote_a IS NOT NULL OR vote_b IS NOT NULL ORDER BY message_id DESC""").fetchall()
        terms = words(text)
        ranked = sorted(rows, key=lambda row: len(terms & words(row["cue"])), reverse=True)
        return [
            {
                "excerpt": r["cue"],
                "appropriate": (r["vote_a"], r["vote_b"]).count(1),
                "unnecessary": (r["vote_a"], r["vote_b"]).count(0),
            }
            for r in ranked[:4]
        ]

    def remember_advice(self, keys):
        with self.db:
            self.db.execute("INSERT INTO delivered_advice(fingerprints) VALUES (?)", (json.dumps(keys),))
            self.db.execute(
                "DELETE FROM delivered_advice WHERE id NOT IN (SELECT id FROM delivered_advice ORDER BY id DESC LIMIT 4)"
            )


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
