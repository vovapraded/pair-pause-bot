import json
import re
import sqlite3
from datetime import datetime
from enum import IntEnum
from pathlib import Path

from . import dialogue
from .profiles import index_signals

WINDOW_SECONDS = 45 * 60
SEARCH_STOP = frozenset(
    "а в во и или к ко на по про у о об с со за от до для из мы я ты он она они вы мне нас нам мы "
    "мой моя наш наши что это то тот та как когда где куда кто какой какая какое какие сколько "
    "почему зачем чем чего чего-нибудь ли бы же там тут еще уже раз очень было были был была "
    "мысль чат чате переписке сообщения обсуждали говорили писали вспомни напомни пожалуйста".split()
)


class Moderation(IntEnum):
    MUTE = 2
    ADVICE = 1
    OFF = 0


def search_tokens(query):
    tokens = []
    for word in re.findall(r"[^\W_]+", query.casefold()):
        if word in SEARCH_STOP or (len(word) < 2 and not word.isdecimal()):
            continue
        # Prefixes catch common Russian inflections. Keep exact numbers and identifiers.
        if len(word) >= 5 and re.fullmatch(r"[а-яё]+", word):
            token = f'"{word[:max(4, len(word) - 2)]}"*'
        else:
            token = f'"{word}"'
        if token not in tokens:
            tokens.append(token)
    return tokens[:20]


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
            CREATE TABLE IF NOT EXISTS state (k TEXT PRIMARY KEY, v INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS translation_drafts (id INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS focus_messages (
                id INTEGER PRIMARY KEY, card INTEGER NOT NULL, stamp INTEGER NOT NULL, actor TEXT NOT NULL,
                thread INTEGER NOT NULL, body TEXT NOT NULL, payload TEXT NOT NULL,
                removed INTEGER DEFAULT 0, headed INTEGER DEFAULT 0, retry_at INTEGER DEFAULT 0,
                rejected INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS focus_delivered (source INTEGER PRIMARY KEY, visible INTEGER UNIQUE);
            CREATE TABLE IF NOT EXISTS focus_erased (id INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS delivered_advice (
                id INTEGER PRIMARY KEY, fingerprints TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS delivered_horoscopes (
                day INTEGER PRIMARY KEY, forecast TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pause_feedback (
                message_id INTEGER PRIMARY KEY, cue TEXT NOT NULL, vote_a INTEGER, vote_b INTEGER);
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

        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY, actor TEXT NOT NULL, stamp INTEGER NOT NULL,
                text TEXT NOT NULL, edited_at INTEGER);
            CREATE INDEX IF NOT EXISTS history_stamp ON history(stamp);
            CREATE TABLE IF NOT EXISTS personal_cues (
                id INTEGER NOT NULL, kind TEXT NOT NULL, strong INTEGER NOT NULL, PRIMARY KEY(id,kind));
            CREATE TABLE IF NOT EXISTS bge_m3 (id INTEGER PRIMARY KEY, vec BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS speech (
                id INTEGER PRIMARY KEY, actor TEXT NOT NULL, stamp INTEGER NOT NULL,
                kind TEXT NOT NULL, identity TEXT NOT NULL, file_id TEXT, audio BLOB,
                duration REAL NOT NULL, transcript TEXT, retry_at INTEGER DEFAULT 0,
                attempts INTEGER DEFAULT 0);
            CREATE INDEX IF NOT EXISTS speech_pending ON speech(retry_at) WHERE transcript IS NULL;
            CREATE VIEW IF NOT EXISTS searchable_history AS
                SELECT h.*,s.kind AS speech_kind FROM history h
                LEFT JOIN speech s ON s.id=h.id AND s.transcript!='';
            CREATE TRIGGER IF NOT EXISTS history_delete_speech AFTER DELETE ON history BEGIN
                DELETE FROM speech WHERE id=old.id;
            END;
            CREATE TRIGGER IF NOT EXISTS history_edit_indexes AFTER UPDATE OF text ON history BEGIN
                DELETE FROM personal_cues WHERE id=old.id;
                DELETE FROM bge_m3 WHERE id=old.id;
            END;
            CREATE TRIGGER IF NOT EXISTS history_delete_indexes AFTER DELETE ON history BEGIN
                DELETE FROM personal_cues WHERE id=old.id;
                DELETE FROM bge_m3 WHERE id=old.id;
                INSERT INTO history_search(history_search,rowid,text) VALUES ('delete',old.id,old.text);
            END;
            CREATE VIRTUAL TABLE IF NOT EXISTS history_search USING fts5(text, content='history', content_rowid='id');
            CREATE TRIGGER IF NOT EXISTS history_insert AFTER INSERT ON history BEGIN
                INSERT INTO history_search(rowid,text) VALUES (new.id,new.text);
            END;
            CREATE TRIGGER IF NOT EXISTS history_update AFTER UPDATE ON history BEGIN
                INSERT INTO history_search(history_search,rowid,text) VALUES ('delete',old.id,old.text);
                INSERT INTO history_search(rowid,text) VALUES (new.id,new.text);
            END;
        """)
        if not self.state("history_initialized"):
            with self.db:
                self.db.execute("""INSERT OR IGNORE INTO history(id,actor,stamp,text,edited_at)
                                  SELECT id,actor,stamp,text,edited_at FROM recent""")
                self.db.execute("INSERT OR REPLACE INTO state VALUES ('history_initialized',1)")
        if not self.state("personal_cues_v1"):
            with self.db:
                index_signals(self.db, self.db.execute("SELECT id,text FROM history WHERE text!=''"))
                self.db.execute("INSERT OR REPLACE INTO state VALUES ('personal_cues_v1',1)")
        dialogue.initialize(self.db)

    def state(self, name, default=0):
        row = self.db.execute("SELECT v FROM state WHERE k=?", (name,)).fetchone()
        return row[0] if row else default

    def is_draft(self, mid):
        return self.db.execute("SELECT 1 FROM translation_drafts WHERE id=?", (mid,)).fetchone() is not None

    def take_draft(self, mid, actor):
        with self.db:
            added = self.db.execute("INSERT OR IGNORE INTO translation_drafts VALUES (?)", (mid,)).rowcount
            if added:
                self.db.execute("DELETE FROM state WHERE k=?", (f"translate_until_{actor}",))
            return bool(added)

    def state_set(self, name, value):
        self.set_states(**{name: value})

    def set_states(self, **values):
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO state VALUES (?,?)", values.items())

    @property
    def moderation(self):
        return Moderation(self.state("moderation", Moderation.MUTE))

    def set_moderation(self, mode, command_id=None):
        if command_id is not None and command_id <= self.state("automute_command"):
            return
        with self.db:
            if command_id is not None:
                self.db.execute("INSERT OR REPLACE INTO state VALUES ('automute_command',?)", (command_id,))
            if mode == self.moderation:
                return
            self.db.execute("INSERT OR REPLACE INTO state VALUES ('moderation',?)", (mode,))
            self.db.execute(
                """INSERT INTO state VALUES ('moderation_revision',1)
                   ON CONFLICT(k) DO UPDATE SET v=v+1"""
            )
            if mode == Moderation.OFF:
                # Invalidate queued checks and advice without touching the permanent history.
                self.db.execute("DELETE FROM recent")

    def prune(self, now):
        with self.db:
            self.db.execute(
                "DELETE FROM recent WHERE COALESCE(edited_at,stamp) < ?", (now - WINDOW_SECONDS,)
            )

    def _write_history(self, rows, *, importing=False):
        # Live edits can share a timestamp. An export only supersedes a strictly older version.
        condition = ">" if importing else ">="
        rows = list(rows)
        # Caption edits (including clearing a caption) must retain the spoken part.
        for i, row in enumerate(rows):
            if row["edited_at"] is not None:
                speech = self.db.execute(
                    "SELECT transcript FROM speech WHERE id=? AND actor=? AND transcript!=''",
                    (row["id"], row["actor"]),
                ).fetchone()
                if speech:
                    rows[i] = {**row, "text": self.with_speech(row["text"], speech[0])}
        changed = self.db.executemany(
            f"""INSERT INTO history(id,actor,stamp,text,edited_at) SELECT :id,:actor,:stamp,:text,:edited_at
                WHERE NOT EXISTS (SELECT 1 FROM translation_drafts WHERE id=:id)
                ON CONFLICT(id) DO UPDATE SET text=excluded.text, edited_at=excluded.edited_at
                WHERE history.actor=excluded.actor AND (history.text!=excluded.text OR history.edited_at IS NOT excluded.edited_at)
                  AND ((excluded.edited_at IS NOT NULL AND (excluded.edited_at {condition} history.edited_at
                        OR (history.edited_at IS NULL AND excluded.edited_at>=history.stamp)))
                    OR (excluded.edited_at IS NULL AND history.edited_at IS NULL AND length(history.text)=1600
                        AND substr(excluded.text,1,1600)=history.text))""",
            rows,
        ).rowcount
        if changed:
            index_signals(self.db, rows)
            dialogue.refresh(self.db, {row["id"] for row in rows})
        return changed

    def import_history(self, rows):
        rows = list(rows)
        with self.db:
            # An old export can still contain the original IDs, even after a queue was cleared.
            self.db.execute("BEGIN IMMEDIATE")
            hidden = {r[0] for r in self.db.execute("""
                SELECT id FROM focus_erased UNION ALL SELECT id FROM focus_messages
                UNION ALL SELECT source FROM focus_delivered UNION ALL SELECT id FROM translation_drafts
            """)}
            rows = [r for r in rows if r["id"] not in hidden]
            for row in rows:
                if row.get("reply_to") not in hidden:
                    dialogue.record_reply(self.db, row["id"], row.get("reply_to"))
            return self._write_history(rows, importing=True)

    @staticmethod
    def with_speech(caption, transcript):
        return "\n".join(filter(None, (caption, transcript)))

    def queue_speech(self, mid, actor, stamp, media, *, audio=None, edited_at=None):
        """Caller owns the transaction. A repeated export never replaces live work."""
        current = self.db.execute("SELECT actor,stamp,edited_at FROM history WHERE id=?", (mid,)).fetchone()
        if current and (current["actor"] != actor or current["stamp"] != stamp
                        or (audio is None and (current["edited_at"] or 0) > (edited_at or 0))):
            return False
        if self.is_draft(mid):
            return False
        if edited_at is not None:
            self.db.execute("DELETE FROM speech WHERE id=? AND identity!=?", (mid, media["identity"]))
        return bool(self.db.execute(
            """INSERT OR IGNORE INTO speech(id,actor,stamp,kind,identity,file_id,audio,duration)
               VALUES (?,?,?,?,?,?,?,?)""",
            (mid, actor, stamp, media["kind"], media["identity"], media.get("file_id"),
             audio, media["duration"]),
        ).rowcount)

    def finish_speech(self, job, transcript):
        # Keep a single searchable message and never feed ASR into the moderation window.
        with self.db:
            changed = self.db.execute(
                """UPDATE speech SET transcript=?,audio=NULL,file_id=NULL,attempts=0,retry_at=0
                   WHERE id=? AND identity=? AND transcript IS NULL""",
                (transcript, job["id"], job["identity"]),
            ).rowcount
            if not changed or not transcript:
                return
            row = self.db.execute("SELECT * FROM history WHERE id=?", (job["id"],)).fetchone()
            if not row:
                self._write_history([dict(id=job["id"], actor=job["actor"], stamp=job["stamp"],
                                          text=transcript, edited_at=None)])
            elif row["actor"] == job["actor"] and row["stamp"] == job["stamp"]:
                text = self.with_speech(row["text"], transcript)
                self.db.execute("UPDATE history SET text=? WHERE id=?", (text, job["id"]))
                index_signals(self.db, [{"id": job["id"], "text": text}])
                dialogue.refresh(self.db, {job["id"]})

    def finish_focus_message(self, source, visible, shift=0):
        """Publish the original words under the visible Telegram ID, outside moderation."""
        with self.db:
            row = self.db.execute(
                "SELECT actor,stamp,body,card,payload FROM focus_messages WHERE id=?", (source,)
            ).fetchone()
            media = json.loads(row["payload"]).get("speech")
            reply = self.db.execute("SELECT parent FROM focus_replies WHERE source=?", (source,)).fetchone()
            if reply and (media or row["body"]):
                dialogue.record_reply(self.db, visible, reply[0])
            if media:
                self.queue_speech(visible, row["actor"], row["stamp"], media)
            if row["body"]:
                self._write_history([
                    dict(id=visible, actor=row["actor"], stamp=row["stamp"], text=row["body"], edited_at=None)
                ])
            if source != visible:
                self.db.execute("INSERT INTO focus_delivered VALUES (?,?)", (source, visible))
                # Move queued replies and UTF-16 quote positions in the same commit as the parent.
                self.db.execute(
                    "UPDATE focus_replies SET parent=?,position=position+? WHERE parent=?",
                    (visible, shift, source),
                )
            else:
                self.db.execute("UPDATE focus_cards SET dirty=1 WHERE id=? AND closed=0", (row["card"],))
            self.db.execute("DELETE FROM focus_replies WHERE source=?", (source,))
            self.db.execute("DELETE FROM focus_messages WHERE id=?", (source,))

    def exclude_message(self, mid, actor, stamp, changed, *, keep_speech=False):
        with self.db:
            if not keep_speech:
                self.db.execute(
                    """DELETE FROM speech WHERE id=? AND actor=?
                       AND NOT EXISTS (SELECT 1 FROM history WHERE id=? AND edited_at>?)""",
                    (mid, actor, mid, changed),
                )
            self._write_history([dict(id=mid, actor=actor, stamp=stamp, text="", edited_at=changed)])
            self.db.execute(
                "DELETE FROM recent WHERE id=? AND actor=? AND COALESCE(edited_at,stamp)<=?",
                (mid, actor, changed),
            )

    def history_rows(self, start, end):
        return [
            dict(row)
            for row in self.db.execute(
                "SELECT * FROM searchable_history WHERE stamp>=? AND stamp<? AND text!='' ORDER BY stamp,id",
                (start, end),
            )
        ]

    def history_count(self, start, end):
        return self.db.execute(
            "SELECT COUNT(*) FROM history WHERE stamp>=? AND stamp<? AND text!=''", (start, end)
        ).fetchone()[0]

    def history_hits(self, start, end, query, *, actor=None):
        tokens = search_tokens(query)
        if not tokens:
            return []
        return [
            row[0] for row in self.db.execute(
                """SELECT h.id FROM history_search JOIN history h ON h.id=history_search.rowid
                   WHERE history_search MATCH ? AND h.stamp>=? AND h.stamp<?
                     AND (? IS NULL OR h.actor=?)
                   ORDER BY rank,h.stamp DESC,h.id DESC LIMIT 48""",
                (" OR ".join(tokens), start, end, actor, actor),
            )
        ]

    def history_context(self, mid, start, end, radius=6, *, window_seconds=WINDOW_SECONDS):
        anchor = self.db.execute(
            "SELECT * FROM searchable_history WHERE id=? AND stamp>=? AND stamp<? AND text!=''", (mid, start, end)
        ).fetchone()
        if not anchor:
            return []
        stamp = anchor["stamp"]
        if window_seconds is not None:
            start = max(start, stamp - window_seconds)
            end = min(end, stamp + window_seconds + 1)
        groups = []
        for op, order in (("<", "DESC"), (">", "ASC")):
            rows = self.db.execute(
                f"""SELECT * FROM searchable_history WHERE (id >> 32)=? AND (stamp,id){op}(?,?)
                    AND stamp>=? AND stamp<? AND text!=''
                    ORDER BY stamp {order},id {order} LIMIT ?""",
                (dialogue.source_id(mid), stamp, mid, start, end, radius),
            )
            groups.append([dict(row) for row in rows])
        return [*reversed(groups[0]), dict(anchor), *groups[1]]

    def history_sample(self, start, end, count, windows=16):
        positions = [1 + (count - 1) * i // (windows - 1) for i in range(windows)]
        anchors = self.db.execute(
            f"""SELECT id FROM (SELECT id, row_number() OVER (ORDER BY stamp,id) AS pos FROM history
                WHERE stamp>=? AND stamp<? AND text!='') WHERE pos IN ({','.join('?' for _ in positions)})""",
            (start, end, *positions),
        )
        return {r["id"]: r for (mid,) in anchors for r in self.history_context(mid, start, end, radius=4)}

    def history_counts_by_actor(self, start, end):
        return dict(self.db.execute(
            "SELECT actor,count(*) FROM history WHERE stamp>=? AND stamp<? AND text!='' GROUP BY actor",
            (start, end),
        ))

    def add_message(self, mid, actor, stamp, body, now, *, edited_at=None, reply_to=None):
        with self.db:
            dialogue.record_reply(self.db, mid, reply_to)
            self._write_history([dict(id=mid, actor=actor, stamp=stamp, text=body, edited_at=edited_at)])
        self.prune(now)
        if (edited_at or stamp) < now - WINDOW_SECONDS:
            return False
        with self.db:
            if edited_at is None:
                if mid <= self.state("last_live"):
                    return False
                self.db.execute("INSERT OR REPLACE INTO state VALUES ('last_live',?)", (mid,))
            if self.moderation == Moderation.OFF:
                return False
            if edited_at is None:
                result = self.db.execute(
                    "INSERT OR IGNORE INTO recent(id,actor,stamp,text) VALUES (?,?,?,?)",
                    (mid, actor, stamp, body),
                )
            else:
                result = self.db.execute(
                    """INSERT INTO recent(id,actor,stamp,text,edited_at) VALUES (?,?,?,?,?)
                       ON CONFLICT(id) DO UPDATE SET text=excluded.text, edited_at=excluded.edited_at
                       WHERE recent.actor=excluded.actor AND recent.text!=excluded.text
                         AND COALESCE(recent.edited_at,recent.stamp)<=excluded.edited_at""",
                    (mid, actor, stamp, body, edited_at),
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

    def previous_advice(self):
        return {
            key
            for row in self.db.execute("SELECT fingerprints FROM delivered_advice")
            for key in json.loads(row[0])
        }

    def previous_horoscopes(self):
        rows = self.db.execute("SELECT forecast FROM delivered_horoscopes ORDER BY day DESC")
        return [row[0] for row in rows]

    def remember_horoscope(self, day, forecast):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO delivered_horoscopes VALUES (?,?)", (day.toordinal(), forecast)
            )
            self.db.execute("""DELETE FROM delivered_horoscopes WHERE day NOT IN
                            (SELECT day FROM delivered_horoscopes ORDER BY day DESC LIMIT 60)""")

    def forget_horoscope(self, day):
        with self.db:
            self.db.execute("DELETE FROM delivered_horoscopes WHERE day=?", (day.toordinal(),))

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
            **({"archive": source} if (source := dialogue.source_id(m["id"])) else {}),
            **({"speech_kind": m["speech_kind"]} if m.get("speech_kind") else {}),
            **(
                {"edited_at": datetime.fromtimestamp(m["edited_at"], zone).isoformat(timespec="minutes")}
                if m.get("edited_at")
                else {}
            ),
        }
        for m in messages
    ]
