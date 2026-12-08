from datetime import date
from enum import IntEnum

KITTEN_BASE = "https://raw.githubusercontent.com/vovapraded/kitten-call-bot/fb13e38b416daf2f808dcd83baf13b2cf2d6c771/assets/kittens/"
STARTER_PHOTOS = (
    "20f9e8b433f3cf5c574dc55ec804e73d.jpg",
    "76224b6d1555eb8709cafb55dc4594c6.jpg",
    "7e00f8a0d0eaae05aabc748efd9d6373.jpg",
    "8b1cfe0e7a87f7c9416ffb8755e9b314.jpg",
    "IMG_7456.JPG",
    "IMG_7457.JPG",
    "IMG_7458.JPG",
    "IMG_7459.JPG",
    "IMG_7460.JPG",
    "blanket.jpg",
    "maxresdefault.jpg",
    "newborn.jpg",
    "shelter.jpg",
    "sleeping.jpg",
)


class DayStatus(IntEnum):
    PEACEFUL = 0
    QUARREL = 1
    LOW_CONTACT = 2


class DiaryStore:
    def __init__(self, memory):
        self.db = memory.db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS diary_note_prompts (
                message_id INTEGER PRIMARY KEY, day TEXT NOT NULL, revision INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS diary_photos (
                id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL UNIQUE,
                label TEXT NOT NULL, file_id TEXT);
        """)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in self.db.execute("PRAGMA table_info(diary_days)")}
            if "quarrel" in columns:
                self.db.execute("ALTER TABLE diary_days RENAME TO diary_days_binary")
            self.db.execute("""CREATE TABLE IF NOT EXISTS diary_days (
                day TEXT PRIMARY KEY, status INTEGER NOT NULL CHECK(status IN (0, 1, 2)),
                note TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 1)""")
            if "quarrel" in columns:
                self.db.execute("""INSERT INTO diary_days(day,status,note,revision)
                                   SELECT day,quarrel,note,revision FROM diary_days_binary""")
                self.db.execute("DROP TABLE diary_days_binary")
            initialized = self.db.execute(
                "INSERT OR IGNORE INTO state VALUES ('diary_photos_initialized', 1)"
            ).rowcount
            if initialized:
                self.db.executemany(
                    "INSERT INTO diary_photos (source,label) VALUES (?,?)",
                    [(KITTEN_BASE + name, name) for name in STARTER_PHOTOS],
                )

    def entry(self, day):
        return self.db.execute("SELECT * FROM diary_days WHERE day=?", (day.isoformat(),)).fetchone()

    def save(self, day, status, note, revision):
        # Both partners may be looking at the same old card or note prompt.
        with self.db:
            if revision == 0:
                return self.db.execute(
                    "INSERT OR IGNORE INTO diary_days(day,status,note) VALUES (?,?,?)",
                    (day.isoformat(), status, note or ""),
                ).rowcount
            return self.db.execute(
                """UPDATE diary_days SET status=?,note=coalesce(?,note),revision=revision+1
                   WHERE day=? AND revision=?""",
                (status, note, day.isoformat(), revision),
            ).rowcount

    def import_days(self, rows):
        with self.db:
            return self.db.executemany(
                "INSERT INTO diary_days(day,status,note) VALUES (?,?,?) ON CONFLICT(day) DO NOTHING",
                rows,
            ).rowcount

    def remember_prompt(self, message_id, day, revision):
        with self.db:
            self.db.execute(
                "INSERT INTO diary_note_prompts VALUES (?,?,?)", (message_id, day.isoformat(), revision)
            )

    def prompt(self, message_id):
        return self.db.execute(
            "SELECT day,revision FROM diary_note_prompts WHERE message_id=?", (message_id,)
        ).fetchone()

    def first_day(self, today):
        value = self.db.execute(
            "SELECT MIN(day) FROM diary_days WHERE day<=?", (today.isoformat(),)
        ).fetchone()[0]
        return date.fromisoformat(value) if value else today

    def statuses(self, start, end):
        return {
            date.fromisoformat(day): status
            for day, status in self.db.execute(
                "SELECT day,status FROM diary_days WHERE day BETWEEN ? AND ?",
                (start.isoformat(), end.isoformat()),
            )
        }

    def photos(self, offset, limit):
        return self.db.execute(
            "SELECT * FROM diary_photos ORDER BY id LIMIT ? OFFSET ?", (limit, offset)
        ).fetchall()

    def photo(self, photo_id):
        return self.db.execute("SELECT * FROM diary_photos WHERE id=?", (photo_id,)).fetchone()

    def random_photo(self):
        return self.db.execute("SELECT * FROM diary_photos ORDER BY random() LIMIT 1").fetchone()

    def add_photo(self, photo):
        with self.db:
            self.db.execute(
                """INSERT INTO diary_photos(source,label,file_id) VALUES (?, 'Фото из группы', ?)
                   ON CONFLICT(source) DO UPDATE SET file_id=excluded.file_id""",
                (photo.file_unique_id, photo.file_id),
            )
            return self.db.execute(
                "SELECT id FROM diary_photos WHERE source=?", (photo.file_unique_id,)
            ).fetchone()[0]

    def cache_photo(self, photo_id, file_id):
        with self.db:
            self.db.execute("UPDATE diary_photos SET file_id=? WHERE id=?", (file_id, photo_id))

    def remove_photo(self, photo_id):
        with self.db:
            return self.db.execute("DELETE FROM diary_photos WHERE id=?", (photo_id,)).rowcount
