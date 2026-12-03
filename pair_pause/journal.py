"""One private journal, shared by the live bot and history imports."""

import asyncio
import hashlib
import os
import re
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

from .memory import words

TITLE = "# Память разговора\n\n"
KINDS = {
    "moment": "Важный момент",
    "helped": "Что помогло",
    "manual": "Добавлено вручную",
    "agreement": "Договорённость",
}
OLD_LINE = re.compile(r"^- (\d{4}-\d\d-\d\d) · (.*?) · (.*?) · #(\d+) — (.+)$")
IGNORE = words("соглашение договоренность запись заметка память про удалить убери")
QUALIFIERS = re.compile(r"\b(?:не|ни|если|кроме|только|до|после|без|\d+)\b", re.I)


class Journal:
    def __init__(self, memory):
        self.db = memory.db
        self.path = memory.path.with_name("memory.md")
        self.compacting = asyncio.Lock()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not memory.state("unified_journal"):
                self._migrate()
                self.db.execute("INSERT INTO state VALUES ('unified_journal',1)")
                self._dirty()
        self._sync()

    def _migrate(self):
        labels = {v: k for k, v in KINDS.items()}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip() or line.startswith("#"):
                    continue
                m = OLD_LINE.fullmatch(line)
                if m and m[2] in labels:
                    day, label, actor, mid, body = m.groups()
                    kind = labels[label]
                    self._insert(f"{kind}:{mid}", kind, day, actor, None, body)
                else:
                    key = "line:" + hashlib.sha256(line.encode()).hexdigest()
                    self._insert(key, "manual", "", "—", None, line)
        legacy = self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='agreements'")
        if legacy.fetchone():
            for row in self.db.execute("SELECT * FROM agreements ORDER BY id"):
                self._insert(
                    row["proof"] or f"legacy:{row['id']}",
                    "agreement",
                    row["recorded"][:10],
                    "Оба",
                    row["day"],
                    "" if row["removed"] else row["text"],
                )
            self.db.execute("DROP TABLE agreements")

    def _insert(self, source, kind, day, actor, due, body):
        return self.db.execute(
            "INSERT OR IGNORE INTO journal_notes(source,kind,recorded,actor,due,body) VALUES (?,?,?,?,?,?)",
            (source, kind, day, actor, due, body),
        ).rowcount

    def _dirty(self):
        self.db.execute("INSERT OR REPLACE INTO state VALUES ('journal_dirty',1)")

    def entries(self):
        return [
            dict(r)
            for r in self.db.execute("SELECT * FROM journal_notes WHERE body!='' ORDER BY recorded,id")
        ]

    def _sync(self):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            dirty = self.db.execute("SELECT v FROM state WHERE k='journal_dirty'").fetchone()
            if self.path.exists() and not (dirty and dirty[0]):
                return
            lines = []
            for r in self.entries():
                due = f" · на {r['due']}" if r["due"] else ""
                lines.append(
                    f"- {r['recorded']} · {KINDS[r['kind']]} · {r['actor']}{due} · #{r['id']} — {r['body']}\n"
                )
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.path.parent, delete=False
                ) as f:
                    temporary = Path(f.name)
                    f.write(TITLE)
                    f.writelines(lines)
                    f.flush()
                    os.fsync(f.fileno())
                temporary.replace(self.path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            self.db.execute("INSERT OR REPLACE INTO state VALUES ('journal_dirty',0)")

    def record(self, notes):
        with self.db:
            count = sum(
                self._insert(f"{kind}:{msg['id']}", kind, msg["time"][:10], msg["actor"], None, body)
                for kind, msg, body in notes
            )
            if count:
                self._dirty()
        self._sync()
        return count

    def agreements(self, items, messages, zone):
        stamps = {m["id"]: m["stamp"] for m in messages}
        ordinals = {}
        count = 0
        with self.db:
            for body, due, ids in items:
                source = f"auto:{ids[0]}:{ids[1]}:{due}"
                ordinal = ordinals.get(source, 0)
                ordinals[source] = ordinal + 1
                recorded = datetime.fromtimestamp(max(stamps[i] for i in ids), zone).date().isoformat()
                count += self._insert(f"{source}:{ordinal}", "agreement", recorded, "Оба", due, body)
            if count:
                self._dirty()
        self._sync()
        return count

    def candidates(self, request):
        terms = words(request.casefold().replace("ё", "е")) - IGNORE
        entries = reversed(self.entries())
        return sorted(
            entries, key=lambda r: len(terms & words(r["body"].casefold().replace("ё", "е"))), reverse=True
        )[:24]

    def remove(self, rows):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not rows or any(
                not self.db.execute(
                    "SELECT 1 FROM journal_notes WHERE id=? AND body=? AND body!=''", (r["id"], r["body"])
                ).fetchone()
                for r in rows
            ):
                return "Запись изменилась или уже удалена. Проверь /memory."
            self.db.executemany("UPDATE journal_notes SET body='' WHERE id=?", [(r["id"],) for r in rows])
            self._dirty()
        self._sync()
        return "Удалила из памяти: " + ", ".join(f"#{r['id']}" for r in rows) + "."

    async def compact(self, ai, today):
        async with self.compacting:
            changed = 0
            seen = set()
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                for r in reversed(self.entries()):
                    key = (r["kind"], r["actor"], r["due"], " ".join(r["body"].casefold().split()))
                    if (r["due"] and r["due"] < today) or key in seen:
                        self.db.execute("UPDATE journal_notes SET body='' WHERE id=?", (r["id"],))
                        changed += 1
                    seen.add(key)
                if changed:
                    self._dirty()
            self._sync()
            rows = self.entries()
            cutoff = (date.fromisoformat(today) - timedelta(days=7)).isoformat()
            for start in range(0, len(rows), 16):
                batch = rows[start : start + 16]
                if len(batch) < 2 and not any(r["kind"] == "moment" or len(r["body"]) > 80 for r in batch):
                    continue
                change = await ai.tidy(batch)
                changed += self._apply(change, batch, cutoff)
            return changed

    def _apply(self, plan, batch, cutoff):
        by_id = {r["id"]: r for r in batch}
        changes = {}
        protected = set()
        for relation in ("duplicates", "obsolete"):
            pairs = plan.get(relation)
            for item in pairs if isinstance(pairs, list) else ():
                if not isinstance(item, dict) or any(
                    type(item.get(k)) is not int for k in ("remove", "keep")
                ):
                    continue
                r, keep = by_id.get(item["remove"]), by_id.get(item["keep"])
                if not r or not keep or r["id"] == keep["id"]:
                    continue
                if any(r[k] != keep[k] for k in ("actor", "kind", "due")):
                    continue
                if relation == "obsolete" and (keep["recorded"], keep["id"]) <= (r["recorded"], r["id"]):
                    continue
                changes[r["id"]] = ""
                protected.add(keep["id"])
        for item in plan.get("shorten", []) if isinstance(plan.get("shorten"), list) else ():
            if not isinstance(item, dict) or type(item.get("id")) is not int:
                continue
            r = by_id.get(item["id"])
            snippet = item.get("text")
            if (
                r
                and r["id"] not in changes
                and isinstance(snippet, str)
                and 20 <= len(snippet) < len(r["body"]) - 15
            ):
                original = r["body"]
                if snippet in original and QUALIFIERS.findall(original.lower()) == QUALIFIERS.findall(
                    snippet.lower()
                ):
                    changes[r["id"]] = snippet
        for key in plan.get("trivial", []) if isinstance(plan.get("trivial"), list) else []:
            r = by_id.get(key) if type(key) is int else None
            if r and r["kind"] == "moment" and r["recorded"] < cutoff:
                changes[key] = ""
        count = 0
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            # A concurrent importer or a participant may have changed a candidate.
            if any(
                not self.db.execute(
                    "SELECT 1 FROM journal_notes WHERE id=? AND body=?", (k, by_id[k]["body"])
                ).fetchone()
                for k in protected
            ):
                return 0
            for key, body in changes.items():
                if key not in protected:
                    count += self.db.execute(
                        "UPDATE journal_notes SET body=? WHERE id=? AND body=?",
                        (body, key, by_id[key]["body"]),
                    ).rowcount
            if count:
                self._dirty()
        self._sync()
        return count

    def relevant(self, messages):
        query = words(" ".join(row["text"] for row in messages[-4:]))
        today = (messages[-1].get("edited_at") or messages[-1].get("time", ""))[:10] if messages else ""
        self._sync()
        lines = self.path.read_text(encoding="utf-8").splitlines()
        candidates = sorted(
            (line for line in lines if line.startswith("- ") and " — " in line),
            key=lambda line: line[2:12],
        )
        if today:
            candidates = [
                line
                for line in candidates
                if not (
                    (due := re.search(r" · на (\d{4}-\d\d-\d\d) · #", line.partition(" — ")[0]))
                    and due[1] < today
                )
            ]
        # Include topical older notes alongside the latest outcome and important moment.
        ranked = sorted(
            reversed(candidates),
            key=lambda line: len(query & words(line.partition(" — ")[2])),
            reverse=True,
        )
        topical = [line for line in ranked if query & words(line.partition(" — ")[2])]
        latest = [
            next((line for line in reversed(candidates) if f" · {label} · " in line), "")
            for label in KINDS.values()
        ]
        return list(dict.fromkeys(line for line in topical[:4] + latest if line))

    def page(self, number, names):
        self._sync()
        lines = self.path.read_text(encoding="utf-8").splitlines()
        entries = [line.removeprefix("- ") for line in reversed(lines) if line.startswith("- ")]
        if not entries:
            return "Память пока пуста."
        pages = [[]]
        size = 0
        for line in entries:
            prefix, sep, body = line.partition(" — ")
            for actor, name in zip(("A", "B"), names, strict=True):
                prefix = prefix.replace(f" · {actor} · ", f" · {name} · ")
            line = prefix + sep + body
            length = len(line.encode("utf-16-le")) // 2 + 2
            if size + length > 3700 and pages[-1]:
                pages.append([])
                size = 0
            pages[-1].append(line)
            size += length
        if not 1 <= number <= len(pages):
            return f"В памяти страниц: {len(pages)}. Открой /memory."
        result = f"Память · {number}/{len(pages)}\n\n" + "\n\n".join(pages[number - 1])
        if number < len(pages):
            result += f"\n\nДальше — /memory {number + 1}"
        return result
