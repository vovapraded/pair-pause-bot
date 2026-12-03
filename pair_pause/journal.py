"""Private Markdown notebook shared by the live bot and the archive importer."""

import os
import tempfile
from pathlib import Path

from .memory import words

TITLE = "# Память разговора\n\n"
KINDS = {"moment": "Важный момент", "helped": "Что помогло"}


class Journal:
    def __init__(self, memory):
        self.db = memory.db
        self.path = memory.path.with_name("memory.md")
        self.record([])

    def record(self, notes):
        with self.db:
            # Serialize file replacements across the live process and archive imports.
            self.db.execute("BEGIN IMMEDIATE")
            exists = self.path.exists()
            before = self.path.read_text(encoding="utf-8") if exists else TITLE
            lines = before.splitlines()
            sources = {line.partition(" — ")[0] for line in lines if line.startswith("- ")}
            added = 0
            for kind, message, quote in notes:
                date = message["time"][:10]
                prefix = f"- {date} · {KINDS[kind]} · {message['actor']} · #{message['id']}"
                if prefix not in sources:
                    lines.append(f"{prefix} — {quote}")
                    sources.add(prefix)
                    added += 1
            if exists and not added:
                return 0
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self.path.parent, delete=False
                ) as stream:
                    temporary = Path(stream.name)
                    stream.write("\n".join(lines) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(self.path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            return added

    def relevant(self, messages):
        query = words(" ".join(row["text"] for row in messages[-4:]))
        lines = self.path.read_text(encoding="utf-8").splitlines()
        candidates = sorted(
            (line for line in lines if line.startswith("- ") and " — " in line),
            key=lambda line: line[2:12],
        )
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
