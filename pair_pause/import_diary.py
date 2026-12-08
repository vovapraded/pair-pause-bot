"""Import dated diary entries from a private UTF-8 TSV file or stdin."""

import argparse
import csv
import os
import sys
from datetime import date
from pathlib import Path

from .diary import MAX_NOTE
from .diary_store import DiaryStore
from .memory import Memory


def read_days(stream):
    rows = []
    seen = set()
    for number, row in enumerate(csv.reader(stream, delimiter="\t"), 1):
        try:
            raw_day, status, note = row
            day = date.fromisoformat(raw_day).isoformat()
            if day in seen or status not in {"0", "1", "2"} or len(note) > MAX_NOTE:
                raise ValueError
        except ValueError:
            raise ValueError(f"Некорректная или повторная запись в строке {number}.") from None
        seen.add(day)
        rows.append((day, int(status), note))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", type=argparse.FileType("r", encoding="utf-8"), help="TSV file, or - for stdin"
    )
    stream = parser.parse_args().file
    rows = read_days(stream)
    if stream is not sys.stdin:
        stream.close()
    memory = Memory(Path(os.getenv("DATABASE_PATH", "data/pair.sqlite3")), int(os.environ["GROUP_ID"]))
    try:
        inserted = DiaryStore(memory).import_days(rows)
        print(
            f"Прочитано дней: {len(rows)}. Добавлено: {inserted}. Уже в дневнике: {len(rows) - inserted}."
        )
    finally:
        memory.db.close()


if __name__ == "__main__":
    main()
