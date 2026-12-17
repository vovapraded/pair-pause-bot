"""Pass technical incidents to the independent VM monitor without logging chat data."""

import asyncio
import logging
import os
import sys
import time
from pathlib import Path

import httpx

LOG = logging.getLogger(__name__)
AREAS = {
    "analyze": "Проверка сообщений и советы",
    "guide": "Советы",
    "post": "Запрос к Workers AI",
    "translate": "Перевод",
    "history": "Поиск по истории",
    "progress": "Индикатор ответа",
    "mute_plan": "Проверка прав на мут",
    "mute_pair": "Ограничение сообщений",
    "release": "Снятие мута",
    "start_pause": "Начало паузы",
    "start": "Настройка команд",
    "polling": "Получение обновлений Telegram",
    "error": "Обработка обновления Telegram",
    "startup": "Запуск или работа бота",
    "focus": "Фокус",
    "prune": "Очистка базы",
    "quota": "Квота Cloudflare",
    "exhausted": "Дневная квота Workers AI исчерпана",
    "daily": "Отправка по расписанию",
    "diary": "Дневник",
    "horoscope": "Гороскоп",
    "semantic": "Поиск по смыслу",
    "speech": "Распознавание речи",
}


def enqueue(directory, text):
    # One atomic, timestamped entry per event on /run (tmpfs), even if the disk is full.
    (directory / f"{time.monotonic_ns():020d} {text}").touch(mode=0o600)


class AlertHandler(logging.Handler):
    """Only use operation names and error types. Never format a Telegram update."""

    def __init__(self, directory):
        super().__init__(logging.WARNING)
        self.directory = Path(directory)

    def emit(self, record):
        own = record.name.startswith("pair_pause.")
        if not own and record.levelno < logging.ERROR:
            return
        module = record.name.split(".")[-1]
        area = record.funcName if module in ("bot", "analysis") else module
        title = AREAS.get(getattr(record, "area", area), "Ошибка бота")
        exc = getattr(record, "failure", None)
        if exc is None:
            exc = record.exc_info[1] if record.exc_info else sys.exc_info()[1]
        if isinstance(exc, httpx.HTTPStatusError):
            title += f" — HTTP {exc.response.status_code}"
        elif exc is not None:
            title += f" — {type(exc).__name__}"
        try:
            enqueue(self.directory, title)
        except OSError:
            # A broken notification channel must never break an update or log recursively.
            print("Cannot queue Pair Pause alert", file=sys.stderr)


def install():
    if directory := os.getenv("ALERT_DIRECTORY"):
        logging.getLogger().addHandler(AlertHandler(directory))


def background(name, coroutine):
    # app.bot_data keeps tasks alive until shutdown, delaying asyncio's default reporting.
    def finished(task):
        if not task.cancelled() and (exc := task.exception()) is not None:
            LOG.error("Worker %s stopped (%s)", name, type(exc).__name__,
                      extra={"area": name, "failure": exc})

    task = asyncio.create_task(coroutine, name=name)
    task.add_done_callback(finished)
    return task
