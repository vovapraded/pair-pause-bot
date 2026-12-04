import asyncio
import logging
import re
import time
from datetime import datetime

import httpx
from telegram.error import BadRequest, Forbidden, RetryAfter, TelegramError

from .analysis import InvalidAnswer
from .quota import DailyQuotaExceeded, utc_day

LOG = logging.getLogger(__name__)


class Horoscope:
    def __init__(self, cfg, db, ai):
        self.cfg, self.db, self.ai = cfg, db, ai
        self.retry_after = 0

    @property
    def minute(self):
        return self.db.state("horoscope_minute", default=8 * 60)

    def settings(self, arg):
        if arg:
            if not re.fullmatch(r"(?:[01]?[0-9]|2[0-3]):[0-5][0-9]", arg):
                return "Укажи время в формате ЧЧ:ММ, например /horoscope 09:30."
            hour, minute = map(int, arg.split(":"))
            minute += hour * 60
            self.db.set_states(
                horoscope_minute=minute,
                horoscope_first_day=self.first_day(datetime.now(self.cfg.zone), minute),
            )
            self.retry_after = 0
        hour, minute = divmod(self.minute, 60)
        return (
            f"🔮 Гороскоп для двоих приходит каждый день в {hour:02}:{minute:02} "
            f"({self.cfg.zone.key}), без звука. Изменить время можно командой /horoscope ЧЧ:ММ."
        )

    @staticmethod
    def scheduled(local, minute):
        hour, minute = divmod(minute, 60)
        return local.replace(hour=hour, minute=minute, second=0, microsecond=0, fold=0).timestamp()

    def first_day(self, local, minute):
        # A newly configured time that already passed takes effect tomorrow.
        passed = local.timestamp() >= self.scheduled(local, minute) + 60
        return local.date().toordinal() + int(passed)

    def due(self, local):
        first = self.db.state("horoscope_first_day")
        if not first:
            first = self.first_day(local, self.minute)
            self.db.state_set("horoscope_first_day", first)
        day = local.date().toordinal()
        return (
            day >= first
            and local.timestamp() >= self.scheduled(local, self.minute)
            and self.db.state("horoscope_day") != day
        )

    async def deliver(self, bot):
        local = datetime.now(self.cfg.zone)
        if (
            not self.due(local)
            or local.timestamp() < self.retry_after
            or self.db.state("quota_empty") == utc_day().toordinal()
        ):
            return
        day = local.date()
        try:
            forecast = await self.ai.horoscope(day)
        except DailyQuotaExceeded:
            self.db.state_set("quota_empty", utc_day().toordinal())
            return
        except (httpx.HTTPError, InvalidAnswer) as exc:
            self.retry_after = local.timestamp() + 300
            LOG.warning("Horoscope generation failed (%s)", type(exc).__name__)
            return
        local = datetime.now(self.cfg.zone)
        if day != local.date() or not self.due(local):
            return
        # A timeout can follow a successful send. Claim the date before contacting Telegram.
        self.db.state_set("horoscope_day", day.toordinal())
        try:
            await bot.send_message(
                chat_id=self.cfg.chat,
                text=f"🔮 Гороскоп для двоих · {day:%d.%m}\n\n{forecast}",
                disable_notification=True,
            )
        except (BadRequest, Forbidden, RetryAfter) as exc:
            self.db.state_set("horoscope_day", 0)
            delay = exc.retry_after if isinstance(exc, RetryAfter) else 300
            if hasattr(delay, "total_seconds"):
                delay = delay.total_seconds()
            self.retry_after = local.timestamp() + max(300, delay)
            LOG.warning("Horoscope delivery rejected (%s)", type(exc).__name__)
        except TelegramError as exc:
            LOG.warning("Horoscope delivery unconfirmed (%s)", type(exc).__name__)

    async def run(self, bot):
        while True:
            await self.deliver(bot)
            await asyncio.sleep(60 - time.time() % 60)
