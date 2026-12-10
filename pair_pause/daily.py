import asyncio
import logging
import re
import time

from telegram.error import BadRequest, Forbidden, RetryAfter, TelegramError

LOG = logging.getLogger(__name__)


class DailySchedule:
    def __init__(self, cfg, db, name, default_minute):
        self.cfg, self.db = cfg, db
        self.name, self.default_minute = name, default_minute
        self.retry_after = 0

    @property
    def minute(self):
        return self.db.state(f"{self.name}_minute", default=self.default_minute)

    @staticmethod
    def scheduled(local, minute):
        hour, minute = divmod(minute, 60)
        return local.replace(hour=hour, minute=minute, second=0, microsecond=0, fold=0).timestamp()

    def first_day(self, local, minute):
        passed = local.timestamp() >= self.scheduled(local, minute) + 60
        return local.date().toordinal() + int(passed)

    def set_time(self, arg, local):
        if not re.fullmatch(r"(?:[01]?[0-9]|2[0-3]):[0-5][0-9]", arg):
            return False
        hour, minute = map(int, arg.split(":"))
        minute += hour * 60
        self.db.set_states(
            **{
                f"{self.name}_minute": minute,
                f"{self.name}_first_day": self.first_day(local, minute),
            }
        )
        self.retry_after = 0
        return True

    def due(self, local):
        key = f"{self.name}_first_day"
        first = self.db.state(key)
        if not first:
            first = self.first_day(local, self.minute)
            self.db.state_set(key, first)
        day = local.date().toordinal()
        return (
            day >= first
            and local.timestamp() >= self.scheduled(local, self.minute)
            and self.db.state(f"{self.name}_day") != day
            and local.timestamp() >= self.retry_after
        )

    async def send_once(self, bot, local, **kwargs):
        """Return False only when Telegram definitely rejected the message."""
        # A timeout may follow a successful send. Claim before contacting Telegram.
        key = f"{self.name}_day"
        self.db.state_set(key, local.date().toordinal())
        try:
            await bot.send_message(chat_id=self.cfg.chat, **kwargs)
        except (BadRequest, Forbidden, RetryAfter) as exc:
            self.db.state_set(key, 0)
            delay = exc.retry_after if isinstance(exc, RetryAfter) else 300
            if hasattr(delay, "total_seconds"):
                delay = delay.total_seconds()
            self.retry_after = local.timestamp() + max(300, delay)
            LOG.warning("%s delivery rejected (%s)", self.name, type(exc).__name__)
            return False
        except TelegramError as exc:
            LOG.warning("%s delivery unconfirmed (%s)", self.name, type(exc).__name__)
        return True

    async def run(self, bot):
        while True:
            await self.deliver(bot)
            await asyncio.sleep(60 - time.time() % 60)
