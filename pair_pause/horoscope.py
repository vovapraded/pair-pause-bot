import logging
from datetime import datetime

import httpx

from .analysis import InvalidAnswer
from .daily import DailySchedule
from .quota import DailyQuotaExceeded, utc_day

LOG = logging.getLogger(__name__)


class Horoscope(DailySchedule):
    def __init__(self, cfg, db, ai):
        super().__init__(cfg, db, "horoscope", 8 * 60)
        self.ai = ai

    def settings(self, arg):
        if arg and not self.set_time(arg, datetime.now(self.cfg.zone)):
            return "Укажи время в формате ЧЧ:ММ, например /horoscope 09:30."
        hour, minute = divmod(self.minute, 60)
        return (
            f"🔮 Гороскоп для двоих приходит каждый день в {hour:02}:{minute:02} "
            f"({self.cfg.zone.key}), без звука. Изменить время можно командой /horoscope ЧЧ:ММ."
        )

    async def deliver(self, bot):
        local = datetime.now(self.cfg.zone)
        if not self.due(local) or self.db.state("quota_empty") == utc_day().toordinal():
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
        await self.send_once(
            bot,
            local,
            text=f"🔮 Гороскоп для двоих · {day:%d.%m}\n\n{forecast}",
            disable_notification=True,
        )
