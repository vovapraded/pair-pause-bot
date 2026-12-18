import logging
import re
from datetime import datetime
from itertools import pairwise

import httpx

from .analysis import InvalidAnswer, failure_details
from .daily import DailySchedule
from .horoscope_ideas import IDEAS, STYLES
from .quota import DailyQuotaExceeded, QuotaBlocked, record_quota_error, utc_day

LOG = logging.getLogger(__name__)

# Ignore the usual horoscope vocabulary when comparing plots and suggestions.
COMMON = frozenset(
    "сегодня завтра друг друга другу вами вашу ваши вашего вашей вас если пусть когда чтобы который "
    "звезды звезд звездам луна луны венера венеры меркурий юпитер сатурн планеты созвездие "
    "расстоянии расстояние вместе двоих можно просто будет этом даже".split()
)


def terms(text):
    # Prefixes tolerate different endings in Russian, e.g. «пульт» and «пульта».
    words = re.findall(r"[^\W\d_]{4,}", text.casefold().replace("ё", "е"))
    return [word[:5] for word in words if word not in COMMON]


def repeated(candidate, previous):
    words = set(candidate)
    pairs = set(pairwise(candidate))
    for old in previous:
        # Catch both a rewritten forecast and a reused image + action in otherwise different prose.
        overlap = len(words.intersection(old))
        if candidate == old or (overlap >= 3 and 2 * overlap >= min(len(words), len(set(old)))):
            return True
        if len(pairs.intersection(pairwise(old))) >= 2:
            return True
    return False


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

    async def forecast(self, day):
        previous = [terms(text) for text in self.db.previous_horoscopes()]
        # The two independent cycles also work across restarts and year boundaries.
        index = day.toordinal() % len(IDEAS)
        style = STYLES[day.toordinal() % len(STYLES)]
        idea = next(
            (text for text in IDEAS[index:] + IDEAS[:index] if not repeated(terms(text), previous)),
            IDEAS[index],
        )
        if self.db.state("quota_empty") == utc_day().toordinal():
            return idea
        try:
            forecast = await self.ai.horoscope(day, idea, style)
        except (DailyQuotaExceeded, QuotaBlocked) as exc:
            record_quota_error(self.db, exc)
            return idea
        except (httpx.HTTPError, InvalidAnswer) as exc:
            LOG.warning("Horoscope generation failed error=%s", failure_details(exc))
            return idea
        candidate = terms(forecast)
        if len(set(candidate).intersection(terms(idea))) < 2 or repeated(candidate, previous):
            return idea
        return forecast

    async def deliver(self, bot):
        local = datetime.now(self.cfg.zone)
        if not self.due(local):
            return
        day = local.date()
        forecast = await self.forecast(day)
        local = datetime.now(self.cfg.zone)
        if day != local.date() or not self.due(local):
            return
        # Keep the forecast across a restart or timeout while Telegram may already have it.
        self.db.remember_horoscope(day, forecast)
        if not await self.send_once(
            bot,
            local,
            text=f"🔮 Гороскоп для двоих · {day:%d.%m}\n\n{forecast}",
            disable_notification=True,
        ):
            self.db.forget_horoscope(day)
