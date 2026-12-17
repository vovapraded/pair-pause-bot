import asyncio
import logging
import math
import re
from datetime import datetime, time, timedelta, timezone

import httpx
from telegram.error import TelegramError

LOG = logging.getLogger(__name__)
DAILY_NEURONS = 10_000
QUERY = """query DailyAIQuota($account: String!, $day: Date!) {
  viewer { accounts(filter: {accountTag: $account}) {
    aiInferenceAdaptiveGroups(limit: 1, filter: {date: $day}) { sum { totalNeurons } }
  } }
}"""


def utc_day():
    return datetime.now(timezone.utc).date()


class DailyQuotaExceeded(httpx.HTTPStatusError):
    """Workers AI explicitly refused inference because the daily allowance ran out."""

    def __init__(self, message, *, request, response, day=None):
        super().__init__(message, request=request, response=response)
        self.day = day or utc_day()


class QuotaBlocked(Exception):
    """Local limit reached. No inference request was sent."""


def record_quota_error(db, error):
    # A local block must never turn an analytics estimate into an API rejection.
    if isinstance(error, DailyQuotaExceeded) and error.day == utc_day():
        stamp = error.day.toordinal()
        LOG.warning("Daily AI quota rejected", extra={"area": "exhausted", "failure": error})
        db.set_states(quota_empty=stamp, quota_rejected=stamp)


def rejects_daily_quota(response):
    if response.status_code not in (400, 403, 429):
        return False
    try:
        body = response.json()
    except ValueError:
        return False
    if not isinstance(body, dict):
        return False
    errors = body.get("errors")
    for error in [*(errors if isinstance(errors, list) else []), body.get("error"), body]:
        if isinstance(error, dict):
            if str(error.get("code")) == "3036":
                return True
            error = error.get("message")
        if isinstance(error, str) and (
            re.search(r"(?:^|\bAiError:\s*)3036\s*:", error, re.IGNORECASE)
            or ("daily free allocation" in error.lower() and "neuron" in error.lower())
        ):
            return True
    return False


class Quota:
    def __init__(self, client, cfg, db):
        self.client, self.cfg, self.db = client, cfg, db
        self.notify_lock = asyncio.Lock()
        self.refresh_lock = asyncio.Lock()

    def is_empty(self, day):
        return self.db.state("quota_empty") == day.toordinal()

    def rejected(self, day):
        return self.db.state("quota_rejected") == day.toordinal()

    def reset_time(self, day):
        midnight = datetime.combine(day + timedelta(days=1), time.min, tzinfo=timezone.utc)
        local = midnight.astimezone(self.cfg.zone)
        return local.strftime("%H:%M ") + (
            "МСК" if self.cfg.zone.key == "Europe/Moscow" else local.tzname()
        )

    async def remaining(self, day):
        async with self.refresh_lock:
            return await self._refresh(day)

    async def _refresh(self, day):
        # Usage estimates can be revised. Only an explicit refusal lasts until midnight UTC.
        if self.rejected(day):
            return 0
        try:
            response = await self.client.post(
                "https://api.cloudflare.com/client/v4/graphql",
                headers={"Authorization": "Bearer " + (self.cfg.analytics_key or self.cfg.ai_key)},
                json={"query": QUERY, "variables": {"account": self.cfg.account, "day": day.isoformat()}},
                timeout=10,
            )
            response.raise_for_status()
            obj = response.json()
            if obj.get("errors"):
                raise ValueError("GraphQL error")
            (account,) = obj["data"]["viewer"]["accounts"]
            rows = account["aiInferenceAdaptiveGroups"]
            if not isinstance(rows, list) or (not rows and self.is_empty(day)):
                raise ValueError("Missing daily usage")
            used = rows[0]["sum"]["totalNeurons"] if rows else 0
            if type(used) not in (int, float) or not math.isfinite(used) or used < 0:
                raise ValueError("Invalid daily usage")
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
            LOG.warning("Quota analytics unavailable (%s)", type(exc).__name__)
            return None
        if day != utc_day():
            return None
        # Inference may have been rejected while the analytics request was in flight.
        if self.rejected(day):
            return 0
        if used >= DAILY_NEURONS:
            if not self.is_empty(day):
                LOG.warning("Daily AI quota exhausted", extra={"area": "exhausted"})
                self.db.state_set("quota_empty", day.toordinal())
            return 0
        if self.is_empty(day):
            self.db.state_set("quota_empty", 0)
        return DAILY_NEURONS - used

    async def report(self):
        day = utc_day()
        left = await self.remaining(day)
        if left is None:
            return "Cloudflare временно не вернул статистику. Попробуйте /quota позже."
        if self.rejected(day):
            return (
                "Остаток бесплатной квоты Workers AI — 0 из 10 000 Neurons. "
                f"Cloudflare отклонил запрос из-за дневного лимита. Обновление в {self.reset_time(day)}."
            )
        amount = f"{left:,.1f}".replace(",", " ").replace(".", ",")
        percent = f"{100 * left / DAILY_NEURONS:.1f}".replace(".", ",")
        return (
            f"Остаток бесплатной квоты Workers AI: ≈ {amount} из 10 000 Neurons ({percent}%).\n"
            f"Обновление в {self.reset_time(day)}. Данные по всему аккаунту, возможна задержка."
        )

    async def notify(self, bot):
        async with self.notify_lock:
            day = utc_day()
            if not self.is_empty(day) or self.db.state("quota_notified") == day.toordinal():
                return
            status = (
                "Дневная бесплатная квота Workers AI исчерпана."
                if self.rejected(day)
                else "По оценке Cloudflare, дневная бесплатная квота Workers AI исчерпана."
            )
            text = (
                f"{status} Новая квота в {self.reset_time(day)}. "
                "Переписка сохраняется. Ответы без AI доступны. Статус можно проверить через /quota."
            )
            try:
                await bot.send_message(chat_id=self.cfg.chat, text=text)
            except TelegramError as exc:
                LOG.warning("Quota notification delivery failed (%s)", type(exc).__name__)
                return
            self.db.state_set("quota_notified", day.toordinal())

    async def monitor(self, bot):
        while True:
            await self.remaining(utc_day())
            await self.notify(bot)
            await asyncio.sleep(300)
