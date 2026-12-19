"""Count consecutive slow replies independently for each partner."""

import logging
import re
from dataclasses import dataclass, replace

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.error import BadRequest, TelegramError

LOG = logging.getLogger(__name__)
NOTICE = (
    "Кажется, у вас прерванный диалог. "
    "Обсудите, когда вы оба сможете полноценно пообщаться 💬"
)
MODES = {"сброс": True, "reset": True, "повтор": False, "repeat": False}


@dataclass(frozen=True)
class Settings:
    enabled: bool = True
    minutes: int = 2
    count: int = 3
    reset: bool = True

    def changed(self, arg):
        if arg in ("вкл", "on", "выкл", "off"):
            return replace(self, enabled=arg in ("вкл", "on"))
        if arg in MODES:
            return replace(self, reset=MODES[arg])
        parts = arg.split()
        if len(parts) == 3 and parts[2] in MODES:
            reset = MODES[parts.pop()]
        else:
            reset = self.reset
        if len(parts) != 2 or not all(re.fullmatch(r"[1-9][0-9]{0,3}", part) for part in parts):
            return None
        return replace(self, minutes=int(parts[0]), count=int(parts[1]), reset=reset)


class Gaps:
    def __init__(self, cfg, db):
        self.cfg, self.db = cfg, db

    def settings(self):
        return Settings(
            enabled=bool(self.db.state("gaps_enabled", Settings.enabled)),
            minutes=self.db.state("gaps_minutes", Settings.minutes),
            count=self.db.state("gaps_count", Settings.count),
            reset=bool(self.db.state("gaps_reset", Settings.reset)),
        )

    def observe(self, mid, actor, stamp):
        settings = self.settings()
        if not settings.enabled or mid <= self.db.state("gaps_last_id"):
            return False
        deadline = self.db.state("pause_until")
        previous = self.db.state("gaps_stamp")
        if stamp < deadline or stamp < previous:
            return False

        # A burst from one sender moves the start of the other person's wait.
        sender = 1 if actor == "A" else 2
        last = self.db.state("gaps_sender")
        changes = dict(gaps_last_id=mid, gaps_stamp=stamp, gaps_sender=sender)
        warn = False
        if previous < deadline:
            # A focus or moderation pause separates conversations, even without queued messages.
            changes.update(gaps_A=0, gaps_B=0)
        elif last and last != sender:
            key = f"gaps_{actor}"
            slow = stamp - previous > settings.minutes * 60
            streak = self.db.state(key) + 1 if slow else 0
            warn = streak >= settings.count
            changes[key] = 0 if warn and settings.reset else min(streak, settings.count)
        self.db.set_states(**changes)
        return warn

    async def notify(self, msg):
        try:
            await msg.reply_text(NOTICE, do_quote=False)
        except TelegramError as exc:
            LOG.warning("Gap warning delivery failed (%s)", type(exc).__name__)

    def configure(self, arg, mid=None):
        current = self.settings()
        revision = self.db.state("gaps_revision")
        changed = current.changed(arg.casefold()) if arg else current
        error = ""
        if changed is None:
            error = "Настройки не изменились. Укажи два целых числа от 1 до 9999 и режим по желанию.\n\n"
        elif arg and (mid is None or mid > self.db.state("gaps_last_id")):
            values = {} if mid is None else {"gaps_last_id": mid}
            if changed != current:
                revision += 1
                current = changed
                values.update(
                    gaps_enabled=current.enabled, gaps_minutes=current.minutes, gaps_count=current.count,
                    gaps_reset=current.reset, gaps_revision=revision,
                    gaps_sender=0, gaps_stamp=0, gaps_A=0, gaps_B=0,
                )
            self.db.set_states(**values)
        return self.menu(current, revision, error)

    @staticmethod
    def menu(settings, revision, error):
        def button(label, arg):
            return InlineKeyboardButton(label, callback_data=f"gaps:{revision}:{arg}")

        minutes, count = settings.minutes, settings.count
        status = "включены" if settings.enabled else "выключены"
        frequency = (
            "После предупреждения начинаю счёт заново." if settings.reset else
            "После предупреждения напоминаю при каждой следующей задержке в серии."
        )
        text = (
            f"{error}Предупреждения о прерванном диалоге {status}.\n\n"
            f"Задержка — больше {minutes} мин.\nЗадержек подряд — {count}.\n"
            f"Считаю отдельно для каждого. {frequency}\n\n"
            "Можно задать минуты, число задержек и режим одной командой.\n"
            "/gaps 2 3 сброс или /gaps 2 3 повтор"
        )
        rows = [
            [button(f"{step:+} мин", f"{minutes + step} {count}")
             for step in (-1, 1) if 1 <= minutes + step <= 9999],
            [button(f"{step:+} ответ", f"{minutes} {count + step}")
             for step in (-1, 1) if 1 <= count + step <= 9999],
            [button("Не сбрасывать счётчик", "repeat") if settings.reset
             else button("Сбрасывать счётчик", "reset")],
            [button("Выключить", "off") if settings.enabled else button("Включить", "on")],
        ]
        return text, InlineKeyboardMarkup(rows)

    async def callback(self, update, context):
        query = update.callback_query
        msg = query.message
        if not msg or msg.chat.id != self.cfg.chat or query.from_user.id not in self.cfg.people:
            await query.answer("Настройка доступна только двум участникам группы.")
            return
        _, revision, arg = query.data.split(":")
        if int(revision) != self.db.state("gaps_revision"):
            notice = "Настройки уже изменились. Обновляю меню."
            arg = ""
        else:
            notice = "Настройки сохранены для двоих."
        text, keyboard = self.configure(arg)
        await query.answer(notice)
        try:
            await query.edit_message_text(text, reply_markup=keyboard)
        except BadRequest as exc:
            if "message is not modified" not in str(exc).casefold():
                raise
