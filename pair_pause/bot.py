import asyncio
import html
import logging
import re
import time
from datetime import datetime, timezone
from enum import Enum
from functools import partial

import httpx
from telegram import (
    BotCommandScopeChat,
    ChatPermissions,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)
from telegram.error import BadRequest, Forbidden, RetryAfter, TelegramError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    ChatMemberHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from . import alerts, dialogue
from .analysis import AI, InvalidAnswer, advice_key, failure_details
from .config import Config
from .diary import Diary
from .focus import Focus
from .gaps import Gaps
from .history import History
from .horoscope import Horoscope
from .memory import Memory, Moderation, ai_rows
from .quota import DailyQuotaExceeded, Quota, QuotaBlocked, record_quota_error
from .speech import SpeechWorker, speech_media

LOG = logging.getLogger(__name__)
FEEDBACK = InlineKeyboardMarkup(
    [
        [
            InlineKeyboardButton("Пауза к месту", callback_data="pause:yes"),
            InlineKeyboardButton("Лишняя пауза", callback_data="pause:no"),
        ]
    ]
)
ADDRESS = re.compile(r"^\s*@(\w+)\b[\s,:!]*(.*)\Z", re.I | re.S)
FOCUS_DURATION = re.compile(r"([0-9]{1,6})\s*(мин(?:ут[ауы]?|\.)?|ч(?:ас(?:а|ов)?|\.)?)", re.I)
MODERATION_LABELS = {
    Moderation.MUTE: "Мут и советы",
    Moderation.ADVICE: "Пауза и советы без мута",
    Moderation.OFF: "Полностью выключить",
}
MODERATION_ARGS = {
    "вкл": Moderation.MUTE, "on": Moderation.MUTE,
    "советы": Moderation.ADVICE, "advice": Moderation.ADVICE,
    "выкл": Moderation.OFF, "off": Moderation.OFF,
}
HELP = """Я помогаю взять паузу в споре.
/automute — выбрать реакцию на агрессию. Можно оставить советы без мута или совсем отключить проверку.
/gaps — настроить предупреждения о прерванном диалоге. /gaps выкл — отключить, /gaps вкл — включить.
/focus — без таймера, /focus 30 минут или /focus 2 часа — на время. Выйти может каждый. После фокуса я верну сообщения в чат. «Стереть всё» очищает только твою очередь.
/horoscope — время тихого гороскопа для двоих. Изменить его можно через /horoscope 09:30.
/checkin — время вечернего опроса. Изменить: /checkin 22:45.
/diary — запись за сегодня. Для просмотра и правки другого дня: /diary ДД.ММ.ГГГГ.
/days — дни с описаниями. Выбери дни со ссорами, без ссор или все дни и укажи период кнопками.
/stats и /chart — статистика и календарь ссор. Выбери период кнопкой под ответом.
/kittens — посмотреть, добавить или удалить картинки за дни без ссоры.
/translate — бережно переформулировать твоё следующее текстовое сообщение.
/summary — итоги сегодняшнего дня, /summary вчера — итоги вчерашнего.
Можно указать дату, например /summary 2026-12-03.
Напиши @имя_бота и вопрос. Могу найти договорённость, предложить подарок, разобрать общение, посчитать активность или просто поболтать.
Я сохраняю текст и подписи вас двоих, учитываю желания и изменения планов.
Кнопками под сообщением о паузе каждый может оценить моё решение.
Досрочно снять паузу с обоих может тот, кому была адресована реплика.
/quota — остаток бесплатной квоты AI и время обновления
Тексты для анализа и поиска по смыслу обрабатывает Cloudflare Workers AI."""


class MuteResult(Enum):
    MUTED = "Ставлю чат на паузу"
    UNAVAILABLE = "Предлагаю обоим сделать добровольную паузу"
    UNCERTAIN = "Не удалось проверить общую паузу. Временное ограничение могло сохраниться"


def focus_seconds(arg):
    match = FOCUS_DURATION.fullmatch(arg)
    if match:
        seconds = int(match[1]) * (3600 if match[2].lower().startswith("ч") else 60)
        if 60 <= seconds <= 366 * 86400:
            return seconds
    return 0


def now():
    return int(time.time())


def topic_id(msg):
    return msg.message_thread_id if getattr(msg, "is_topic_message", False) else 0


def is_our_mute(member, deadline):
    return bool(
        deadline
        and member.status == "restricted"
        and not member.can_send_messages
        and int(member.until_date.timestamp()) == deadline
    )


def can_speak(member):
    return member.status in {"member", "administrator", "creator"} or (
        member.status == "restricted" and member.is_member and member.can_send_messages
    )


class PairBot:
    def __init__(self, cfg, db, ai):
        self.cfg, self.db, self.ai = cfg, db, ai
        self.diary = Diary(cfg, db, ai.client)
        self.history = History(cfg, db, ai)
        self.horoscope = Horoscope(cfg, db, ai)
        self.unchanged_drafts = set()
        self.history_slot = asyncio.Lock()
        self.quota = Quota(ai.client, cfg, db)
        self.ai.quota = self.quota
        self.backoff_until = 0
        self.screen_slots = asyncio.Semaphore(3)
        self.followup_slots = asyncio.Semaphore(2)
        self.pause_lock = asyncio.Lock()
        self.focus = Focus(cfg, db, self.pause_lock, lambda: now())
        self.gaps = Gaps(cfg, db)

    def actor(self, update):
        m = update.message or update.edited_message
        if not m or m.chat_id != self.cfg.chat or not m.from_user or m.from_user.is_bot or m.sender_chat:
            return None
        return self.cfg.author(m.from_user.id)

    async def command(self, update, context, *, dispatch=False):
        actor = self.actor(update)
        if not actor:
            return
        msg = update.message
        parts = msg.text.split(maxsplit=1)
        cmd = parts[0].split("@")[0]
        arg = parts[1].strip() if len(parts) == 2 else ""
        if cmd in ("/help", "/start"):
            answer = HELP
            if self.cfg.speech_recognition:
                answer += ("\nЗвук голосовых и кружков распознаёт Cloudflare Whisper. "
                           "Сохраняю расшифровки для поиска и итогов. В них возможны ошибки.")
        elif cmd == "/automute":
            async with self.pause_lock:
                mode = MODERATION_ARGS.get(arg.casefold())
                if mode is not None:
                    self.db.set_moderation(mode, msg.message_id)
                text, keyboard = self.moderation_menu()
            if arg and mode is None:
                text = "Настройка не изменилась. Выбери режим кнопкой.\n\n" + text
            await msg.reply_text(text, reply_markup=keyboard)
            return
        elif cmd == "/gaps":
            text, keyboard = self.gaps.configure(arg, msg.message_id)
            await msg.reply_text(text, reply_markup=keyboard)
            return
        elif cmd == "/focus":
            seconds = focus_seconds(arg) if arg else None
            if seconds == 0:
                await msg.reply_text(
                    "Для фокуса без таймера отправь /focus. "
                    "Для таймера укажи целое число минут или часов, от 1 минуты до 366 дней. "
                    "Например, /focus 2 часа или /focus 30 минут."
                )
                return
            await self.focus.start(msg, context.bot, seconds, update.update_id)
            return
        elif cmd == "/checkin":
            answer = self.diary.settings(arg)
        elif cmd == "/diary":
            await self.diary.open_day(msg, arg, datetime.now(timezone.utc).date(), actor)
            return
        elif cmd in ("/stats", "/chart", "/days"):
            await self.diary.report(msg, cmd, arg, datetime.now(timezone.utc).date())
            return
        elif cmd == "/kittens":
            await self.diary.kittens(msg, arg)
            return
        elif cmd == "/horoscope":
            answer = self.horoscope.settings(arg)
        elif cmd == "/translate":
            if arg:
                await self.start_translation(update, context, actor, arg, dispatch)
                return
            if msg.message_id <= self.db.state(f"translate_after_{actor}"):
                return
            self.db.set_states(
                **{
                    f"translate_until_{actor}": int(msg.date.timestamp()) + 300,
                    f"translate_after_{actor}": msg.message_id,
                    f"translate_topic_{actor}": topic_id(msg),
                }
            )
            answer = (
                "Пришли фразу отдельным сообщением в течение 5 минут. Я напишу её нежнее и удалю исходник."
            )
        elif cmd == "/summary":
            await self.history_reply(msg, context.bot, self.actor(update), day=arg)
            return
        elif cmd == "/quota":
            answer = await self.quota.report()
            await self.quota.notify(context.bot)
        else:
            return
        await msg.reply_text(answer)

    def moderation_menu(self):
        mode = self.db.moderation
        revision = self.db.state("moderation_revision")
        details = {
            Moderation.MUTE: (
                f"Я могу запретить вам обоим писать на {self.cfg.pause} мин. и дать совет. "
                "Если прав не хватит, предложу добровольную паузу."
            ),
            Moderation.ADVICE: "Я предложу добровольную паузу и дам совет. Вы оба сможете писать.",
            Moderation.OFF: (
                "Проверка на агрессию выключена. Я не буду предлагать паузы и давать советы. "
                "История и /focus работают как обычно."
            ),
        }
        text = f"Реакция на агрессивные сообщения · для двоих\n\n{details[mode]}"
        if any(self.db.state(f"mute_{uid}") > now() for uid in self.cfg.people):
            text += "\n\nТекущий мут остаётся в силе."
        rows = []
        for option, label in MODERATION_LABELS.items():
            mark = "✓ " if option == mode else ""
            data = f"automute:{revision}:{option.value}"
            rows.append([InlineKeyboardButton(mark + label, callback_data=data)])
        return text, InlineKeyboardMarkup(rows)

    async def moderation_callback(self, update, context):
        query = update.callback_query
        msg = query.message
        if not msg or msg.chat.id != self.cfg.chat or query.from_user.id not in self.cfg.people:
            await query.answer("Настройка доступна только двум участникам группы.")
            return
        _, revision, value = query.data.split(":")
        mode = Moderation(int(value))
        async with self.pause_lock:
            if int(revision) != self.db.state("moderation_revision"):
                notice = "Настройка уже изменилась. Меню обновлено, выбери режим ещё раз."
            elif mode == self.db.moderation:
                await query.answer("Этот режим уже выбран.")
                return
            else:
                self.db.set_moderation(mode)
                notice = "Настройка сохранена для двоих."
            text, keyboard = self.moderation_menu()
        await query.answer(notice)
        try:
            await query.edit_message_text(text, reply_markup=keyboard)
        except BadRequest as exc:
            if "message is not modified" not in str(exc).casefold():
                raise

    async def start_translation(self, update, context, actor, text, dispatch):
        msg = update.message
        if not self.db.take_draft(msg.message_id, actor):
            return
        self.unchanged_drafts.add(msg.message_id)
        job = self.translate(msg, text)
        if dispatch:
            context.application.create_task(job, update=update)
        else:
            await job

    async def translate(self, msg, text):
        try:
            try:
                translation = await self.ai.translate(text)
            except (DailyQuotaExceeded, QuotaBlocked) as exc:
                record_quota_error(self.db, exc)
                await msg.reply_text(
                    "Дневная квота AI исчерпана. /quota покажет время обновления.", do_quote=False
                )
                return
            except (httpx.HTTPError, InvalidAnswer) as exc:
                LOG.warning("Translation failed error=%s", failure_details(exc))
                await msg.reply_text(
                    "Не получилось перевести. Попробуй ещё раз через /translate.", do_quote=False
                )
                return
            if msg.message_id in self.unchanged_drafts:
                await msg.reply_text(translation, do_quote=False, disable_web_page_preview=True)
            if msg.message_id not in self.unchanged_drafts:
                await msg.reply_text(
                    "Фраза изменилась. Для новой версии вызови /translate ещё раз.", do_quote=False
                )
                return
            try:
                await msg.delete()
            except TelegramError as exc:
                LOG.warning("Draft deletion failed (%s)", type(exc).__name__)
                await msg.reply_text(
                    "Перевод готов. Проверь, остался ли исходник. Для удаления мне нужно право «Удаление сообщений».",
                    do_quote=False,
                )
        finally:
            self.unchanged_drafts.discard(msg.message_id)

    async def history_reply(self, msg, bot, actor, *, day=None, question=None):
        async def progress():
            try:
                while True:
                    await bot.send_chat_action(chat_id=self.cfg.chat, action="typing",
                                               message_thread_id=topic_id(msg) or None)
                    await asyncio.sleep(4)
            except TelegramError as exc:
                LOG.warning("Typing indicator failed (%s)", type(exc).__name__)

        indicator = alerts.background("progress", progress())
        try:
            await self.answer_question(msg, bot, actor, day, question)
        finally:
            indicator.cancel()
            await asyncio.gather(indicator, return_exceptions=True)

    async def answer_question(self, msg, bot, actor, day, question):
        today = msg.date.astimezone(self.cfg.zone).date()
        async with self.history_slot:
            try:
                if day is not None:
                    answer = await self.history.summary(day, today, actor)
                else:
                    parent = getattr(msg, "reply_to_message", None)
                    reply_id = parent.message_id if parent and parent.chat_id == self.cfg.chat else None
                    previous = None
                    if (
                        reply_id and getattr(getattr(parent, "from_user", None), "id", None) == bot.id
                        and not self.focus.restored(reply_id)
                    ):
                        previous = parent.text
                        reply_id = None
                    answer = await self.history.ask(question, today, actor, reply_id=reply_id, previous=previous)
            except (DailyQuotaExceeded, QuotaBlocked) as exc:
                record_quota_error(self.db, exc)
                await self.quota.notify(bot)
                answer = "Дневная квота AI исчерпана. /quota покажет время обновления."
            except (httpx.HTTPError, InvalidAnswer) as exc:
                LOG.warning("History request failed stage=%s error=%s",
                            "summary" if day is not None else "ask", failure_details(exc), extra={"area": "history"})
                answer = "Не удалось подготовить ответ по переписке. Попробуй ещё раз чуть позже."
        await msg.reply_text(answer, parse_mode="HTML", disable_web_page_preview=True)

    async def mute_plan(self, bot, chat_type):
        """Return the deadlines to restore if either restriction fails."""
        cfg = self.cfg
        if chat_type != "supergroup":
            return {}
        try:
            me, *members = await asyncio.gather(
                *(bot.get_chat_member(cfg.chat, uid) for uid in (bot.id, *cfg.people))
            )
            previous = {uid: self.db.state(f"mute_{uid}") for uid in cfg.people}
            if not getattr(me, "can_restrict_members", False) or any(
                member.status != "member" and not is_our_mute(member, previous[uid])
                for uid, member in zip(cfg.people, members, strict=True)
            ):
                return {}
        except TelegramError as exc:
            LOG.warning("Mute check failed (%s)", type(exc).__name__)
            return {}
        return {
            uid: previous[uid] if member.status == "restricted" else 0
            for uid, member in zip(cfg.people, members, strict=True)
        }

    async def mute_pair(self, bot, original, pause_until, latest=None):
        if not original:
            return MuteResult.UNAVAILABLE
        # Renew an existing mute last so a rejected renewal leaves its original expiry in place.
        attempted = []
        try:
            for uid in sorted(original, key=original.get):
                attempted.append(uid)
                # Save the intended deadline before the request so release also works after a restart.
                self.db.state_set(f"mute_{uid}", pause_until)
                await self.set_mute(bot, uid, pause_until)
                if latest is not None and not self.db.is_current(latest):
                    break
            else:
                return MuteResult.MUTED
        except TelegramError as exc:
            LOG.warning("Mute failed (%s)", type(exc).__name__)
            # A network timeout may follow a successful server-side restriction.
            if isinstance(exc, (BadRequest, Forbidden, RetryAfter)):
                rejected = attempted.pop()
                self.db.state_set(f"mute_{rejected}", original[rejected])
        unresolved = False
        for uid in attempted:
            try:
                member = await bot.get_chat_member(self.cfg.chat, uid)
                if is_our_mute(member, pause_until):
                    restored = original[uid] if original[uid] > now() else 0
                    await self.set_mute(bot, uid, restored)
                else:
                    restored = original[uid] if is_our_mute(member, original[uid]) else 0
                self.db.state_set(f"mute_{uid}", restored)
            except TelegramError as exc:
                LOG.warning("Mute rollback failed (%s)", type(exc).__name__)
                unresolved = True
        return MuteResult.UNCERTAIN if unresolved else MuteResult.UNAVAILABLE

    async def set_mute(self, bot, uid, deadline):
        if deadline and deadline - now() <= 35:
            # Telegram would turn a deadline under 30 seconds into a permanent restriction.
            raise BadRequest("Too little time left for a temporary restriction")
        opts = {"until_date": datetime.fromtimestamp(deadline, timezone.utc)} if deadline else {}
        await bot.restrict_chat_member(
            self.cfg.chat,
            uid,
            ChatPermissions.no_permissions() if deadline else ChatPermissions.all_permissions(),
            use_independent_chat_permissions=True,
            **opts,
        )

    async def feedback(self, update, context):
        query = update.callback_query
        msg = query.message
        actor = self.cfg.author(query.from_user.id)
        if not actor or not msg or msg.chat.id != self.cfg.chat:
            await query.answer("Эти кнопки доступны участникам вашей группы.")
            return
        saved = self.db.vote(msg.message_id, actor, query.data == "pause:yes")
        await query.answer("Оценка учтена. Её можно изменить." if saved else "Эта оценка уже недоступна.")

    def reopen_pause(self, stamp, update_id):
        if self.db.state("pause_until") > stamp and not self.db.state("release_update"):
            self.db.set_states(pause_until=stamp, release_update=update_id)

    async def member_changed(self, update, context):
        change = update.chat_member
        old, new = change.old_chat_member, change.new_chat_member
        uid = new.user.id
        if (
            change.chat.id != self.cfg.chat
            or uid not in self.cfg.people
            or change.from_user.id == context.bot.id
        ):
            return
        async with self.pause_lock:
            deadline = self.db.state(f"mute_{uid}")
            stamp = int(change.date.timestamp())
            if (
                stamp >= deadline
                or update.update_id <= self.db.state("pause_trigger_update")
                or not is_our_mute(old, deadline)
                or is_our_mute(new, deadline)
            ):
                return
            if (
                not self.db.state("pause_is_focus")
                and can_speak(new)
                and deadline == self.db.state("pause_until")
            ):
                self.reopen_pause(stamp, update.update_id)
            self.db.state_set(f"mute_{uid}", 0)

    async def release(self, update, context):
        query = update.callback_query
        msg, uid = query.message, query.from_user.id
        if not msg or msg.chat.id != self.cfg.chat or uid not in self.cfg.people:
            await query.answer("Эта кнопка доступна участникам вашей группы.")
            return
        async with self.pause_lock:
            owned = {person: self.db.state(f"mute_{person}") for person in self.cfg.people}
            current = now()
            if (
                msg.message_id != self.db.state("pause_message")
                or max(self.db.state("pause_until"), *owned.values()) <= current
            ):
                await query.answer("Эта пауза уже закончилась.")
                return
            focus = self.db.state("pause_is_focus")
            if focus and self.focus.end_manually(msg.message_id, current, update.update_id):
                await query.answer("Фокус завершён.")
                return
            # A focus started on an older release may still hold real Telegram restrictions.
            if not focus and uid == self.db.state("pause_author"):
                await query.answer("Снять эту паузу может второй участник.", show_alert=True)
                return
            failed = False
            for person, deadline in owned.items():
                if deadline <= current:
                    continue
                try:
                    member = await context.bot.get_chat_member(self.cfg.chat, person)
                    if is_our_mute(member, deadline):
                        await self.set_mute(context.bot, person, 0)
                        if not focus:
                            self.reopen_pause(current, update.update_id)
                    self.db.state_set(f"mute_{person}", 0)
                except TelegramError as exc:
                    LOG.warning("Release failed (%s)", type(exc).__name__)
                    failed = True
            if failed:
                await query.answer(
                    "Не удалось проверить снятие мута у обоих. Нажми ещё раз.", show_alert=True
                )
                return
            self.reopen_pause(current, update.update_id)
            self.db.state_set("pause_message", 0)
        if focus:
            await query.answer("Фокус завершён.")
            await query.edit_message_text("Фокус завершён досрочно.")
        else:
            await query.answer("Пауза закончена.")
            await query.edit_message_reply_markup(reply_markup=FEEDBACK)

    def pause_notice(self, state):
        hard = state == MuteResult.MUTED or any(
            self.db.state(f"mute_{uid}") > now() for uid in self.cfg.people
        )
        button = InlineKeyboardButton(
            "Снять мут с обоих" if hard else "Завершить паузу", callback_data="pause:release"
        )
        keyboard = InlineKeyboardMarkup([*FEEDBACK.inline_keyboard, [button]])
        return f"⏸ {state.value} на {self.cfg.pause} мин.", keyboard

    async def start_pause(self, msg, bot, latest, cue, update_id, allow_mute):
        async with self.pause_lock:
            current = now()
            stamp = latest.get("edited_at") or latest["stamp"]
            if current - stamp > 120 or not self.db.is_current(latest):
                return False
            deadline = self.db.state("pause_until")
            released = self.db.state("release_update")
            if released:
                # Callback queries have no Telegram timestamp. Within the freshness window,
                # update order also distinguishes a new message in the same second as a release.
                if current - deadline < 180 and update_id <= released:
                    return False
            elif min(current, stamp) < deadline:
                # A new message after our announcement can reveal a missed permissions update.
                # Edits and queued messages from before the mute are not evidence of an unmute.
                announcement = self.db.state("pause_message")
                uid = msg.from_user.id
                if (
                    current >= deadline
                    or self.db.state("pause_is_focus")
                    or latest.get("edited_at") is not None
                    or not announcement
                    or msg.message_id <= announcement
                    or self.db.state(f"mute_{uid}") != deadline
                ):
                    return False
                try:
                    member = await bot.get_chat_member(self.cfg.chat, uid)
                except TelegramError as exc:
                    LOG.warning("Mute verification failed (%s)", type(exc).__name__)
                    return False
                if not can_speak(member) or not self.db.is_current(latest):
                    return False
                self.db.state_set(f"mute_{uid}", 0)
            original = {}
            if allow_mute and self.db.moderation == Moderation.MUTE:
                original = await self.mute_plan(bot, msg.chat.type)
            if now() - stamp > 120 or not self.db.is_current(latest):
                return False
            # Deliver and bind the release button before either participant loses write access.
            state = MuteResult.MUTED if original else MuteResult.UNAVAILABLE
            text, keyboard = self.pause_notice(state)
            announcement = await msg.reply_text(text, reply_markup=keyboard)
            if now() - stamp > 120 or not self.db.is_current(latest):
                await announcement.edit_text("Пауза отменена.")
                return False
            pause_until = now() + self.cfg.pause * 60
            pause = dict(
                pause_until=pause_until,
                pause_message=announcement.message_id,
                pause_author=msg.from_user.id,
                pause_is_focus=0,
                pause_trigger_update=update_id,
                release_update=0,
            )
            previous = {key: self.db.state(key) for key in pause}
            self.db.set_states(**pause)
            if original:
                result = await self.mute_pair(bot, original, pause_until, latest)
                if result == MuteResult.UNAVAILABLE and not self.db.is_current(latest):
                    self.db.set_states(**previous)
                    await announcement.edit_text("Пауза отменена.")
                    return False
                if result != state:
                    text, keyboard = self.pause_notice(result)
                    await announcement.edit_text(text, reply_markup=keyboard)
            self.db.record_pause(announcement.message_id, cue)
            return True

    async def message(self, update, context, *, dispatch=False):
        actor = self.actor(update)
        if not actor:
            return
        msg = update.message or update.edited_message
        edited = update.message is None
        if self.focus.known(msg.message_id):
            if edited:
                self.focus.edit_queued(msg, actor)
            return
        if await self.diary.note_reply(msg, edited, actor):
            return
        if self.db.is_draft(msg.message_id):
            if edited:
                self.unchanged_drafts.discard(msg.message_id)
            return
        body = msg.text or msg.caption
        stamp = int(msg.date.timestamp())
        changed = int(msg.edit_date.timestamp()) if edited else None
        address = ADDRESS.match(body or "")
        directed = address and address[1].casefold() == context.bot.username.casefold()
        if (
            not edited
            and msg.text
            and not body.startswith("/")
            and not directed
            and now() <= self.db.state(f"translate_until_{actor}")
            and msg.message_id > self.db.state(f"translate_after_{actor}")
            and topic_id(msg) == self.db.state(f"translate_topic_{actor}")
        ):
            await self.start_translation(update, context, actor, body, dispatch)
            return
        if not edited and not directed and await self.focus.capture(msg, actor, topic_id(msg)):
            return
        excluded = directed or (body or "").startswith("/")
        parent = getattr(msg, "reply_to_message", None)
        parent_id = None
        if getattr(parent, "chat_id", None) == self.cfg.chat:
            parent_id = getattr(parent, "message_id", None)
        media = speech_media(msg) if self.cfg.speech_recognition and not excluded else None
        if media:
            with self.db.db:
                if self.db.queue_speech(msg.message_id, actor, stamp, media, edited_at=changed) and not body:
                    dialogue.record_reply(self.db.db, msg.message_id, parent_id)
        if not edited and not excluded and self.gaps.observe(msg.message_id, actor, stamp):
            job = self.gaps.notify(msg)
            if dispatch:
                context.application.create_task(job, update=update)
            else:
                await job
        if excluded or not body:
            if edited:
                self.db.exclude_message(msg.message_id, actor, stamp, changed, keep_speech=bool(media))
            elif directed:
                job = self.history_reply(msg, context.bot, actor, question=address[2].strip())
                if dispatch:
                    context.application.create_task(job, update=update)
                else:
                    await job
            return
        if not self.db.add_message(
            msg.message_id, actor, stamp, body, now(), edited_at=changed, reply_to=parent_id,
        ):
            return
        recent = self.db.window()
        latest = next((r for r in recent if r["id"] == msg.message_id), None)
        if latest is None:
            return
        recent = [r for r in recent if r["id"] != msg.message_id] + [latest]
        reply_to = None
        if parent and getattr(parent, "from_user", None) and parent.chat_id == self.cfg.chat:
            author = self.cfg.author(parent.from_user.id)
            if author and not parent.from_user.is_bot:
                reply_to = {"actor": author, "text": (parent.text or parent.caption or "")[:320]}
            elif parent.from_user.id == context.bot.id:
                reply_to = {"actor": "bot"}
        received = time.monotonic()
        allow_mute = self.db.moderation == Moderation.MUTE
        job = self.analyze(msg, context.bot, recent, reply_to, received, update.update_id, allow_mute)
        if dispatch:
            context.application.create_task(job, update=update)
        else:
            await job

    async def analyze(self, msg, bot, recent, reply_to, received, update_id, allow_mute):
        latest = recent[-1]
        stamp = latest.get("edited_at") or latest["stamp"]
        stage = "screen"
        started = received
        try:
            async with self.screen_slots:
                started = time.monotonic()
                if now() < self.backoff_until or not self.db.is_current(latest):
                    return
                previous = [
                    r for r in recent[:-1] if 0 <= stamp - (r.get("edited_at") or r["stamp"]) <= 180
                ]
                cue = await self.ai.screen(
                    ai_rows([latest], self.cfg.zone, length=None)[0],
                    ai_rows(previous[-4:], self.cfg.zone),
                    self.db.feedback_examples(latest["text"]),
                    reply_to,
                )
            decided = time.monotonic()
            if not self.db.is_current(latest):
                return
            stage = "telegram"
            paused = cue and await self.start_pause(msg, bot, latest, cue, update_id, allow_mute)
            if paused:
                LOG.info(
                    "Pause event=%d total_age_s=%d queue_ms=%.0f model_ms=%.0f telegram_ms=%.0f",
                    stamp,
                    now() - stamp,
                    (started - received) * 1000,
                    (decided - started) * 1000,
                    (time.monotonic() - decided) * 1000,
                )
            if not paused or now() - stamp > 120:
                return
            stage = "guidance"
            async with self.followup_slots:
                if not self.db.is_current(latest):
                    return
                advice = await self.ai.guide(ai_rows(recent, self.cfg.zone), self.db.previous_advice())
        except (DailyQuotaExceeded, QuotaBlocked) as exc:
            record_quota_error(self.db, exc)
            await self.quota.notify(bot)
            return
        except (httpx.HTTPError, InvalidAnswer) as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                self.backoff_until = now() + 60
            LOG.warning(
                "Analysis skipped event=%d stage=%s elapsed_ms=%.0f (%s)",
                stamp,
                stage,
                (time.monotonic() - started) * 1000,
                failure_details(exc),
            )
            return
        if advice is None or now() - stamp > 120 or not self.db.is_current(latest):
            return
        common, a, b = advice
        if common:
            await msg.reply_text(common)
        else:
            for label, tip in zip(self.cfg.names, (a, b), strict=True):
                if not self.db.is_current(latest):
                    return
                await msg.reply_text(
                    f"{html.escape(label)}\n<tg-spoiler>{html.escape(tip)}</tg-spoiler>", parse_mode="HTML"
                )
        self.db.remember_advice([advice_key(tip) for tip in advice if tip])

    async def error(self, update, context):
        area = "polling" if update is None else "error"
        LOG.error("Telegram %s failed (%s)", area, type(context.error).__name__,
                  extra={"area": area, "failure": context.error})


def main():
    # HTTP client request URLs can contain Telegram credentials.
    logging.getLogger("httpx").setLevel(logging.ERROR)
    logging.getLogger("telegram.ext.Updater").setLevel(logging.CRITICAL)
    LOG.setLevel(logging.INFO)
    cfg = Config.load()
    db = Memory(cfg.path, cfg.chat)
    client = httpx.AsyncClient(timeout=25)
    handlers = PairBot(cfg, db, AI(client, cfg))

    async def prune_loop():
        while True:
            db.prune(now())
            await asyncio.sleep(60)

    async def start(app):
        app.bot_data["focus"] = alerts.background("focus", handlers.focus.run(app.bot))
        app.bot_data["prune"] = alerts.background("prune", prune_loop())
        app.bot_data["quota"] = alerts.background("quota", handlers.quota.monitor(app.bot))
        app.bot_data["diary"] = alerts.background("diary", handlers.diary.run(app.bot))
        app.bot_data["horoscope"] = alerts.background("horoscope", handlers.horoscope.run(app.bot))
        app.bot_data["semantic"] = alerts.background("semantic", handlers.history.semantic.run(handlers.quota))
        if cfg.speech_recognition:
            speech = SpeechWorker(db, handlers.ai, handlers.quota)
            app.bot_data["speech"] = alerts.background("speech", speech.run(app.bot))
        try:
            await app.bot.set_my_commands(
                [
                    ("help", "Как работает бот"),
                    ("automute", "Реакция на агрессию — мут, советы или отключение"),
                    ("gaps", "Предупреждения о прерванном диалоге"),
                    ("focus", "Отложить сообщения без таймера или на время"),
                    ("horoscope", "Время ежедневного гороскопа для двоих"),
                    ("translate", "Сказать следующую фразу нежнее"),
                    ("summary", "Итоги дня по переписке"),
                    ("checkin", "Время ежедневного опроса"),
                    ("diary", "Дневник — отметить или исправить день"),
                    ("days", "Дни с описаниями — список по статусу и периоду"),
                    ("stats", "Статистика ссор за неделю, месяц или всё время"),
                    ("chart", "Календарь ссор за выбранный период"),
                    ("kittens", "Коллекция котят — добавить, посмотреть, удалить"),
                    ("quota", "Остаток дневной квоты AI"),
                ],
                scope=BotCommandScopeChat(cfg.chat),
            )
        except TelegramError as exc:
            LOG.warning("Command menu unavailable (%s)", type(exc).__name__)

    async def stop(app):
        keys = ("prune", "quota", "horoscope", "diary", "semantic", "focus", "speech")
        tasks = [app.bot_data[k] for k in keys if k in app.bot_data]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await client.aclose()
        db.db.close()

    app = (
        Application.builder()
        .token(cfg.token)
        .concurrent_updates(False)
        .post_init(start)
        .post_shutdown(stop)
        .build()
    )
    target = filters.Chat(cfg.chat) & filters.User(cfg.people)
    app.add_handler(
        CommandHandler(
            ["automute", "gaps", "focus", "translate", "horoscope", "checkin", "diary", "kittens"],
            partial(handlers.command, dispatch=True),
            filters=target & filters.UpdateType.MESSAGE,
        )
    )
    app.add_handler(
        CommandHandler(
            ["start", "help", "summary", "quota", "stats", "chart", "days"],
            handlers.command,
            block=False,
            filters=target & filters.UpdateType.MESSAGE,
        )
    )
    app.add_handler(
        MessageHandler(
            target
            & (
                (filters.UpdateType.MESSAGE & ~filters.COMMAND
                 & (filters.TEXT | filters.CAPTION | filters.ATTACHMENT))
                | filters.UpdateType.EDITED_MESSAGE
            ),
            partial(handlers.message, dispatch=True),
        )
    )
    app.add_handler(
        CallbackQueryHandler(
            handlers.diary.callback,
            pattern=r"^diary:[0-9]{4}-[0-9]{2}-[0-9]{2}:[0-9]{1,14}:(yes|no|low|note|page[0-2])$",
        )
    )
    app.add_handler(
        CallbackQueryHandler(
            handlers.diary.report_callback,
            pattern=r"^report:(stats|chart|all|quarrel|peaceful):(неделя|месяц|всё):[0-9]{1,5}$",
        )
    )
    app.add_error_handler(handlers.error)
    app.add_handler(CallbackQueryHandler(handlers.moderation_callback, pattern=r"^automute:[0-9]+:[012]$"))
    app.add_handler(CallbackQueryHandler(
        handlers.gaps.callback, pattern=r"^gaps:[0-9]+:(on|off|reset|repeat|[1-9][0-9]{0,3} [1-9][0-9]{0,3})$"
    ))
    app.add_handler(CallbackQueryHandler(handlers.feedback, pattern=r"^pause:(yes|no)$"))
    app.add_handler(CallbackQueryHandler(
        handlers.focus.callback, pattern=r"^focus:(remember|clear|page:[0-9]{1,9})$"
    ))
    app.add_handler(CallbackQueryHandler(handlers.release, pattern=r"^pause:release$"))
    app.add_handler(
        ChatMemberHandler(handlers.member_changed, ChatMemberHandler.CHAT_MEMBER, chat_id=cfg.chat)
    )
    app.run_polling(allowed_updates=["message", "edited_message", "callback_query", "chat_member"])
