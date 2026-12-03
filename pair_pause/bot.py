import asyncio
import html
import logging
import re
import time
from datetime import datetime, timezone
from functools import partial

import httpx
from telegram import (
    BotCommandScopeChat,
    ChatPermissions,
    ForceReply,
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

from .analysis import AI, InvalidAnswer, advice_key
from .config import Config
from .journal import Journal
from .memory import Memory, ai_rows
from .quota import DailyQuotaExceeded, Quota, utc_day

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
EXPLICIT_NOTE = re.compile(
    r"(?:пожалуйста[,\s]+)?(?:добавь|запиши|запомни)(?:\s+в\s+память)?[,\s]+что\s+(.+)", re.I | re.S
)
HELP = """Я помогаю взять паузу в споре и веду общий журнал.
/memory — открыть журнал, /memory 2 — вторая страница
/forget номер или тема — удалить запись
Обратись ко мне по @имени: «запомни …», «убери запись о …» или «сожми память».
Кнопками под сообщением о паузе каждый может оценить моё решение.
Досрочно снять паузу с обоих может тот, кому была адресована реплика.
/quota — остаток бесплатной квоты AI и время обновления
Свежие реплики для анализа обрабатывает Cloudflare Workers AI."""


def now():
    return int(time.time())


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
        self.journal = Journal(db)
        self.quota = Quota(ai.client, cfg, db)
        self.backoff_until = 0
        self.screen_slots = asyncio.Semaphore(3)
        self.followup_slots = asyncio.Semaphore(2)
        self.pause_lock = asyncio.Lock()
        self.memory_locks = {actor: asyncio.Lock() for actor in ("A", "B")}

    def actor(self, update):
        m = update.message or update.edited_message
        if not m or m.chat_id != self.cfg.chat or not m.from_user or m.from_user.is_bot or m.sender_chat:
            return None
        return self.cfg.author(m.from_user.id)

    async def command(self, update, context):
        if not self.actor(update):
            return
        msg = update.message
        parts = msg.text.split(maxsplit=1)
        cmd = parts[0].split("@")[0]
        arg = parts[1].strip() if len(parts) == 2 else ""
        if cmd in ("/help", "/start"):
            answer = HELP
        elif cmd == "/memory":
            if arg and not re.fullmatch(r"[1-9][0-9]{0,6}", arg):
                answer = "Укажи номер страницы, например /memory 2."
            else:
                answer = self.journal.page(int(arg or 1), self.cfg.names)
        elif cmd == "/quota":
            answer = await self.quota.report()
            await self.quota.notify(context.bot)
        elif cmd == "/forget":
            await self.memory_dialog(msg, context.bot, self.actor(update), "удали " + arg, [])
            return
        else:
            return
        await msg.reply_text(answer)

    async def mute_pair(self, bot, chat_type, pause_until):
        cfg = self.cfg
        soft = "Предлагаю обоим сделать добровольную паузу"
        if chat_type != "supergroup":
            return soft
        try:
            me, *members = await asyncio.gather(
                *(bot.get_chat_member(cfg.chat, uid) for uid in (bot.id, *cfg.people))
            )
            previous = {uid: self.db.state(f"mute_{uid}") for uid in cfg.people}
            if not getattr(me, "can_restrict_members", False) or any(
                member.status != "member" and not is_our_mute(member, previous[uid])
                for uid, member in zip(cfg.people, members, strict=True)
            ):
                return soft
        except TelegramError:
            return soft
        # Renew an existing mute last so a rejected renewal leaves its original expiry in place.
        original = {
            uid: previous[uid] if member.status == "restricted" else 0
            for uid, member in zip(cfg.people, members, strict=True)
        }
        attempted = []
        try:
            for uid in sorted(cfg.people, key=original.get):
                attempted.append(uid)
                await self.set_mute(bot, uid, pause_until)
        except TelegramError as exc:
            # A network timeout may follow a successful server-side restriction.
            if isinstance(exc, (BadRequest, Forbidden, RetryAfter)):
                attempted.pop()
            unresolved = False
            for uid in attempted:
                try:
                    member = await bot.get_chat_member(cfg.chat, uid)
                    if is_our_mute(member, pause_until):
                        # Telegram treats deadlines less than 30 seconds away as permanent.
                        if now() < original[uid] <= now() + 30:
                            self.db.state_set(f"mute_{uid}", pause_until)
                            unresolved = True
                            continue
                        await self.set_mute(bot, uid, original[uid] if original[uid] > now() else 0)
                except TelegramError:
                    self.db.state_set(f"mute_{uid}", pause_until)
                    unresolved = True
            return (
                "Не удалось проверить общую паузу. Временное ограничение могло сохраниться"
                if unresolved
                else soft
            )
        self.db.set_states(**{f"mute_{uid}": pause_until for uid in cfg.people})
        return "Ставлю чат на паузу"

    async def set_mute(self, bot, uid, deadline):
        opts = {"until_date": datetime.fromtimestamp(deadline, timezone.utc)} if deadline else {}
        await bot.restrict_chat_member(
            self.cfg.chat,
            uid,
            ChatPermissions.no_permissions() if deadline else ChatPermissions.all_permissions(),
            use_independent_chat_permissions=True,
            **opts,
        )

    async def memory_dialog(self, msg, bot, actor, request, prior):
        async with self.memory_locks[actor]:
            await self._memory_dialog(msg, bot, actor, request, prior)

    async def _memory_dialog(self, msg, bot, actor, request, prior):
        watermark = "memory_request_" + actor
        if msg.message_id <= self.db.state(watermark):
            return
        turns = [*prior, {"role": "user", "text": request[:1500]}]
        literal = EXPLICIT_NOTE.fullmatch(request.strip()) if not prior else None
        numbered = re.fullmatch(r"(?:удали|забудь|убери)\s+#?(\d{1,15})[.!]?", request.strip(), re.I)
        rows = []
        if literal and len(literal[1].split()) >= 3:
            plan = {"op": "add", "text": literal[1]}
        elif numbered:
            rows = [r for r in self.journal.entries() if r["id"] == int(numbered[1])]
            plan = (
                {"op": "delete", "ids": [int(numbered[1])]}
                if rows
                else {"op": "reply", "text": "Такой записи нет в /memory."}
            )
        elif re.fullmatch(r"сожми\s+(?:память|журнал|memory\.md)[.!]?", request.strip(), re.I):
            plan = {"op": "compact"}
        else:
            rows = self.journal.candidates(" ".join(t["text"] for t in turns))
            try:
                plan = await self.ai.memory_request(turns, rows)
            except DailyQuotaExceeded:
                self.db.state_set("quota_empty", utc_day().toordinal())
                await self.quota.notify(bot)
                plan = {}
            except (httpx.HTTPError, InvalidAnswer):
                plan = {}
        op = plan.get("op")
        content = plan.get("text") if isinstance(plan.get("text"), str) else ""
        if op == "add":
            note = " ".join(content.split())
            evidence = [" ".join(t["text"].split()).casefold() for t in turns if t["role"] == "user"]
            if not (1 <= len(note) <= 700 and any(note.casefold() in t for t in evidence)):
                op, content = "ask", "Какую фразу записать в память? До 700 символов."
            else:
                source = {
                    "id": msg.message_id,
                    "actor": actor,
                    "time": msg.date.astimezone(self.cfg.zone).isoformat(),
                }
                added = self.journal.record([("manual", source, note)])
                answer = "Записала в /memory." if added else "Эта заметка уже в /memory."
        if op == "delete":
            ids = plan.get("ids")
            selected = {r["id"]: r for r in rows}
            if isinstance(ids, list) and ids and all(type(k) is int and k in selected for k in ids):
                answer = self.journal.remove([selected[k] for k in dict.fromkeys(ids)])
            else:
                op, content = "ask", "Какую запись ты имеешь в виду? Можно указать номер из /memory."
        if op == "compact":
            changed = await self.compact(bot)
            answer = (
                f"Проверила журнал. Изменено записей: {changed}."
                if changed is not None
                else "Локальная очистка выполнена. Для смыслового сжатия попробуйте ещё раз позже."
            )
        elif op == "show":
            answer = self.journal.page(1, self.cfg.names)
        elif op == "ask" and content:
            question = content[:600]
            sent = await msg.reply_text(question, reply_markup=ForceReply(selective=True))
            self.db.set_question(
                actor, sent.message_id, now(), (turns + [{"role": "assistant", "text": question}])[-6:]
            )
            self.db.state_set(watermark, msg.message_id)
            return
        elif op == "reply" and content:
            answer = content[:600]
        elif op not in ("add", "delete"):
            await msg.reply_text(
                "Не удалось разобрать просьбу. Можно открыть /memory, удалить по номеру через /forget или написать «добавь что …»."
            )
            return
        self.db.set_question(actor, 0, 0, [])
        self.db.state_set(watermark, msg.message_id)
        await msg.reply_text(answer)

    async def compact(self, bot):
        try:
            return await self.journal.compact(self.ai, datetime.now(self.cfg.zone).date().isoformat())
        except DailyQuotaExceeded:
            self.db.state_set("quota_empty", utc_day().toordinal())
            await self.quota.notify(bot)
        except (httpx.HTTPError, InvalidAnswer) as exc:
            LOG.warning("Journal compaction deferred (%s)", type(exc).__name__)
        return None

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
            if can_speak(new) and deadline == self.db.state("pause_until"):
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
            if uid == self.db.state("pause_author"):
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
                        self.reopen_pause(current, update.update_id)
                    self.db.state_set(f"mute_{person}", 0)
                except TelegramError:
                    failed = True
            if failed:
                await query.answer(
                    "Не удалось проверить снятие мута у обоих. Нажми ещё раз.", show_alert=True
                )
                return
            self.reopen_pause(current, update.update_id)
            self.db.state_set("pause_message", 0)
        await query.answer("Пауза закончена.")
        await query.edit_message_reply_markup(reply_markup=FEEDBACK)

    async def start_pause(self, msg, bot, latest, cue, update_id):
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
                    or latest.get("edited_at") is not None
                    or not announcement
                    or msg.message_id <= announcement
                    or self.db.state(f"mute_{uid}") != deadline
                ):
                    return False
                try:
                    member = await bot.get_chat_member(self.cfg.chat, uid)
                except TelegramError:
                    return False
                if not can_speak(member) or not self.db.is_current(latest):
                    return False
                self.db.state_set(f"mute_{uid}", 0)
            pause_until = current + self.cfg.pause * 60
            self.db.set_states(
                pause_until=pause_until,
                pause_message=0,
                pause_author=msg.from_user.id,
                pause_trigger_update=update_id,
                release_update=0,
            )
            state = await self.mute_pair(bot, msg.chat.type, pause_until)
            hard = any(self.db.state(f"mute_{uid}") > current for uid in self.cfg.people)
            button = InlineKeyboardButton(
                "Снять мут с обоих" if hard else "Завершить паузу", callback_data="pause:release"
            )
            keyboard = InlineKeyboardMarkup([*FEEDBACK.inline_keyboard, [button]])
            announcement = await msg.reply_text(
                f"⏸ {state} на {self.cfg.pause} мин.", reply_markup=keyboard
            )
            self.db.record_pause(announcement.message_id, cue)
            self.db.state_set("pause_message", announcement.message_id)
            return True

    async def message(self, update, context, *, dispatch=False):
        actor = self.actor(update)
        if not actor:
            return
        msg = update.message or update.edited_message
        edited = update.message is None
        body = msg.text or msg.caption
        if edited and (not body or body.startswith("/")):
            self.db.remove_recent(msg.message_id, actor)
            return
        if not body:
            return
        address = ADDRESS.match(body)
        directed = address and address[1].casefold() == context.bot.username.casefold()
        reply_id = getattr(getattr(msg, "reply_to_message", None), "message_id", None)
        prior = self.db.question(actor, reply_id, now()) if reply_id else []
        if directed or prior:
            if edited:
                self.db.remove_recent(msg.message_id, actor)
            else:
                dialog = self.memory_dialog(
                    msg, context.bot, actor, address[2] if directed else body, prior
                )
                if dispatch:
                    context.application.create_task(dialog, update=update)
                else:
                    await dialog
            return
        stamp = int(msg.date.timestamp())
        changed = int(msg.edit_date.timestamp()) if edited else None
        if not self.db.add_message(msg.message_id, actor, stamp, body, now(), edited_at=changed):
            return
        recent = self.db.window()
        latest = next((r for r in recent if r["id"] == msg.message_id), None)
        if latest is None:
            return
        recent = [r for r in recent if r["id"] != msg.message_id] + [latest]
        reply_to = None
        parent = getattr(msg, "reply_to_message", None)
        if parent and getattr(parent, "from_user", None) and parent.chat_id == self.cfg.chat:
            author = self.cfg.author(parent.from_user.id)
            if author and not parent.from_user.is_bot:
                reply_to = {"actor": author, "text": (parent.text or parent.caption or "")[:320]}
            elif parent.from_user.id == context.bot.id:
                reply_to = {"actor": "bot"}
        received = time.monotonic()
        job = self.analyze(msg, context.bot, recent, reply_to, received, update.update_id)
        if dispatch:
            context.application.create_task(job, update=update)
        else:
            await job

    async def analyze(self, msg, bot, recent, reply_to, received, update_id):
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
                cue, remember = await self.ai.screen(
                    ai_rows([latest], self.cfg.zone)[0],
                    ai_rows(previous[-4:], self.cfg.zone),
                    self.db.feedback_examples(latest["text"]),
                    reply_to,
                )
            decided = time.monotonic()
            if not self.db.is_current(latest):
                return
            stage = "telegram"
            paused = cue and await self.start_pause(msg, bot, latest, cue, update_id)
            if paused:
                LOG.info(
                    "Pause event=%d total_age_s=%d queue_ms=%.0f model_ms=%.0f telegram_ms=%.0f",
                    stamp,
                    now() - stamp,
                    (started - received) * 1000,
                    (decided - started) * 1000,
                    (time.monotonic() - decided) * 1000,
                )
            if not paused and not remember:
                return
            dialogue = ai_rows(recent, self.cfg.zone)
            if remember and latest.get("edited_at") is None:
                stage = "memory"
                async with self.followup_slots:
                    items, notes = await self.ai.archive(dialogue, {latest["id"]})
                if self.db.is_current(latest):
                    try:
                        if items:
                            self.journal.agreements(items, recent, self.cfg.zone)
                        if notes:
                            self.journal.record(notes)
                    except OSError as exc:
                        LOG.warning("Journal update failed (%s)", type(exc).__name__)
            if not paused or now() - stamp > 120:
                return
            stage = "guidance"
            try:
                memory = self.journal.relevant(dialogue)
            except OSError as exc:
                LOG.warning("Journal read failed (%s)", type(exc).__name__)
                memory = []
            async with self.followup_slots:
                advice = await self.ai.guide(dialogue, {"memory.md": memory}, self.db.previous_advice())
        except DailyQuotaExceeded:
            self.db.state_set("quota_empty", utc_day().toordinal())
            await self.quota.notify(bot)
            self.backoff_until = now() + 60
            return
        except (httpx.HTTPError, InvalidAnswer) as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                self.backoff_until = now() + 60
            LOG.warning(
                "Analysis skipped event=%d stage=%s elapsed_ms=%.0f (%s)",
                stamp,
                stage,
                (time.monotonic() - started) * 1000,
                type(exc).__name__,
            )
            return
        if advice is None or now() - stamp > 120 or not self.db.is_current(latest):
            return
        common, a, b = advice
        if common:
            await msg.reply_text(common)
        else:
            for label, tip in zip(self.cfg.names, (a, b), strict=True):
                await msg.reply_text(
                    f"{html.escape(label)}\n<tg-spoiler>{html.escape(tip)}</tg-spoiler>", parse_mode="HTML"
                )
        self.db.remember_advice([advice_key(tip) for tip in advice if tip])

    async def error(self, update, context):
        LOG.error("Telegram update failed (%s)", type(context.error).__name__)


def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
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

    async def maintain_journal(bot):
        while True:
            if now() >= db.state("next_journal_check"):
                changed = await handlers.compact(bot)
                db.state_set("next_journal_check", now() + (86400 if changed is not None else 3600))
            await asyncio.sleep(900)

    async def start(app):
        app.bot_data["journal"] = asyncio.create_task(maintain_journal(app.bot))
        app.bot_data["prune"] = asyncio.create_task(prune_loop())
        app.bot_data["quota"] = asyncio.create_task(handlers.quota.monitor(app.bot))
        try:
            await app.bot.set_my_commands(
                [
                    ("help", "Как работает бот"),
                    ("memory", "Что записано в памяти"),
                    ("forget", "Удалить запись из памяти"),
                    ("quota", "Остаток дневной квоты AI"),
                ],
                scope=BotCommandScopeChat(cfg.chat),
            )
        except TelegramError as exc:
            LOG.warning("Command menu unavailable (%s)", type(exc).__name__)

    async def stop(app):
        tasks = [app.bot_data[k] for k in ("prune", "quota", "journal") if k in app.bot_data]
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
            ["start", "help", "memory", "forget", "quota"],
            handlers.command,
            block=False,
            filters=target & filters.UpdateType.MESSAGE,
        )
    )
    app.add_handler(
        MessageHandler(
            target
            & (
                (filters.UpdateType.MESSAGE & ~filters.COMMAND & (filters.TEXT | filters.CAPTION))
                | filters.UpdateType.EDITED_MESSAGE
            ),
            partial(handlers.message, dispatch=True),
        )
    )
    app.add_error_handler(handlers.error)
    app.add_handler(CallbackQueryHandler(handlers.feedback, pattern=r"^pause:(yes|no)$"))
    app.add_handler(CallbackQueryHandler(handlers.release, pattern=r"^pause:release$"))
    app.add_handler(
        ChatMemberHandler(handlers.member_changed, ChatMemberHandler.CHAT_MEMBER, chat_id=cfg.chat)
    )
    app.run_polling(allowed_updates=["message", "edited_message", "callback_query", "chat_member"])
