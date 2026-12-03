import asyncio
import html
import logging
import time
from datetime import datetime, timedelta, timezone

import httpx
from telegram import BotCommandScopeChat, ChatPermissions
from telegram.error import BadRequest, Forbidden, RetryAfter, TelegramError
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from .analysis import AI, InvalidAnswer, advice_key
from .config import Config
from .journal import Journal
from .memory import Memory, ai_rows
from .quota import DailyQuotaExceeded, Quota, utc_day

LOG = logging.getLogger(__name__)
HELP = """Я помогаю взять паузу в споре и помню ваши договорённости.
При общем совете пишу открыто, разные советы прячу под отдельными спойлерами.
/today — договорённости на сегодня
/agreements [слово] — записи за всё время, /agreements 2 — вторая страница
/remember [сегодня|завтра|ГГГГ-ММ-ДД] текст — добавить общую договорённость вручную
/forget номер — удалить запись
/quota — остаток бесплатной квоты AI и время обновления
Свежие реплики для анализа обрабатывает Cloudflare Workers AI."""


def now():
    return int(time.time())


def store_findings(db, items, messages, zone):
    stamps = {m["id"]: m["stamp"] for m in messages}
    count = 0
    counts_by_source = {}
    for text, day, ids in items:
        recorded = datetime.fromtimestamp(max(stamps[i] for i in ids), zone).isoformat()
        source = (ids[0], ids[1], day)
        ordinal = counts_by_source.get(source, 0)
        counts_by_source[source] = ordinal + 1
        proof = f"auto:{ids[0]}:{ids[1]}:{day}:{ordinal}"
        count += db.remember(text, day, recorded, proof)
    return count


class PairBot:
    def __init__(self, cfg, db, ai):
        self.cfg, self.db, self.ai = cfg, db, ai
        self.journal = Journal(db)
        self.quota = Quota(ai.client, cfg, db)
        self.backoff_until = 0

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
        local = datetime.now(self.cfg.zone)
        if cmd in ("/help", "/start"):
            answer = HELP
        elif cmd == "/quota":
            answer = await self.quota.report()
            await self.quota.notify(context.bot)
        elif cmd == "/forget":
            removed = arg.isascii() and arg.isdigit() and len(arg) <= 16 and self.db.forget(int(arg))
            answer = "Договорённость удалена." if removed else "Укажи номер записи из /agreements."
        elif cmd == "/remember":
            head, _, rest = arg.partition(" ")
            day = None
            if head.lower() in ("сегодня", "завтра"):
                day = (local.date() + timedelta(days=int(head.lower() == "завтра"))).isoformat()
                arg = rest.strip()
            elif len(head) == 10 and head[4] == "-" and head[7] == "-":
                try:
                    day = datetime.strptime(head, "%Y-%m-%d").date().isoformat()
                except ValueError:
                    await msg.reply_text("Проверь дату, формат ГГГГ-ММ-ДД.")
                    return
                arg = rest.strip()
            if 1 <= len(arg) <= 320:
                added = self.db.remember(arg, day, local.isoformat(), f"manual:{msg.message_id}")
                answer = "Договорённость записана." if added else "Эта запись уже учтена."
            else:
                answer = "После /remember укажи договорённость, до 320 символов."
        else:
            page = 1
            query = arg
            if arg.isascii() and arg.isdigit() and len(arg) <= 7:
                page, query = max(1, int(arg)), ""
            day = local.date().isoformat() if cmd == "/today" else None
            rows = self.db.list(query, day, 9, offset=(page - 1) * 8)
            answer = "\n".join(f"#{r['id']} · {r['day'] or 'долгосрочно'} · {r['text']}" for r in rows[:8])
            if not answer:
                answer = "Подходящих договорённостей пока нет."
            if len(rows) > 8:
                answer += (
                    f"\nСледующая страница: {cmd} {page + 1}"
                    if not query
                    else "\nУточни запрос, чтобы сузить список."
                )
        await msg.reply_text(answer)

    async def mute_pair(self, bot, chat_type, pause_until):
        cfg = self.cfg
        soft = "Предлагаю обоим сделать добровольную паузу"
        if chat_type != "supergroup":
            return soft
        try:
            me = await bot.get_chat_member(cfg.chat, bot.id)
            if not getattr(me, "can_restrict_members", False):
                return soft
            for uid in cfg.people:
                status = (await bot.get_chat_member(cfg.chat, uid)).status
                if status != "member":
                    return soft
        except TelegramError:
            return soft
        until = datetime.fromtimestamp(pause_until, timezone.utc)
        attempted = []
        try:
            for uid in cfg.people:
                attempted.append(uid)
                await bot.restrict_chat_member(
                    cfg.chat,
                    uid,
                    ChatPermissions.no_permissions(),
                    until_date=until,
                    use_independent_chat_permissions=True,
                )
        except TelegramError as exc:
            # A network timeout may follow a successful server-side restriction.
            if isinstance(exc, (BadRequest, Forbidden, RetryAfter)):
                attempted.pop()
            unresolved = False
            for uid in attempted:
                try:
                    member = await bot.get_chat_member(cfg.chat, uid)
                    if member.status == "restricted" and member.until_date == until:
                        await bot.restrict_chat_member(
                            cfg.chat,
                            uid,
                            ChatPermissions.all_permissions(),
                            use_independent_chat_permissions=True,
                        )
                except TelegramError:
                    unresolved = True
            return (
                "Не удалось проверить общую паузу. Временное ограничение могло сохраниться"
                if unresolved
                else soft
            )
        return "Ставлю чат на паузу"

    async def start_pause(self, msg, bot, stamp):
        current = now()
        if current - stamp > 120 or min(current, stamp) < self.db.state("pause_until"):
            return False
        pause_until = current + self.cfg.pause * 60
        self.db.state_set("pause_until", pause_until)
        state = await self.mute_pair(bot, msg.chat.type, pause_until)
        await msg.reply_text(f"⏸ {state} на {self.cfg.pause} мин.")
        return True

    async def message(self, update, context):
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
        stamp = int(msg.date.timestamp())
        changed = int(msg.edit_date.timestamp()) if edited else None
        if not self.db.add_message(msg.message_id, actor, stamp, body, now(), edited_at=changed):
            return
        recent = self.db.window()
        if edited:
            recent.sort(key=lambda m: m["id"] == msg.message_id)
        if now() < self.backoff_until:
            return
        try:
            flags = await self.ai.screen(ai_rows(recent[-6:], self.cfg.zone, length=320))
            if not any(flags.values()):
                return
            today = datetime.fromtimestamp(changed or stamp, self.cfg.zone).date().isoformat()
            dialogue = ai_rows(recent, self.cfg.zone)
            memory = self.db.applicable(recent, today)
            early = flags.get("early", False)
            paused = early and await self.start_pause(msg, context.bot, changed or stamp)
            if not early or flags["agreement"] or flags.get("memory"):
                should_pause, items, notes = await self.ai.review(dialogue, memory)
                if not edited:
                    store_findings(self.db, items, recent, self.cfg.zone)
                    if notes:
                        try:
                            self.journal.record(notes)
                        except OSError as exc:
                            LOG.warning("Journal write failed (%s)", type(exc).__name__)
                if not early and flags["tension"] and should_pause:
                    paused = await self.start_pause(msg, context.bot, changed or stamp)
            if not paused:
                return
            try:
                journal = self.journal.relevant(dialogue)
            except OSError as exc:
                LOG.warning("Journal read failed (%s)", type(exc).__name__)
                journal = []
            background = {"agreements": memory, "memory.md": journal}
            advice = await self.ai.guide(dialogue, background, self.db.previous_advice())
        except DailyQuotaExceeded:
            self.db.state_set("quota_empty", utc_day().toordinal())
            await self.quota.notify(context.bot)
            self.backoff_until = now() + 60
            return
        except (httpx.HTTPError, InvalidAnswer) as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                self.backoff_until = now() + 60
            LOG.warning("Analysis skipped (%s)", type(exc).__name__)
            return
        if advice is None or now() - (changed or stamp) > 120:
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
    cfg = Config.load()
    db = Memory(cfg.path, cfg.chat)
    client = httpx.AsyncClient(timeout=25)
    handlers = PairBot(cfg, db, AI(client, cfg))

    async def prune_loop():
        while True:
            db.prune(now())
            await asyncio.sleep(60)

    async def start(app):
        app.bot_data["prune"] = asyncio.create_task(prune_loop())
        app.bot_data["quota"] = asyncio.create_task(handlers.quota.monitor(app.bot))
        try:
            await app.bot.set_my_commands(
                [
                    ("help", "Как работает бот"),
                    ("today", "Договорённости на сегодня"),
                    ("agreements", "Найти договорённость"),
                    ("remember", "Записать договорённость"),
                    ("forget", "Удалить договорённость"),
                    ("quota", "Остаток дневной квоты AI"),
                ],
                scope=BotCommandScopeChat(cfg.chat),
            )
        except TelegramError as exc:
            LOG.warning("Command menu unavailable (%s)", type(exc).__name__)

    async def stop(app):
        tasks = [app.bot_data[k] for k in ("prune", "quota") if k in app.bot_data]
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
            ["start", "help", "today", "agreements", "remember", "forget", "quota"],
            handlers.command,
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
            handlers.message,
        )
    )
    app.add_error_handler(handlers.error)
    app.run_polling(allowed_updates=["message", "edited_message"])
