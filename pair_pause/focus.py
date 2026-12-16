"""Delayed delivery for the two participants in the configured group."""

import asyncio
import json
import logging
from datetime import datetime

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, MessageEntity
from telegram.error import BadRequest, Forbidden, RetryAfter, TelegramError

LOG = logging.getLogger(__name__)
KEYBOARD = InlineKeyboardMarkup([
    [InlineKeyboardButton("Я помню о тебе ❤️", callback_data="focus:remember")],
    [InlineKeyboardButton("Выйти из фокуса", callback_data="pause:release")],
])
MEDIA = ("photo", "animation", "video", "voice", "audio", "video_note", "sticker", "document")


def payload(msg):
    """Only keep things we can send again after the source has disappeared."""
    data = {}
    if msg.text:
        entities = getattr(msg, "entities", ())
    else:
        for kind in MEDIA:
            media = getattr(msg, kind, None)
            if media:
                data["kind"] = kind
                data["file_id"] = (media[-1] if kind == "photo" else media).file_id
                if getattr(msg, "has_media_spoiler", False):
                    data["has_spoiler"] = True
                break
        else:
            return None
        entities = getattr(msg, "caption_entities", ())
    data["entities"] = [entity.to_dict() for entity in entities]
    return json.dumps(data)


def retry_delay(exc):
    if not isinstance(exc, RetryAfter):
        return 10
    delay = exc.retry_after
    return max(1, int(delay.total_seconds() if hasattr(delay, "total_seconds") else delay))


class Focus:
    def __init__(self, cfg, memory, lock, clock):
        self.cfg, self.memory, self.db = cfg, memory, memory.db
        self.lock, self.now = lock, clock
        self.wake = asyncio.Event()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS focus_cards (
                id INTEGER PRIMARY KEY, deadline INTEGER NOT NULL, early INTEGER DEFAULT 0,
                dirty INTEGER DEFAULT 0, closed INTEGER DEFAULT 0, page INTEGER);
            CREATE TABLE IF NOT EXISTS focus_taps (
                token TEXT PRIMARY KEY, card INTEGER NOT NULL, stamp INTEGER NOT NULL, actor TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS focus_taps_card ON focus_taps(card);
            CREATE TABLE IF NOT EXISTS focus_messages (
                id INTEGER PRIMARY KEY, card INTEGER NOT NULL, stamp INTEGER NOT NULL, actor TEXT NOT NULL,
                thread INTEGER NOT NULL, body TEXT NOT NULL, payload TEXT NOT NULL,
                removed INTEGER DEFAULT 0, headed INTEGER DEFAULT 0, retry_at INTEGER DEFAULT 0,
                rejected INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS focus_delivered (source INTEGER PRIMARY KEY, visible INTEGER UNIQUE);
        """)

    def label(self, actor, stamp):
        local = datetime.fromtimestamp(stamp, self.cfg.zone)
        return f"{local:%d.%m %H:%M:%S} · {self.cfg.names['AB'.index(actor)]}"

    def card_view(self, deadline, card=None, *, finished=False, early=False, page=None):
        buttons = [] if finished else list(KEYBOARD.inline_keyboard)
        if finished:
            text = "🎯 Фокус завершён досрочно." if early else "🎯 Фокус завершён."
        else:
            end = datetime.fromtimestamp(deadline, self.cfg.zone)
            text = (
                f"🎯 Фокус до {end:%H:%M (%d.%m.%Y)}\n\n"
                "Пишите друг другу. Я сразу удалю текст и медиа, а после фокуса верну их в чат. "
                "Уведомление может успеть прийти. Завершить фокус раньше может каждый."
            )
        count = self.db.execute("SELECT COUNT(*) FROM focus_taps WHERE card=?", (card,)).fetchone()[0]
        # Keep every press accessible within Telegram's message length limit.
        size = max(1, 3700 // (19 + max(map(len, self.cfg.names))))
        last = (count - 1) // size
        page = last if page is None else min(page, last)
        if count:
            text += "\n\n❤️ Я помню о тебе"
            rows = self.db.execute(
                "SELECT actor,stamp FROM focus_taps WHERE card=? ORDER BY rowid LIMIT ? OFFSET ?",
                (card, size, size * page),
            )
            for actor, stamp in rows:
                text += "\n" + self.label(actor, stamp)
        if last > 0:
            text += f"\n\nСтраница {page + 1} из {last + 1}"
            nav = []
            if page:
                nav.append(InlineKeyboardButton("‹ Раньше", callback_data=f"focus:page:{page - 1}"))
            if page < last:
                nav.append(InlineKeyboardButton("Позже ›", callback_data=f"focus:page:{page + 1}"))
            buttons.append(nav)
        return text, InlineKeyboardMarkup(buttons) if buttons else None

    async def start(self, msg, bot, seconds, update_id):
        async with self.lock:
            if msg.message_id <= self.memory.state("focus_command"):
                return
            current = self.now()
            if self.memory.state("pause_until") > current or any(
                self.memory.state(f"mute_{uid}") > current for uid in self.cfg.people
            ):
                await msg.reply_text("Сейчас уже идёт пауза. После неё можно начать новый фокус.")
                return
            try:
                me = await bot.get_chat_member(self.cfg.chat, bot.id)
            except TelegramError:
                await msg.reply_text("Не удалось проверить право удалять сообщения. Попробуй ещё раз.")
                return
            group_admin = msg.chat.type == "group" and me.status == "administrator"
            if not group_admin and not getattr(me, "can_delete_messages", False):
                await msg.reply_text("Для фокуса мне нужно право администратора «Удаление сообщений».")
                return
            deadline = self.now() + seconds
            text, keyboard = self.card_view(deadline)
            card = await msg.reply_text(text, reply_markup=keyboard)
            with self.db:
                self.db.execute("INSERT INTO focus_cards(id,deadline) VALUES (?,?)", (card.message_id, deadline))
                self.memory.set_states(
                    pause_until=deadline, pause_message=card.message_id, pause_is_focus=1,
                    pause_trigger_update=update_id, release_update=0, focus_command=msg.message_id,
                )
            self.wake.set()

    def active(self):
        row = self.db.execute(
            "SELECT id FROM focus_cards WHERE closed=0 AND early=0 AND deadline>?", (self.now(),)
        ).fetchone()
        return row[0] if row else None

    async def callback(self, update, context):
        query = update.callback_query
        msg = query.message
        actor = self.cfg.author(query.from_user.id)
        if not actor or not msg or msg.chat.id != self.cfg.chat:
            await query.answer("Эта кнопка доступна участникам вашей группы.")
            return
        async with self.lock:
            card = msg.message_id
            if query.data.startswith("focus:page:"):
                page = int(query.data.split(":")[-1])
                with self.db:
                    self.db.execute("UPDATE focus_cards SET page=?,dirty=1 WHERE id=?", (page, card))
                self.wake.set()
                await query.answer()
                return
            if self.active() != card:
                await query.answer("Этот фокус уже закончился.")
                return
            with self.db:
                self.db.execute(
                    "INSERT OR IGNORE INTO focus_taps VALUES (?,?,?,?)", (query.id, card, self.now(), actor)
                )
                self.db.execute("UPDATE focus_cards SET dirty=1,page=NULL WHERE id=?", (card,))
            self.wake.set()
            await query.answer("❤️")

    def end_early(self, card, stamp, update_id):
        # The same worker handles the final edit and delivery for both ways to end focus.
        with self.db:
            changed = self.db.execute(
                "UPDATE focus_cards SET deadline=?,early=1 WHERE id=?", (stamp, card)
            ).rowcount
            if changed:
                self.memory.set_states(pause_until=stamp, release_update=update_id, pause_message=0)
        self.wake.set()
        return changed

    def known(self, mid):
        return self.db.execute(
            "SELECT 1 FROM focus_messages WHERE id=? UNION ALL SELECT 1 FROM focus_delivered WHERE source=?",
            (mid, mid),
        ).fetchone() is not None

    def restored(self, mid):
        return self.db.execute("SELECT 1 FROM focus_delivered WHERE visible=?", (mid,)).fetchone() is not None

    async def capture(self, msg, actor, thread):
        mid = msg.message_id
        if not self.active() or mid <= self.memory.state("focus_command"):
            return False
        data = payload(msg)
        if data is None:
            return False
        async with self.lock:
            card = self.active()
            stamp = int(msg.date.timestamp())
            if not card or stamp >= self.memory.state("pause_until"):
                return False
            with self.db:
                self.db.execute(
                    """INSERT INTO focus_messages(id,card,stamp,actor,thread,body,payload)
                       VALUES (?,?,?,?,?,?,?)""",
                    (mid, card, stamp, actor, thread, msg.text or msg.caption or "", data),
                )
            try:
                await msg.delete()
            except (BadRequest, Forbidden) as exc:
                LOG.warning("Focus deletion rejected (%s)", type(exc).__name__)
                self.memory.finish_focus_message(mid, mid)
                await msg.reply_text(
                    "Не удалось удалить сообщение. Проверьте право «Удаление сообщений». "
                    "Повторно отправлять его не буду.", do_quote=False,
                )
            except TelegramError as exc:
                # A timeout may follow a successful deletion. Keep our only copy and retry.
                LOG.warning("Focus deletion unconfirmed (%s)", type(exc).__name__)
                self.defer(mid, exc)
                self.wake.set()
                await msg.reply_text(
                    "Не получилось подтвердить удаление. Сообщение может быть видно.", do_quote=False
                )
            else:
                self.removed(mid)
        return True

    def removed(self, mid):
        with self.db:
            self.db.execute("UPDATE focus_messages SET removed=1,retry_at=0 WHERE id=?", (mid,))

    def defer(self, mid, exc):
        with self.db:
            self.db.execute(
                "UPDATE focus_messages SET retry_at=? WHERE id=?", (self.now() + retry_delay(exc), mid)
            )

    async def refresh(self, bot, row):
        card = row["id"]
        finished = bool(row["closed"] or row["deadline"] <= self.now())
        text, keyboard = self.card_view(
            row["deadline"], card, finished=finished, early=row["early"], page=row["page"]
        )
        try:
            await bot.edit_message_text(
                chat_id=self.cfg.chat, message_id=card, text=text, reply_markup=keyboard
            )
        except (BadRequest, Forbidden) as exc:
            # Even a removed announcement must not prevent delivery.
            if "message is not modified" not in str(exc).casefold():
                LOG.warning("Focus card unavailable (%s)", type(exc).__name__)
        with self.db:
            if finished and not keyboard:
                self.db.execute("DELETE FROM focus_cards WHERE id=?", (card,))
                self.db.execute("DELETE FROM focus_taps WHERE card=?", (card,))
            else:
                self.db.execute("UPDATE focus_cards SET dirty=0,closed=? WHERE id=?", (finished, card))
            if finished and self.memory.state("pause_message") == card:
                self.memory.state_set("pause_message", 0)

    async def send(self, bot, row):
        data = json.loads(row["payload"])
        kind = data.get("kind")
        target = dict(chat_id=self.cfg.chat, message_thread_id=row["thread"] or None)
        body = row["body"]
        prefix = self.label(row["actor"], row["stamp"]) + "\n"
        entities = MessageEntity.de_list(data["entities"], bot)
        # A participant can send a longer caption than a bot. Preserve it as a separate text.
        header = None
        if kind and len(body) > 1024:
            header = dict(text=prefix + body, entities=MessageEntity.shift_entities(prefix, entities))
            body, entities = "", ()
        elif kind in ("sticker", "video_note") or len(prefix + body) > (1024 if kind else 4096):
            header = dict(text=prefix.rstrip())
        else:
            body = prefix + body
            entities = MessageEntity.shift_entities(prefix, entities)
        if header and not row["headed"]:
            await bot.send_message(**target, **header, disable_web_page_preview=True)
            with self.db:
                self.db.execute("UPDATE focus_messages SET headed=1 WHERE id=?", (row["id"],))
        if not kind:
            return await bot.send_message(**target, text=body, entities=entities, disable_web_page_preview=True)
        if kind not in ("sticker", "video_note"):
            target.update(caption=body, caption_entities=entities)
        if data.get("has_spoiler"):
            target["has_spoiler"] = True
        return await getattr(bot, f"send_{kind}")(**target, **{kind: data["file_id"]})

    async def tick(self, bot):
        """One worker drains the queue. SQLite is the source of truth across restarts."""
        async with self.lock:
            for card in self.db.execute(
                "SELECT * FROM focus_cards WHERE (closed=0 AND deadline<=?) OR dirty=1", (self.now(),)
            ).fetchall():
                await self.refresh(bot, card)
            pending = self.db.execute(
                "SELECT id FROM focus_messages WHERE removed=0 AND retry_at<=? ORDER BY id", (self.now(),)
            ).fetchall()
            for (mid,) in pending:
                try:
                    await bot.delete_message(self.cfg.chat, mid)
                except (BadRequest, Forbidden) as exc:
                    if "message to delete not found" not in str(exc).casefold():
                        self.memory.finish_focus_message(mid, mid)
                        continue
                except TelegramError as exc:
                    self.defer(mid, exc)
                    continue
                self.removed(mid)

        while True:
            row = self.db.execute(
                """SELECT m.* FROM focus_messages m LEFT JOIN focus_cards c ON c.id=m.card
                   WHERE (c.id IS NULL OR c.closed=1) AND (m.rejected=0 OR m.retry_at<=?)
                   ORDER BY m.id LIMIT 1""", (self.now(),)
            ).fetchone()
            if not row or not row["removed"] or row["retry_at"] > self.now():
                break
            try:
                sent = await self.send(bot, row)
            except BadRequest:
                # One unavailable file or closed topic must not strand all later messages.
                LOG.warning("Focus delivery rejected, keeping a copy for retry")
                with self.db:
                    self.db.execute(
                        "UPDATE focus_messages SET retry_at=?,rejected=1 WHERE id=?",
                        (self.now() + 3600, row["id"]),
                    )
                if not row["rejected"]:
                    await bot.send_message(
                        chat_id=self.cfg.chat,
                        text="Одно сообщение из фокуса пока не отправилось. Оно сохранено, повторю через час.",
                    )
                continue
            except TelegramError as exc:
                LOG.warning("Focus delivery delayed (%s)", type(exc).__name__)
                self.defer(row["id"], exc)
                break
            self.memory.finish_focus_message(row["id"], sent.message_id)

    async def run(self, bot):
        while True:
            self.wake.clear()
            try:
                await self.tick(bot)
                due = self.db.execute("""
                    SELECT MIN(t) FROM (
                        SELECT deadline AS t FROM focus_cards WHERE closed=0 UNION ALL
                        SELECT retry_at FROM focus_messages WHERE retry_at>0
                    )""").fetchone()[0]
                delay = max(1, due - self.now()) if due else None
            except TelegramError as exc:
                LOG.warning("Focus update delayed (%s)", type(exc).__name__)
                delay = retry_delay(exc)
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
