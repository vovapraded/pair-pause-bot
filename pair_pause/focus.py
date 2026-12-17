"""Delayed delivery for the two participants in the configured group."""

import asyncio
import json
import logging
import sqlite3
from datetime import datetime

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, MessageEntity, ReplyParameters
from telegram.error import BadRequest, Forbidden, RetryAfter, TelegramError

from .speech import speech_media

LOG = logging.getLogger(__name__)
# Both deadline and pause_until are NOT NULL. Sort after every real timestamp,
# but never format this SQLite INTEGER as a date or schedule a timer for it.
NO_DEADLINE = (1 << 63) - 1
KEYBOARD = InlineKeyboardMarkup([
    [InlineKeyboardButton("Я помню о тебе ❤️", callback_data="focus:remember")],
    [InlineKeyboardButton("Стереть всё", callback_data="focus:clear")],
    [InlineKeyboardButton("Выйти из фокуса", callback_data="pause:release")],
])
MEDIA = ("photo", "animation", "video", "voice", "audio", "video_note", "sticker", "document")


def payload(msg, *, speech=False):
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
                if speech and kind in ("voice", "video_note"):
                    data["speech"] = speech_media(msg)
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
        self.clear_requests = {}
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS focus_cards (
                id INTEGER PRIMARY KEY, deadline INTEGER NOT NULL, early INTEGER DEFAULT 0,
                dirty INTEGER DEFAULT 0, closed INTEGER DEFAULT 0, page INTEGER);
            CREATE TABLE IF NOT EXISTS focus_taps (
                token TEXT PRIMARY KEY, card INTEGER NOT NULL, stamp INTEGER NOT NULL, actor TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS focus_taps_card ON focus_taps(card);
            CREATE TABLE IF NOT EXISTS focus_replies (
                source INTEGER PRIMARY KEY, parent INTEGER NOT NULL, quote TEXT, position INTEGER,
                entities TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS focus_replies_parent ON focus_replies(parent);
            UPDATE focus_cards SET dirty=1 WHERE closed=0;
        """)

    def label(self, actor, stamp):
        local = datetime.fromtimestamp(stamp, self.cfg.zone)
        return f"{local:%d.%m %H:%M:%S} · {self.cfg.names['AB'.index(actor)]}"

    def card_view(self, deadline, card=None, *, finished=False, early=False, page=None):
        buttons = [] if finished else list(KEYBOARD.inline_keyboard)
        if finished:
            text = "🎯 Фокус завершён досрочно." if early else "🎯 Фокус завершён."
        else:
            if deadline == NO_DEADLINE:
                title = "Фокус без таймера"
            else:
                end = datetime.fromtimestamp(deadline, self.cfg.zone)
                title = f"Фокус до {end:%H:%M (%d.%m.%Y)}"
            counts = dict(self.db.execute(
                "SELECT actor,COUNT(*) FROM focus_messages WHERE card=? GROUP BY actor", (card,)
            ))
            text = (
                f"🎯 {title}\n\n"
                "Пишите друг другу. Я сразу удалю текст и медиа, а после фокуса верну их в чат. "
                "Уведомление может успеть прийти. Завершить фокус для обоих может каждый.\n\n"
                "📬 В очереди\n"
                f"{self.cfg.names[0]} — {counts.get('A', 0)}\n"
                f"{self.cfg.names[1]} — {counts.get('B', 0)}\n"
                "«Стереть всё» удалит только твои сообщения из очереди."
            )
        count = self.db.execute("SELECT COUNT(*) FROM focus_taps WHERE card=?", (card,)).fetchone()[0]
        # Keep every press accessible within Telegram's message length limit.
        size = max(1, 3600 // (19 + max(map(len, self.cfg.names))))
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
            except TelegramError as exc:
                LOG.warning("Focus permission check failed (%s)", type(exc).__name__)
                await msg.reply_text("Не удалось проверить право удалять сообщения. Попробуй ещё раз.")
                return
            group_admin = msg.chat.type == "group" and me.status == "administrator"
            if not group_admin and not getattr(me, "can_delete_messages", False):
                await msg.reply_text("Для фокуса мне нужно право администратора «Удаление сообщений».")
                return
            deadline = NO_DEADLINE if seconds is None else self.now() + seconds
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
            if query.data == "focus:clear":
                notice, alert = self.clear_queue(card, actor, query.id)
                await query.answer(notice, show_alert=alert)
                return
            if query.data != "focus:remember":
                await query.answer()
                return
            with self.db:
                self.db.execute(
                    "INSERT OR IGNORE INTO focus_taps VALUES (?,?,?,?)", (query.id, card, self.now(), actor)
                )
                self.db.execute("UPDATE focus_cards SET dirty=1,page=NULL WHERE id=?", (card,))
            self.wake.set()
            await query.answer("❤️")

    def clear_queue(self, card, actor, token):
        # Confirmation is private to the clicker. The shared keyboard never changes owners.
        rows = self.db.execute(
            "SELECT id,removed FROM focus_messages WHERE card=? AND actor=? ORDER BY id", (card, actor)
        ).fetchall()
        if not rows:
            return "Твоя очередь уже пуста.", False
        snapshot = (card, len(rows), rows[-1]["id"])
        previous, first_token, expires = self.clear_requests.get(actor, (None, None, 0))
        if previous != snapshot or self.now() >= expires or first_token == token:
            self.clear_requests[actor] = (snapshot, token, self.now() + 15)
            return (
                f"Стереть все твои сообщения из очереди ({len(rows)})? "
                "Для подтверждения нажми «Стереть всё» ещё раз в течение 15 секунд.",
                True,
            )
        del self.clear_requests[actor]
        with self.db:
            # Keep only IDs to ignore redeliveries. A partner's reply must not expose an erased quote.
            ids = [(row["id"],) for row in rows]
            self.db.executemany("INSERT INTO focus_erased VALUES (?)", ids)
            self.db.executemany("DELETE FROM focus_replies WHERE source=?1 OR parent=?1", ids)
            self.db.execute("DELETE FROM focus_messages WHERE card=? AND actor=?", (card, actor))
            self.db.execute("UPDATE focus_cards SET dirty=1 WHERE id=?", (card,))
        self.wake.set()
        if any(not row["removed"] for row in rows):
            return "Твоя очередь очищена. Проверь чат, удаление некоторых оригиналов не подтверждено.", True
        return "Твоя очередь очищена. Фокус продолжается.", False

    def end_manually(self, card, stamp, update_id):
        # The same worker handles the final edit and delivery for both ways to end focus.
        with self.db:
            changed = self.db.execute(
                "UPDATE focus_cards SET early=(deadline<>?), deadline=? WHERE id=?",
                (NO_DEADLINE, stamp, card),
            ).rowcount
            if changed:
                self.memory.set_states(pause_until=stamp, release_update=update_id, pause_message=0)
        self.wake.set()
        return changed

    def known(self, mid):
        return self.db.execute(
            """SELECT 1 FROM focus_messages WHERE id=?1 UNION ALL SELECT 1 FROM focus_delivered WHERE source=?1
               UNION ALL SELECT 1 FROM focus_erased WHERE id=?1""", (mid,)
        ).fetchone() is not None

    def edit_queued(self, msg, actor):
        # An edit may arrive during a deletion retry or just after the delete was confirmed.
        data = payload(msg, speech=self.cfg.speech_recognition)
        if data is not None:
            with self.db:
                self.db.execute(
                    """UPDATE focus_messages SET body=?,payload=? WHERE id=? AND actor=?
                       AND (removed=0 OR card IN (SELECT id FROM focus_cards WHERE closed=0))""",
                    (msg.text or msg.caption or "", data, msg.message_id, actor),
                )

    def restored(self, mid):
        return self.db.execute("SELECT 1 FROM focus_delivered WHERE visible=?", (mid,)).fetchone() is not None

    def save_reply(self, msg):
        parent = getattr(msg, "reply_to_message", None)
        if parent is None:
            # Telegram may represent a reply across forum topics as an external reply.
            parent = getattr(msg, "external_reply", None)
        parent_id = getattr(parent, "message_id", None)
        chat = getattr(parent, "chat_id", None) or getattr(getattr(parent, "chat", None), "id", None)
        if not parent_id or chat != self.cfg.chat:
            return
        if self.db.execute("SELECT 1 FROM focus_erased WHERE id=?", (parent_id,)).fetchone():
            return
        quote = getattr(msg, "quote", None)
        entities = [e.to_dict() for e in getattr(quote, "entities", ()) or ()]
        self.db.execute(
            "INSERT INTO focus_replies(source,parent,quote,position,entities) VALUES (?,?,?,?,?)",
            (msg.message_id, parent_id, quote.text if quote else None,
             quote.position if quote else None, json.dumps(entities)),
        )

    async def capture(self, msg, actor, thread):
        mid = msg.message_id
        if not self.active() or mid <= self.memory.state("focus_command"):
            return False
        data = payload(msg, speech=self.cfg.speech_recognition)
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
                self.save_reply(msg)
                self.db.execute("UPDATE focus_cards SET dirty=1 WHERE id=?", (card,))
            self.wake.set()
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
        # Clear before the network call. New captures can request another refresh while this one runs.
        with self.db:
            self.db.execute("UPDATE focus_cards SET dirty=0 WHERE id=?", (card,))
        try:
            await bot.edit_message_text(
                chat_id=self.cfg.chat, message_id=card, text=text, reply_markup=keyboard
            )
        except (BadRequest, Forbidden) as exc:
            # Even a removed announcement must not prevent delivery.
            if "message is not modified" not in str(exc).casefold():
                LOG.warning("Focus card unavailable (%s)", type(exc).__name__)
        except TelegramError:
            with self.db:
                self.db.execute("UPDATE focus_cards SET dirty=1 WHERE id=?", (card,))
            raise
        if not finished:
            return
        with self.db:
            if not keyboard:
                self.db.execute("DELETE FROM focus_cards WHERE id=?", (card,))
                self.db.execute("DELETE FROM focus_taps WHERE card=?", (card,))
            else:
                self.db.execute("UPDATE focus_cards SET closed=1 WHERE id=?", (card,))
            if self.memory.state("pause_message") == card:
                self.memory.state_set("pause_message", 0)

    async def send_reply(self, bot, send, source, **kwargs):
        reply = self.db.execute(
            "SELECT * FROM focus_replies WHERE source=?", (source,)
        ).fetchone()
        if not reply:
            return await send(**kwargs)
        params = ReplyParameters(
            message_id=reply["parent"], allow_sending_without_reply=True,
            quote=reply["quote"], quote_position=reply["position"],
            quote_entities=MessageEntity.de_list(json.loads(reply["entities"]), bot),
        )
        # If Telegram rejects a stale quote, try the parent alone. If it is gone, send normally.
        while True:
            try:
                return await send(**kwargs, reply_parameters=params)
            except BadRequest as exc:
                reason = str(exc).casefold()
                if params.quote and "quote" in reason:
                    params = ReplyParameters(message_id=reply["parent"], allow_sending_without_reply=True)
                elif "reply" in reason or "replied" in reason:
                    return await send(**kwargs)
                else:
                    raise

    async def persist_delivery(self, write, *args):
        # Telegram has already accepted the message. Retry only the local write.
        while True:
            try:
                with self.db:
                    write(*args)
                return
            except sqlite3.OperationalError as exc:
                LOG.warning("Focus delivery persistence delayed (%s)", type(exc).__name__)
                await asyncio.sleep(5)

    async def send(self, bot, row):
        data = json.loads(row["payload"])
        kind = data.get("kind")
        target = dict(chat_id=self.cfg.chat, message_thread_id=row["thread"] or None)
        body = row["body"]
        prefix = self.label(row["actor"], row["stamp"]) + "\n"
        entities = MessageEntity.de_list(data["entities"], bot)
        shift = len(prefix.encode("utf-16-le")) // 2
        # A participant can send a longer caption than a bot. Preserve it as a separate text.
        header = None
        long_caption = kind and len(body) > 1024
        if long_caption:
            header = dict(text=prefix + body, entities=MessageEntity.shift_entities(prefix, entities))
            body, entities = "", ()
        elif kind in ("sticker", "video_note") or len(prefix + body) > (1024 if kind else 4096):
            header = dict(text=prefix.rstrip())
            shift = 0
        else:
            body = prefix + body
            entities = MessageEntity.shift_entities(prefix, entities)
        header_id = row["headed"]
        if header and not header_id:
            if long_caption:
                sent = await self.send_reply(
                    bot, bot.send_message, row["id"], **target, **header, disable_web_page_preview=True
                )
            else:
                sent = await bot.send_message(**target, **header, disable_web_page_preview=True)
            header_id = sent.message_id
            await self.persist_delivery(
                self.db.execute, "UPDATE focus_messages SET headed=? WHERE id=?", (header_id, row["id"])
            )
        if not kind:
            sent = await self.send_reply(
                bot, bot.send_message, row["id"], **target, text=body, entities=entities,
                disable_web_page_preview=True,
            )
            return sent.message_id, shift
        if kind not in ("sticker", "video_note"):
            target.update(caption=body, caption_entities=entities)
        if data.get("has_spoiler"):
            target["has_spoiler"] = True
        send = getattr(bot, f"send_{kind}")
        target[kind] = data["file_id"]
        if long_caption and header_id > 1:
            # The text, including any quotable part, lives on the separate caption.
            await send(**target, reply_parameters=ReplyParameters(header_id, allow_sending_without_reply=True))
            return header_id, shift
        sent = await self.send_reply(bot, send, row["id"], **target)
        return sent.message_id, shift

    async def tick(self, bot):
        """One worker drains the queue. SQLite is the source of truth across restarts."""
        async with self.lock:
            pending = self.db.execute(
                "SELECT id FROM focus_messages WHERE removed=0 AND retry_at<=? ORDER BY id", (self.now(),)
            ).fetchall()
            for (mid,) in pending:
                try:
                    await bot.delete_message(self.cfg.chat, mid)
                except (BadRequest, Forbidden) as exc:
                    if "message to delete not found" not in str(exc).casefold():
                        LOG.warning("Focus deletion retry rejected (%s)", type(exc).__name__)
                        self.memory.finish_focus_message(mid, mid)
                        continue
                except TelegramError as exc:
                    LOG.warning("Focus deletion delayed (%s)", type(exc).__name__)
                    self.defer(mid, exc)
                    continue
                self.removed(mid)
        # The single worker serializes edits without delaying deletions behind a card update.
        cards = self.db.execute(
            "SELECT id FROM focus_cards WHERE (closed=0 AND deadline<=?) OR dirty=1", (self.now(),)
        ).fetchall()
        for (mid,) in cards:
            card = self.db.execute("SELECT * FROM focus_cards WHERE id=?", (mid,)).fetchone()
            if card:
                await self.refresh(bot, card)

        while True:
            row = self.db.execute(
                """SELECT m.* FROM focus_messages m LEFT JOIN focus_cards c ON c.id=m.card
                   WHERE (c.id IS NULL OR c.closed=1) AND (m.rejected=0 OR m.retry_at<=?)
                     AND NOT EXISTS (SELECT 1 FROM focus_replies r JOIN focus_messages p ON p.id=r.parent
                                     WHERE r.source=m.id)
                   ORDER BY m.id LIMIT 1""", (self.now(),)
            ).fetchone()
            if not row or not row["removed"] or row["retry_at"] > self.now():
                break
            try:
                visible, shift = await self.send(bot, row)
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
            await self.persist_delivery(self.memory.finish_focus_message, row["id"], visible, shift)

    def next_delay(self):
        due = self.db.execute("""
            SELECT MIN(t) FROM (
                SELECT deadline AS t FROM focus_cards WHERE closed=0 AND deadline<>? UNION ALL
                SELECT retry_at FROM focus_messages WHERE retry_at>0
            )""", (NO_DEADLINE,)).fetchone()[0]
        return max(1, due - self.now()) if due else None

    async def run(self, bot):
        while True:
            self.wake.clear()
            try:
                await self.tick(bot)
                delay = self.next_delay()
            except (TelegramError, sqlite3.OperationalError) as exc:
                LOG.warning("Focus update delayed (%s)", type(exc).__name__)
                delay = retry_delay(exc)
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
