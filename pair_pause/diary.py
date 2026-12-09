import asyncio
import logging
from datetime import date, datetime, timezone
from io import BytesIO

import httpx
from telegram import (
    ForceReply,
    InaccessibleMessage,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaPhoto,
)
from telegram.constants import MessageLimit
from telegram.error import BadRequest, TelegramError

from .daily import DailySchedule
from .diary_stats import PERIODS, DiaryStats, period_start
from .diary_store import NOTE_COLUMNS, DayStatus, DiaryStore

LOG = logging.getLogger(__name__)
MAX_NOTE = 3500
STALE = "Запись уже изменилась. Открой её заново через /diary"
DIARY_HELP = (
    "Открыть день: /diary 15.01.2026\n"
    "Записать или исправить: /diary 15.01.2026 да Описание дня\n"
    "Статус дня общий — да, нет или серый («Почти не общались»). "
    "Текст сохраняется от твоего имени. Чтобы очистить своё описание, укажи вместо него один дефис."
)
PHOTO_HELP = (
    "/kittens — список картинок\n/kittens show 3 — посмотреть №3\n"
    "/kittens add — отправь команду ответом на фото\n/kittens del 3 — удалить №3 из коллекции"
)
PAGE_SIZE = 10
STATUS_LABELS = {
    DayStatus.PEACEFUL: "Без ссоры 😇",
    DayStatus.QUARREL: "Была ссора",
    DayStatus.LOW_CONTACT: "Почти не общались",
}
COMMAND_STATUSES = {"да": DayStatus.QUARREL, "нет": DayStatus.PEACEFUL, "серый": DayStatus.LOW_CONTACT}
BUTTON_STATUSES = {"yes": DayStatus.QUARREL, "no": DayStatus.PEACEFUL, "low": DayStatus.LOW_CONTACT}
DAY_LISTS = {
    "all": ("Все дни", None),
    "quarrel": ("Со ссорами", DayStatus.QUARREL),
    "peaceful": ("Без ссор", DayStatus.PEACEFUL),
}


def parse_day(value):
    for fmt in ("%d.%m.%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    raise ValueError("Укажи дату в формате ДД.ММ.ГГГГ или ГГГГ-ММ-ДД.")


def note_sections(entry, names, *, for_card=False):
    sections = []
    if entry["note"].strip():
        sections.append(("Прежняя запись без подписи\n" if for_card else "") + entry["note"])
    for label, column in zip(names, NOTE_COLUMNS.values(), strict=True):
        if entry[column].strip() or for_card:
            sections.append(f"{label[:100]}\n{entry[column] or 'Пока без описания.'}")
    return sections


def card(day, entry, names, page=0):
    revision = entry["revision"] if entry else 0
    prefix = f"diary:{day.isoformat()}:{revision}:"
    buttons = [
        InlineKeyboardButton(STATUS_LABELS[DayStatus.QUARREL], callback_data=prefix + "yes"),
        InlineKeyboardButton(STATUS_LABELS[DayStatus.PEACEFUL], callback_data=prefix + "no"),
    ]
    rows = [
        buttons,
        [InlineKeyboardButton(STATUS_LABELS[DayStatus.LOW_CONTACT], callback_data=prefix + "low")],
    ]
    text = f"Дневник · {day:%d.%m.%Y} (UTC)\n"
    if entry:
        text += STATUS_LABELS[entry["status"]]
        sections = note_sections(entry, names, for_card=True)
        full_text = "\n\n".join([text, *sections])
        if len(full_text) <= MessageLimit.MAX_TEXT_LENGTH:
            text = full_text
        else:
            page = min(page, len(sections) - 1)
            text += f" · {page + 1} из {len(sections)}\n\n{sections[page]}"
            navigation = []
            if page:
                navigation.append(InlineKeyboardButton("← Назад", callback_data=f"{prefix}page{page - 1}"))
            if page + 1 < len(sections):
                navigation.append(InlineKeyboardButton("Дальше →", callback_data=f"{prefix}page{page + 1}"))
            rows.append(navigation)
        rows.append([InlineKeyboardButton("✏️ Написать своё мнение", callback_data=prefix + "note")])
    else:
        text += "Была ли ссора за день? Выберите общую отметку. Затем каждый может описать день своими словами."
    return text, InlineKeyboardMarkup(rows)


def report_keyboard(report, period, page, has_more):
    prefix = f"report:{report}:"
    rows = []
    if report in DAY_LISTS:
        rows.append(
            [
                InlineKeyboardButton(label, callback_data=f"report:{key}:{period}:0")
                for key, (label, _) in DAY_LISTS.items()
            ]
        )
    rows.append(
        [
            InlineKeyboardButton("всё время" if key == "всё" else key, callback_data=f"{prefix}{key}:0")
            for key in PERIODS
        ]
    )
    navigation = []
    if has_more:
        navigation.append(InlineKeyboardButton("← Раньше", callback_data=f"{prefix}{period}:{page + 1}"))
    if page > 0:
        navigation.append(InlineKeyboardButton("Позже →", callback_data=f"{prefix}{period}:{page - 1}"))
    if navigation:
        rows.append(navigation)
    return InlineKeyboardMarkup(rows)


def described_pages(entries, header, names):
    text = header
    for entry in entries:
        day = date.fromisoformat(entry["day"])
        heading = f"{day:%d.%m.%Y} · {STATUS_LABELS[entry['status']]}"
        for index, section in enumerate(note_sections(entry, names)):
            block = f"{heading}\n{section}" if index == 0 else section
            if len(text) + 2 + len(block) > MessageLimit.MAX_TEXT_LENGTH:
                yield text
                text = header
                block = f"{heading}\n{section}"
            text += "\n\n" + block
    yield text if text != header else header + "\n\nЗа этот период нет дней с описаниями."


def day_list_page(store, names, category, period, today, page):
    label, status = DAY_LISTS[category]
    start = period_start(store, period, today)
    period_label = "всё время" if period == "всё" else period
    header = f"{label} · {period_label}\n{start:%d.%m.%Y} — {today:%d.%m.%Y} (UTC)"
    pages = described_pages(store.described_days(start, today, status), header, names)
    # If entries were removed, an old navigation button still opens the last available page.
    for index, text in enumerate(pages):
        if index == page:
            break
    return text, report_keyboard(category, period, index, next(pages, None) is not None)


class Diary(DailySchedule):
    def __init__(self, cfg, db, client):
        super().__init__(cfg, db, "checkin", 23 * 60 + 30)
        self.store = DiaryStore(db)
        self.client = client
        self.chart_lock = asyncio.Lock()

    def settings(self, arg):
        if arg and not self.set_time(arg, datetime.now(self.cfg.zone)):
            return "Укажи время в формате ЧЧ:ММ, например /checkin 22:45."
        hour, minute = divmod(self.minute, 60)
        return f"Опрос каждый день в {hour:02}:{minute:02} ({self.cfg.zone.key}). Изменить: /checkin ЧЧ:ММ."

    async def deliver(self, bot):
        local = datetime.now(self.cfg.zone)
        if self.due(local):
            day = local.astimezone(timezone.utc).date()
            text, markup = card(day, self.store.entry(day), self.cfg.names)
            await self.send_once(bot, local, text=text, reply_markup=markup)

    async def open_day(self, msg, arg, today, actor):
        parts = arg.split(maxsplit=2)
        try:
            day = parse_day(parts[0]) if parts else today
        except ValueError as exc:
            await msg.reply_text(f"{exc}\n{DIARY_HELP}")
            return
        if day > today:
            await msg.reply_text("Этот день ещё не наступил.")
            return
        entry = self.store.entry(day)
        peaceful = False
        if len(parts) >= 2:
            status = COMMAND_STATUSES.get(parts[1].casefold())
            if status is None:
                await msg.reply_text(DIARY_HELP)
                return
            note = parts[2] if len(parts) == 3 else None
            if note and len(note) > MAX_NOTE:
                await msg.reply_text(f"Описание может содержать до {MAX_NOTE} символов.")
                return
            if not self.store.save_status(
                day, status, entry["revision"] if entry else 0, actor=actor, note="" if note == "-" else note
            ):
                await msg.reply_text(f"{STALE} {day:%d.%m.%Y}.")
                return
            peaceful = status == DayStatus.PEACEFUL and (entry is None or entry["status"] != status)
            entry = self.store.entry(day)
        text, markup = card(day, entry, self.cfg.names)
        await msg.reply_text(text, reply_markup=markup)
        if peaceful:
            await self.reward(msg)

    async def callback(self, update, context):
        query = update.callback_query
        msg = query.message
        if not msg or msg.chat.id != self.cfg.chat or query.from_user.id not in self.cfg.people:
            await query.answer("Доступно двум участникам группы.")
            return
        _, raw_day, revision, action = query.data.split(":")
        try:
            day = date.fromisoformat(raw_day)
        except ValueError:
            await query.answer("Некорректная дата.")
            return
        if day > datetime.now(timezone.utc).date():
            await query.answer("Этот день ещё не наступил.")
            return
        entry = self.store.entry(day)
        revision = int(revision)
        if action.startswith("page"):
            text, markup = card(day, entry, self.cfg.names, int(action[4:]))
            await query.answer()
            try:
                await query.edit_message_text(text, reply_markup=markup)
            except BadRequest as exc:
                if "message is not modified" not in str(exc).casefold():
                    raise
            return
        peaceful = False
        if action == "note":
            if not entry:
                await query.answer("Сначала отметь, была ли ссора.")
                return
            revision = entry["revision"]
        else:
            status = BUTTON_STATUSES[action]
            if not self.store.save_status(day, status, revision):
                await query.answer(f"{STALE} {day:%d.%m.%Y}.", show_alert=True)
                return
            peaceful = status == DayStatus.PEACEFUL and (entry is None or entry["status"] != status)
            revision += 1
        await query.answer()
        if action != "note":
            text, markup = card(day, self.store.entry(day), self.cfg.names)
            await query.edit_message_text(text, reply_markup=markup)
        if peaceful:
            await self.reward(msg)
        prompt = await msg.reply_text(
            f"Как прошёл день {day:%d.%m.%Y} для каждого из вас? "
            "Оба можете ответить на это сообщение. Каждый ответ появится в дневнике под именем автора.",
            reply_markup=ForceReply(input_field_placeholder="Каким был этот день для тебя?"),
        )
        self.store.remember_prompt(prompt.message_id, day, revision)

    async def note_reply(self, msg, edited, actor):
        parent = getattr(msg, "reply_to_message", None)
        if not parent:
            return False
        prompt = self.store.prompt(parent.message_id)
        if not prompt:
            return False
        day = date.fromisoformat(prompt["day"])
        if edited:
            return True
        note = (msg.text or "").strip()
        if not note or len(note) > MAX_NOTE:
            await msg.reply_text(f"Пришли ответ на запрос описания текстом до {MAX_NOTE} символов.")
            return True
        if self.store.save_note(day, actor, note, prompt["revision"]):
            text, markup = card(day, self.store.entry(day), self.cfg.names)
            await msg.reply_text(text, reply_markup=markup)
        else:
            await msg.reply_text(f"{STALE} {day:%d.%m.%Y}.")
        return True

    async def report(self, msg, cmd, arg, today, *, query=None, page=0, category="all"):
        period = (arg or "всё").strip().casefold().replace("ё", "е")
        if period in ("все", "все время"):
            period = "всё"
        if period not in PERIODS:
            await msg.reply_text(f"Выбери период: {cmd} неделя, {cmd} месяц или {cmd} всё время.")
            return
        send = query.edit_message_text if query else msg.reply_text
        if cmd == "/days":
            text, markup = day_list_page(self.store, self.cfg.names, category, period, today, page)
            await send(text, reply_markup=markup)
            return
        report = DiaryStats(self.store, period, today)
        pages = report.calendar_pages if cmd == "/chart" else 1
        page = min(page, pages - 1)
        markup = report_keyboard(cmd[1:], period, page, page + 1 < pages)
        summary = report.summary()
        if cmd == "/stats":
            await send(f"{summary}\n\nКалендарь: /chart {period}", reply_markup=markup)
            return
        async with self.chart_lock:
            photo = await asyncio.to_thread(report.chart, page)
        if query:
            media = InputMediaPhoto(media=photo, filename="diary.png", caption=summary)
            await query.edit_message_media(media=media, reply_markup=markup)
        else:
            await msg.reply_photo(photo=photo, filename="diary.png", caption=summary, reply_markup=markup)

    async def report_callback(self, update, context):
        query = update.callback_query
        msg = query.message
        if not msg or msg.chat.id != self.cfg.chat or query.from_user.id not in self.cfg.people:
            await query.answer("Доступно двум участникам группы.")
            return
        if isinstance(msg, InaccessibleMessage):
            await query.answer("Открой отчёт заново через /days, /stats или /chart.")
            return
        _, report, period, page = query.data.split(":")
        command = "/days" if report in DAY_LISTS else "/" + report
        await query.answer()
        try:
            await self.report(
                msg, command, period, datetime.now(timezone.utc).date(), query=query, page=int(page),
                category=report,
            )
        except BadRequest as exc:
            if "message is not modified" not in str(exc).casefold():
                raise

    async def send_photo(self, msg, row, caption):
        try:
            photo = row["file_id"]
            if not photo:
                response = await self.client.get(row["source"])
                response.raise_for_status()
                photo = BytesIO(response.content)
                photo.name = row["label"]
            sent = await msg.reply_photo(photo=photo, caption=caption)
            if not row["file_id"]:
                self.store.cache_photo(row["id"], sent.photo[-1].file_id)
        except (httpx.HTTPError, TelegramError) as exc:
            LOG.warning("Diary photo %d unavailable (%s)", row["id"], type(exc).__name__)
            await msg.reply_text(
                f"Не удалось отправить картинку №{row['id']}. Повторить: /kittens show {row['id']}"
            )

    async def reward(self, msg):
        row = self.store.random_photo()
        if row:
            await self.send_photo(msg, row, "За день без ссоры 😇")
        else:
            await msg.reply_text(
                "Коллекция пока пуста. Добавить картинку можно ответом /kittens add на фото."
            )

    async def kittens(self, msg, arg):
        parts = arg.split()
        action = parts[0].lower() if parts else "list"
        if action == "add" and len(parts) == 1:
            parent = msg.reply_to_message
            if not parent or not parent.photo:
                await msg.reply_text("Отправь /kittens add ответом на фото, которое хочешь добавить.")
                return
            number = self.store.add_photo(parent.photo[-1])
            await msg.reply_text(f"Фото в коллекции под №{number}.")
            return
        if action == "list" and len(parts) <= 2:
            raw = parts[1] if len(parts) == 2 else "1"
            if raw.isascii() and raw.isdigit() and 0 < len(raw) <= 9 and int(raw) > 0:
                page = int(raw)
                rows = self.store.photos((page - 1) * PAGE_SIZE, PAGE_SIZE + 1)
                lines = [f"№{r['id']} · {r['label']}" for r in rows[:PAGE_SIZE]]
                if len(rows) > PAGE_SIZE:
                    lines.append(f"Дальше: /kittens list {page + 1}")
                await msg.reply_text(
                    "\n".join(lines or ["На этой странице нет картинок."]) + "\n\n" + PHOTO_HELP
                )
                return
        if (
            action in ("show", "del")
            and len(parts) == 2
            and parts[1].isascii()
            and parts[1].isdigit()
            and len(parts[1]) <= 18
        ):
            number = int(parts[1])
            row = self.store.photo(number)
            if not row:
                await msg.reply_text("Картинки с таким номером нет. Список: /kittens")
            elif action == "show":
                await self.send_photo(msg, row, f"Картинка №{number}")
            else:
                self.store.remove_photo(number)
                await msg.reply_text(f"Картинка №{number} удалена из коллекции.")
            return
        await msg.reply_text(PHOTO_HELP)
