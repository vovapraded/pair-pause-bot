"""Local, reproducible statistics. Message timestamps are not a call log."""

import html
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta

from .dialogue import source_id
from .profiles import spread

CALL = re.compile(r"\b(?:созв[ао]н\w*|(?:пере|по|до|видео)?звон\w*|(?:набер|набир)\w*|трубк\w*|фейстайм\w*|facetime)\b")
ZOOM = re.compile(
    r"""(?<![\w/=&])https://yandex\.zoom\.us/j/[0-9]+/?(?=$|[\s?#)\]}>»"']|[.,:;!](?:\s|$))""", re.I
)
CALL_WINDOW = 45 * 60
EXCLUDE = re.compile(
    r"\b(?:не|нет|нельзя|сорвал\w*|пропуст\w*|пропущ\w*|отмен\w*|без|если|вчера|завтра|"
    r"мам\w*|пап\w*|коллег\w*|рабоч\w*|клиент\w*|начальн\w*|врач\w*|родител\w*|"
    r"чтобы?|давай\w*|предлагаю|будем|потом|могли|бы|может|хочу|хотел\w*)\b|"
    r"\b(?:с|со) (?!тобой\b|вами\b|утра\b)[а-яё]+|\?"
)
STARTED = re.compile(
    r"\b(?:(?:мы |уже )?созвонились|созвонил[аи]сь с тобой|мы (?:уже )?(?:в звонке|на созвоне)|"
    r"я (?:уже )?в звонке|ты (?:уже )?взял[а]? трубку|(?:взял[а]?|поднял[а]?) трубку|"
    r"начал[иасья]* (?:наш )?(?:видео)?(?:звонок|созвон))\b"
)
AFTER = re.compile(
    r"\b(?:спасибо (?:тебе )?за (?:наш |этот |приятный |долгий )?(?:созвон|звонок)|"
    r"после нашего созвона|закончили созвон|рад[аы]?,? что (?:мы )?созвонились|"
    r"приятно было (?:с тобой )?созвониться)\b"
)
DIAL = re.compile(r"^(?:я |я тебе |тебе |уже |сейчас |щас |вс[её] )*(?:набираю|звоню|перезваниваю)(?: тебе)?[ .!❤️]*$")
CLOCK = re.compile(r"\b(?:в|с|около)\s*([01]?\d|2[0-3])(?:[:.]([0-5]\d))?(?![:.]\d)\b")
PROPOSAL = re.compile(
    r"\b(?:созвонимся|созвониться|созваниваемся|созваниваться|позвонить|позвонишь|набери|"
    r"(?:давай|го|можем|хочешь|можно|сейчас|щас) (?:на )?созвон)\b|^созвон[?! ]*$"
)
DEFERRED = re.compile(
    r"\b(?:не|нет|потом|завтра|через|позже|попозже|после|до|вечером|утром|когда|"
    r"минут\w*|час\w*|отмен\w*|устал\w*|занят\w*|сможем позже|неудобно|работ\w*|"
    r"мам\w*|пап\w*|друз\w*|коллег\w*)\b|\b(?:с|со) (?!тобой\b)[а-яё]+"
)
ACCEPT = re.compile(
    r"^(?:да+|давай+|го+|ок(?:ей)?|ага+|хорошо|конечно|готова?|сейчас|щас|могу|можно|набирай|звони)\b"
)
CONFLICT = re.compile(
    r"\b(?:ссор\w*|поссор\w*|ругаем\w*|поруг\w*|конфликт\w*|обид\w*|извини\w*|злишь\w*|"
    r"мне больно|меня задел\w*|ты опять|ты никогда|не слышишь|не понимаешь|претензи\w*)\b", re.I
)
TOPICS = {
    "звонки": CALL,
    "ответы и ожидание": re.compile(r"\b(?:игнор\w*|молч\w*|ответи\w*|отвеча\w*|жду|ждал[аи]?|прочита\w*)\b"),
    "время и планы": re.compile(r"\b(?:опозд\w*|перенос\w*|перенес\w*|план\w*|предупре\w*|договор\w*|отмен\w*)\b"),
    "работа и учёба": re.compile(r"\b(?:работ\w*|уч[её]б\w*|экзамен\w*|дедлайн\w*|универ\w*)\b"),
    "деньги": re.compile(r"\b(?:деньг\w*|зарплат\w*|бюджет\w*|потрат\w*|дорого|расход\w*)\b"),
    "доверие": re.compile(r"\b(?:ревну\w*|ревност\w*|обман\w*|довер\w*|соврал\w*|вр[её]шь)\b"),
}


def link(cfg, mid, when):
    group = str(cfg.chat)
    label = when.strftime("%d.%m %H:%M")
    if source := source_id(mid):
        return f"архив {source} · {label}"
    return f'<a href="https://t.me/c/{group[4:]}/{mid}">{label}</a>' if group.startswith("-100") else label


def conversations(rows):
    """Keep local reply sequences separate while scanning the pair's combined timeline."""
    chats = defaultdict(list)
    for row in rows:
        chats[source_id(row["id"])].append(row)
    return chats


def histogram(hours):
    counts = Counter(hours)
    return ", ".join(f"{hour:02d}–{(hour + 1) % 24:02d} ч ({n})" for hour, n in counts.most_common(4))


def agreed_now(rows, i, text):
    """Look for a nearby positive reply followed by a gap. Neither proves a call."""
    if not PROPOSAL.search(text) or DEFERRED.search(text) or CLOCK.search(text):
        return None
    proposal = rows[i]
    accepted = None
    for j in range(i + 1, min(i + 10, len(rows) - 1)):
        row = rows[j]
        if row["stamp"] - proposal["stamp"] > 7 * 60:
            break
        reply = row["text"].strip().casefold()
        if DEFERRED.search(reply) or CLOCK.search(reply):
            return None
        if row["actor"] != proposal["actor"] and ACCEPT.match(reply) and "?" not in reply:
            accepted = row
        gap = rows[j + 1]["stamp"] - row["stamp"]
        if gap >= 300:
            return accepted if gap <= 3 * 3600 else None
    return None


def call_report(rows, cfg):
    mentions = 0
    events, attempts, agreements = [], [], []
    chats = conversations(rows)
    positions = Counter()
    last_attempt = {}
    for row in rows:
        source = source_id(row["id"])
        i = positions[source]
        positions[source] += 1
        text = " ".join(row["text"].lower().split())
        zoom = bool(ZOOM.search(text))
        if not zoom and not CALL.search(text):
            continue
        mentions += 1
        stamp = row["stamp"]
        when = datetime.fromtimestamp(stamp, cfg.zone)
        if zoom:
            hour, explicit = when.hour, None
        else:
            accepted = agreed_now(chats[source], i, text)
            if accepted and (not agreements or accepted["stamp"] - agreements[-1]["stamp"] > CALL_WINDOW):
                agreements.append(accepted)
            if EXCLUDE.search(text):
                continue
            if DIAL.fullmatch(text):
                attempts.append(when)
                last_attempt[source] = when
                continue
            if not (STARTED.search(text) or AFTER.search(text)):
                continue
            explicit = CLOCK.search(text) if STARTED.search(text) else None
            hour = int(explicit[1]) if explicit else None
            if hour is not None and 1 <= hour < 12 and "вечера" in text:
                hour += 12
            if hour is None and not AFTER.search(text) and re.search(r"\b(?:сейчас|только что|уже|в звонке|трубку)\b", text):
                hour = when.hour
        if events and stamp - events[-1]["last"] <= CALL_WINDOW:
            event = events[-1]
            event["last"] = stamp
            # The first invitation takes precedence over nearby text and re-sent links.
            if not event["zoom"] and hour is not None and (zoom or explicit or event["hour"] is None):
                event.update(hour=hour, id=row["id"], when=when, zoom=zoom)
            continue
        attempt = last_attempt.get(source)
        if hour is None and attempt and 0 <= stamp - attempt.timestamp() <= CALL_WINDOW:
            hour = attempt.hour
        events.append(dict(id=row["id"], when=when, first=stamp, last=stamp, hour=hour, zoom=zoom))

    hours = [e["hour"] for e in events if e["hour"] is not None]
    proxies = [r for r in agreements if not any(
        e["first"] - CALL_WINDOW <= r["stamp"] <= e["last"] + CALL_WINDOW for e in events
    )]
    approximate = [datetime.fromtimestamp(r["stamp"], cfg.zone).hour for r in proxies]
    if hours:
        result = "Оценка времени созвонов по переписке — " + histogram(hours) + "."
        if len(hours) < 3 or max(Counter(hours).values()) == 1:
            result += " Устойчивого привычного времени по этим данным не видно."
        if invitations := sum(e["zoom"] for e in events):
            result += f"\nЗа начало созвона принимаю время отправки первой ссылки Zoom в эпизоде. Таких эпизодов — {invitations}."
    elif not approximate:
        result = "Надёжно определить обычное время созвонов по переписке не получилось."
    else:
        result = "Точного времени звонков нет. Ориентир по договорённостям созвониться сразу"
    if approximate:
        if hours:
            result += "\nОтдельно договорённости созвониться сразу"
        result += (
            f" — {histogram(approximate)}. Таких эпизодов — {len(proxies)}. "
            "После согласия в чате была пауза от 5 минут до 3 часов. Это не доказывает, что звонок состоялся."
        )
    result += (
        f"\nПросмотрено сообщений — {len(rows)}, упоминаний — {mentions}. "
        f"Похожих на состоявшийся разговор эпизодов — {len(events)}, с оценкой времени — {len(hours)}."
    )
    if attempts:
        result += f"\nОтдельно реплики о наборе номера — {histogram(t.hour for t in attempts)}. Это ещё не подтверждение разговора."
    result += (
        f"\n<i>Время по {html.escape(cfg.zone.key)}. Системных записей звонков нет. "
        "Одного предложения созвониться недостаточно.</i>"
    )
    examples = [(e["id"], e["when"]) for e in events if e["hour"] is not None]
    if not examples:
        examples = [(r["id"], datetime.fromtimestamp(r["stamp"], cfg.zone)) for r in proxies]
    if examples:
        result += "\nПримеры — " + ", ".join(link(cfg, *pair) for pair in spread(examples, 3))
    return result


def activity(rows, cfg, term=None):
    if term:
        pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.I)
        rows = [row for row in rows if pattern.search(row["text"])]
        header = f"Сообщений с фразой «{html.escape(term)}» — {len(rows)}."
    else:
        header = f"Всего сообщений — {len(rows)}."
    if not rows:
        return header
    times = [datetime.fromtimestamp(r["stamp"], cfg.zone) for r in rows]
    counts = Counter(r["actor"] for r in rows)
    people = ", ".join(f"{html.escape(name)} — {counts[k]}" for k, name in zip("AB", cfg.names, strict=True))
    return (
        f"{header} {people}.\nДней с такими сообщениями — {len({t.date() for t in times})}."
        f"\nЧаще всего писали в эти часы ({html.escape(cfg.zone.key)}) — {histogram(t.hour for t in times)}."
    )


def activity_comparison(metrics, names):
    """Compare calendar days, including silent ones, using the full message counts."""
    lines = ["<b>Активность в переписке</b>"]
    rates = []
    for part in metrics:
        lo, hi = (date.fromisoformat(part[key]) for key in ("start", "end"))
        rates.append(part["messages"] / ((hi - lo).days + 1))
        authors = ", ".join(
            f"{html.escape(name)} — {part['by_author'].get(role, 0)}" for role, name in names.items()
        )
        dates = f"{lo:%d.%m.%Y}" if lo == hi else f"{lo:%d.%m.%Y}–{hi:%d.%m.%Y}"
        lines.append(f"{dates} · сообщений — {part['messages']} ({authors}).")
    if len(rates) < 2 or not all(rates):
        lines.append("Для сравнения нужны сообщения в обеих частях периода.")
    else:
        before, after = rates
        change = (after / before - 1) * 100
        direction = "больше" if change > 0 else "меньше"
        delta = f"на {abs(change):.1f}% {direction}" if abs(change) >= 0.05 else "примерно столько же"
        daily = " → ".join(f"{r:.2f}".rstrip("0").rstrip(".") for r in rates)
        rates_text = f"{daily} ({delta})".replace(".", ",")
        lines.append(f"В среднем за день — {rates_text}.")
    return "\n".join(lines)


def relationship_context(db, rows, start, end, zone, conflicts, *, days=(None, None)):
    """Calculate metrics over all turns. Use time-stratified windows for interpretation."""
    first = days[0] or datetime.fromtimestamp(rows[0]["stamp"], zone).date()
    last = days[1] or datetime.fromtimestamp(rows[-1]["stamp"], zone).date()
    middle = first + timedelta(days=((last - first).days + 1) // 2)
    metrics = []
    samples = {}
    episodes = []
    topics = Counter()
    for row in rows:
        if conflicts and CONFLICT.search(row["text"]) and (
            not episodes or row["stamp"] - episodes[-1]["stamp"] > 3600
        ):
            episodes.append(row)
            nearby = " ".join(
                r["text"].casefold()
                for r in db.history_context(row["id"], start, end, radius=6, window_seconds=15 * 60)
            )
            topics.update(topic for topic, pattern in TOPICS.items() if pattern.search(nearby))
    for lo, hi in ([(first, last)] if first == last else [(first, middle - timedelta(days=1)), (middle, last)]):
        part = [r for r in rows if lo <= datetime.fromtimestamp(r["stamp"], zone).date() <= hi]
        counts = Counter(row["actor"] for row in part)
        metrics.append(dict(
            start=lo.isoformat(), end=hi.isoformat(), messages=len(part), by_author=dict(counts),
            per_day=round(len(part) / ((hi - lo).days + 1), 1),
        ))
        for r in spread(part, 4 if conflicts else 12):
            samples.update((m["id"], m) for m in db.history_context(r["id"], start, end, radius=2))
    for r in spread(episodes, 18):
        samples.update((m["id"], m) for m in db.history_context(r["id"], start, end, radius=3))
    context = ""
    if conflicts and episodes:
        context = f"Фрагментов с признаками разногласий — {len(episodes)}."
        if topics:
            labels = ", ".join(f"{label} ({n})" for label, n in topics.most_common(3))
            context += f" Темы рядом с такими репликами — {labels}. Совпадение по теме не доказывает причину."
    return metrics, list(samples.values()), context
