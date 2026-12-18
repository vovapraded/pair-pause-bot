"""Index first-person cues. Only the original message can serve as evidence."""

import re
from collections import defaultdict

PATTERNS = {
    "change": r"передумал[аи]?|расхотел[аи]?|разонравил\w*|перехотел[аи]?|отмен\w+|уже (?:есть|не|куп\w+|получ\w+)|купил[аи]?|подарили|заказал[аи]?|сбыл\w+",
    "dislike": r"не (?:хочу|люблю|нрав\w+|переношу|надо|нуж\w+)|ненавижу|терпеть не могу|меня раздражает",
    "wish": r"мечтаю|мечта[лют]\w*|моя мечта|хочу|хотел[аи]? бы|мне бы|мне хочется|хотелось бы|вишлист\w*|было бы здорово|давно ищу",
    "interest": r"обожаю|увлекаюсь|интересуюсь|занимаюсь|люблю|любим\w+|мне (?:очень |так )?(?:нрав\w+|интерес\w+)|фанат\w*|предпочитаю|в восторге",
    "event": r"годовщин\w*|день рожден\w*|юбилей\w*|экзамен\w*|выпускн\w*|свадьб\w*|отпуск\w*|переезд\w*|защит[ау] диплома",
    "plan": r"давай\w*|планир\w+|договорил\w*|собираюсь|обеща\w+|не забыть|надо бы|нам надо|сходим|поедем|забронирова\w*",
}
CUES = {kind: re.compile(r"\b(?:" + pattern + r")\b", re.I) for kind, pattern in PATTERNS.items()}
STRONG = re.compile(r"давно|мечт|вишлист|очень хочу|хотел[аи]? бы|обожаю|увлекаюсь|хобби", re.I)
NEGATIVE = re.compile(r"\b(?:не|перестал[аи]?)\s+(?:очень\s+)?(?:хочу|люблю|мечтаю|хотел[аи]? бы)\b", re.I)
PERSONAL_WISH = re.compile(
    r"\b(?:мечтаю|моя мечта|(?:давно|очень) хочу|хочу (?:себе|купить|попробовать)|мне бы хотелось)\b", re.I,
)
FOR_PARTNER = re.compile(
    r"\b(?:(?:подарить|подарю|советую|рекомендую)\s+тебе|"
    r"тебе\s+(?:подарить|подарю|советую|рекомендую|подойд[её]т|стоит попробовать)|"
    r"(?:ты|он|она|вы|они)\s+(?:бы\s+)?(?:не\s+)?(?:хотел[аи]?|хочешь|любишь|мечтал[аи]?)|"
    r"(?:не\s+)?хотел[аи]?\s+(?:бы\s+)?(?:ты|ли)|тебе\s+(?:бы\s+)?хотелось)\b", re.I,
)
PERSONAL_INTEREST = re.compile(
    r"\b(?:хочу|мечтаю|люблю|обожаю|увлекаюсь|занимаюсь|интересуюсь|предпочитаю|собираюсь|давно ищу|"
    r"хотела? бы|хотелось бы|я (?:бы |б )?(?:очень |давно )?(?:хотела?|мечтала?|фанат\w*|любитель\w*)|"
    r"мне (?:очень |так |давно )?(?:бы|нуж\w*|хочется|нрав\w*|интерес\w*)|"
    r"(?:мой|моя|мо[её]|мои) (?:мечта|любим\w*|хобби|вишлист\w*))\b", re.I,
)


def personal_statement(text, gender):
    """Reject likely questions to someone else even without a question mark."""
    if text.startswith("[Переслано] ") or "?" in text or "？" in text or FOR_PARTNER.search(text):
        return False
    if gender:
        other = "хотела" if gender == "мужской" else "хотел"
        if re.search(rf"\b{other}\b", text, re.I):
            return False
    return True


def is_update(text):
    return bool(CUES["change"].search(text) or CUES["dislike"].search(text) or NEGATIVE.search(text))


def personal_interests(rows):
    """Keep later changes available to the model, separate from positive evidence."""
    interests, updates = [], []
    for row in rows:
        if is_update(row["text"]):
            updates.append(row)
        elif PERSONAL_INTEREST.search(row["text"]):
            interests.append(row)
    return interests, updates


def signals(rows):
    for row in rows:
        text = row["text"]
        if not text:
            continue
        for kind, pattern in CUES.items():
            if pattern.search(text):
                if kind in ("wish", "interest") and NEGATIVE.search(text):
                    continue
                yield row["id"], kind, int(bool(STRONG.search(text))), text


def index_signals(db, rows):
    db.executemany(
        """INSERT OR IGNORE INTO personal_cues(id,kind,strong)
           SELECT id,?,? FROM history WHERE id=? AND text=?""",
        ((kind, strong, mid, text) for mid, kind, strong, text in signals(rows)),
    )


def spread(rows, limit):
    if len(rows) <= limit:
        return rows
    if limit == 1:
        return rows[:1]
    return [rows[i * (len(rows) - 1) // (limit - 1)] for i in range(limit)]


def memories(db, start, end, target, *, plans=False, genders=None):
    """Balance people and kinds, retaining earlier wishes alongside later updates."""
    groups = defaultdict(list)
    for row in db.execute(
        """SELECT h.*,c.kind,c.strong FROM personal_cues c JOIN searchable_history h ON h.id=c.id
           WHERE h.stamp>=? AND h.stamp<? ORDER BY h.stamp DESC,h.id DESC""", (start, end)
    ):
        if target in ("A", "B") and row["actor"] != target:
            continue
        # Older indexes also mark questions to the partner as strong wishes.
        if genders is not None and not personal_statement(row["text"], genders[row["actor"]]):
            continue
        groups[row["actor"], row["kind"]].append(dict(row))
    selected = {}
    budgets = {"wish": 10, "interest": 7, "dislike": 4, "event": 3, "plan": 12 if plans else 3}
    for (_, kind), rows in groups.items():
        if kind == "change":
            continue
        limit = budgets[kind]
        strong = [r for r in rows if r["strong"]]
        for r in [*spread(strong, limit), *rows[:limit // 2], *spread(rows, limit // 2)]:
            selected[r["id"]] = r
    # Retain related updates even if many unrelated purchases have happened since.
    topics = defaultdict(dict)
    for row in selected.values():
        for token in topic_keys(row["text"]):
            topics[row["actor"]][token] = row["stamp"]
    for (actor, kind), rows in groups.items():
        if kind not in ("change", "dislike"):
            continue
        related = [r for r in rows if any(
            key in topics[actor] and topics[actor][key] <= r["stamp"] for key in topic_keys(r["text"])
        )]
        for r in [*rows[:3], *related[:15]]:
            selected[r["id"]] = r
    return list(selected.values())


def topic_keys(text):
    return {
        w[:5] for w in re.findall(r"[а-яёa-z]{5,}", text.casefold())
        if w[:5] not in {"очень", "давно", "хотел", "тебе", "себе", "только", "сегод", "тепер", "вообщ"}
    }


def gift_wishes(db, start, end, actor, gender):
    """Look beyond the model sample, checking later changes before each wish."""
    changed = set()
    for row in db.execute(
        """SELECT h.* FROM searchable_history h WHERE h.id IN (SELECT id FROM personal_cues)
           AND h.actor=? AND h.stamp>=? AND h.stamp<? ORDER BY h.stamp DESC,h.id DESC""",
        (actor, start, end),
    ):
        text = row["text"]
        if not personal_statement(text, gender):
            continue
        if is_update(text):
            changed.update(topic_keys(text))
            continue
        if len(text) > 340 or re.search(r"\b(?:тебе|тебя|ему|ей|вам|подарить)\b", text, re.I):
            continue
        if PERSONAL_WISH.search(text) and not changed.intersection(topic_keys(text)):
            yield dict(row)
