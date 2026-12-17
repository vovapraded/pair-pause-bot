import os
import re
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo


def telegram_username(role):
    value = os.getenv(f"PERSON_{role}_USERNAME", "").strip()
    if not value:
        return ""
    if not re.fullmatch(r"@?[a-zA-Z0-9_]{1,32}", value):
        raise ValueError(f"Проверьте PERSON_{role}_USERNAME.")
    return "@" + value.removeprefix("@")


def mentioned_roles(cfg, text):
    """Aliases help interpret text. Only Config.author authenticates the sender."""
    handles = getattr(cfg, "usernames", ("", ""))
    if "@" not in text or not any(handles):
        return {}
    mentions = {m.casefold() for m in re.findall(r"(?<![\w@])@[a-zA-Z0-9_]+(?!\w)", text)}
    return {role: nick for role, nick in zip("AB", handles, strict=True) if nick.casefold() in mentions}


def participant_gender(name):
    """Follow the configured nickname, even if the roles swap or a label includes emoji."""
    label = re.sub(r"^\W+|\W+$", "", name.casefold())
    return {"котик": "мужской", "солнышко": "женский"}.get(label)


def participant_references(cfg, text):
    """Resolve whole words and handles, always relative to the configured roles."""
    forms = {
        "котик": r"котик(?:а|у|ом|е)?",
        "солнышко": r"солнышк(?:о|а|у|ом|е)",
    }
    found = mentioned_roles(cfg, text)
    for role, name in zip("AB", cfg.names, strict=True):
        pattern = forms.get(name.casefold(), re.escape(name))
        match = re.search(rf"(?<![\w@]){pattern}(?!\w)", text, re.I)
        if match:
            found[role] = match[0]
    return found


@dataclass(frozen=True)
class Config:
    chat: int
    people: tuple[int, int]
    names: tuple[str, str]
    zone: ZoneInfo
    path: Path
    pause: int
    token: str
    ai_key: str
    ai_url: str
    model: str
    account: str = ""
    analytics_key: str = ""
    semantic_search: bool = False
    usernames: tuple[str, str] = ("", "")
    speech_recognition: bool = False

    @classmethod
    def load(cls, *, telegram: bool = True):
        people = int(os.environ["PERSON_A_ID"]), int(os.environ["PERSON_B_ID"])
        chat = int(os.environ["GROUP_ID"])
        pause = int(os.getenv("PAUSE_MINUTES", "5"))
        if min(people) <= 0 or people[0] == people[1] or chat >= 0 or not 1 <= pause <= 60:
            raise ValueError("Проверьте GROUP_ID, два разных ID участников и PAUSE_MINUTES (1–60).")
        account = os.environ["CF_ACCOUNT_ID"]
        if len(account) != 32 or any(c not in "0123456789abcdefABCDEF" for c in account):
            raise ValueError("CF_ACCOUNT_ID должен состоять из 32 шестнадцатеричных символов.")
        usernames = (telegram_username("A"), telegram_username("B"))
        if usernames[0] and usernames[0].casefold() == usernames[1].casefold():
            raise ValueError("У участников должны быть разные Telegram-ники.")
        return cls(
            chat,
            people,
            (os.getenv("PERSON_A_LABEL") or "Солнышко", os.getenv("PERSON_B_LABEL") or "Котик"),
            ZoneInfo(os.getenv("BOT_TIMEZONE", "Europe/Moscow")),
            Path(os.getenv("DATABASE_PATH", "data/pair.sqlite3")),
            pause,
            os.environ["TELEGRAM_BOT_TOKEN"] if telegram else "",
            os.environ["CF_API_TOKEN"],
            f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1/chat/completions",
            "@cf/google/gemma-4-26b-a4b-it",
            account,
            os.getenv("CF_ANALYTICS_TOKEN", ""),
            os.getenv("SEMANTIC_SEARCH") == "1",
            usernames,
            os.getenv("SPEECH_RECOGNITION") == "1",
        )

    def author(self, user_id: int) -> str | None:
        return dict(zip(self.people, ("A", "B"), strict=True)).get(user_id)
