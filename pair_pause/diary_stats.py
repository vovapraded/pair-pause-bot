import calendar
from collections import Counter
from datetime import date, timedelta
from io import BytesIO

from .diary_store import DayStatus

PERIODS = {"неделя": 7, "месяц": 30, "всё": None}
MONTHS_PER_PAGE = 4
MONTHS = (
    "Январь",
    "Февраль",
    "Март",
    "Апрель",
    "Май",
    "Июнь",
    "Июль",
    "Август",
    "Сентябрь",
    "Октябрь",
    "Ноябрь",
    "Декабрь",
)
WEEKDAYS = ("пн", "вт", "ср", "чт", "пт", "сб", "вс")
INK, MUTED, PAPER = "#272b38", "#555c70", "#fffcf8"
COLORS = {
    DayStatus.QUARREL: "#efa99a",
    DayStatus.PEACEFUL: "#badbce",
    DayStatus.LOW_CONTACT: "#cacfda",
    None: PAPER,
}


def fraction(count, total):
    percent = f"{100 * count / total:.1f}".removesuffix(".0").replace(".", ",")
    return f"{percent}% ({count} из {total})"


def month_index(day):
    return day.year * 12 + day.month - 1


def period_start(store, period, today):
    days = PERIODS[period]
    return today - timedelta(days=days - 1) if days else store.first_day(today)


class DiaryStats:
    def __init__(self, store, period, today):
        self.period = period
        self.start = period_start(store, period, today)
        self.end = today
        self.days = (today - self.start).days + 1
        self.statuses = store.statuses(self.start, self.end)

    def summary(self):
        counts = Counter(self.statuses.values())
        quarrels = counts[DayStatus.QUARREL]
        peaceful = counts[DayStatus.PEACEFUL]
        contact_days = quarrels + peaceful
        contact_share = fraction(quarrels, contact_days) if contact_days else "пока нет дней с общением"
        return (
            f"Дневник · {self.start:%d.%m.%Y} — {self.end:%d.%m.%Y} (UTC)\n"
            f"Дней со ссорой: {quarrels}\nДней без ссоры: {peaceful}\n"
            f"Почти не общались: {counts[DayStatus.LOW_CONTACT]}\n"
            f"Дней без отметки: {self.days - len(self.statuses)}\n\n"
            f"Доля дней со ссорой\nСреди всех дней — {fraction(quarrels, self.days)}\n"
            f"Среди дней с общением — {contact_share}"
        )

    @property
    def calendar_pages(self):
        return 1 + (month_index(self.end) - month_index(self.start)) // MONTHS_PER_PAGE

    def calendar_months(self, page):
        # Page zero shows the most recent months. Earlier pages remain reachable.
        last = month_index(self.end) - page * MONTHS_PER_PAGE
        first = max(month_index(self.start), last - MONTHS_PER_PAGE + 1)
        return [(index // 12, index % 12 + 1) for index in range(first, last + 1)]

    def chart(self, page=0):
        # Import Matplotlib only in the chart worker.
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Circle, FancyBboxPatch

        months = self.calendar_months(page)
        weekly = self.period == "неделя"
        columns = 1 if weekly else min(len(months), 2)
        width = 8.0 if columns == 2 or weekly else 6.3
        height = 3.17 if weekly else 1.97 + 2.95 * ((len(months) + columns - 1) // columns)
        fig = Figure(figsize=(width, height), dpi=135, facecolor=PAPER)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
        ax.axis("off")

        def text(x, y, value, size=12, color=INK, **options):
            ax.text(x, y, value, va="center", color=color, fontsize=size, **options)

        def cell(x, y, step, day, label):
            status = self.statuses.get(day)
            ax.add_patch(
                FancyBboxPatch(
                    (x + 0.035, y),
                    step - 0.07,
                    0.31,
                    boxstyle="round,pad=0.005,rounding_size=0.055",
                    facecolor=COLORS[status],
                    edgecolor=MUTED if status is None else "none",
                    linewidth=0.7,
                )
            )
            text(x + step / 2, y + 0.155, label, ha="center")

        start, end = self.start, self.end
        if self.calendar_pages > 1:
            year, month = months[-1]
            start = max(start, date(*months[0], 1))
            end = min(end, date(year, month, calendar.monthrange(year, month)[1]))
        text(0.45, 0.39, "Календарь ссор", 23, weight="bold")
        text(0.45, 0.76, f"{start:%d.%m.%Y} — {end:%d.%m.%Y} (UTC)", 12, MUTED)
        gap = 0.38
        panel_width = (width - 0.9 - gap * (columns - 1)) / columns
        step = panel_width / 7
        if weekly:
            for i in range(7):
                day = start + timedelta(days=i)
                x = 0.45 + i * step
                text(x + step / 2, 1.27, WEEKDAYS[day.weekday()], 11, MUTED, ha="center")
                cell(x, 1.54, step, day, day.strftime("%d.%m"))
        else:
            for i, (year, month) in enumerate(months):
                left = 0.45 + (i % columns) * (panel_width + gap)
                top = 1.19 + (i // columns) * 2.95
                title = MONTHS[month - 1]
                if self.start.year != self.end.year:
                    title += f" {year}"
                text(left, top, title, 15, weight="bold")
                for col, weekday in enumerate(WEEKDAYS):
                    text(left + (col + 0.5) * step, top + 0.37, weekday, 10, MUTED, ha="center")
                first_weekday, days_in_month = calendar.monthrange(year, month)
                for number in range(1, days_in_month + 1):
                    day = date(year, month, number)
                    if start <= day <= end:
                        row, col = divmod(first_weekday + number - 1, 7)
                        cell(left + col * step, top + 0.55 + row * 0.365, step, day, str(number))

        legend = (
            (DayStatus.QUARREL, "Была ссора"),
            (DayStatus.PEACEFUL, "Без ссоры"),
            (DayStatus.LOW_CONTACT, "Почти не общались"),
            (None, "Нет записи"),
        )
        for i, (status, label) in enumerate(legend):
            x = 0.5 + (i % 2) * (width - 0.8) / 2
            y = height - 0.64 + (i // 2) * 0.32
            ax.add_patch(
                Circle(
                    (x, y),
                    0.064,
                    facecolor=COLORS[status],
                    edgecolor=MUTED if status is None else "none",
                    linewidth=0.7,
                )
            )
            text(x + 0.13, y, label, 11)
        out = BytesIO()
        FigureCanvasAgg(fig).print_png(out)
        out.seek(0)
        return out
