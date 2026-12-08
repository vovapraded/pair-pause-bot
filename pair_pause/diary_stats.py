import calendar
from datetime import date, timedelta
from io import BytesIO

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
COLORS = {1: "#efa99a", 0: "#badbce", None: "#e1e2e8"}
INK, MUTED, PAPER = "#272b38", "#555c70", "#fffcf8"


def fraction(count, total):
    percent = f"{100 * count / total:.1f}".removesuffix(".0").replace(".", ",")
    return f"{percent}% ({count} из {total})"


def month_index(day):
    return day.year * 12 + day.month - 1


class DiaryStats:
    def __init__(self, store, period, today):
        self.period = period
        days = PERIODS[period]
        self.start = today - timedelta(days=days - 1) if days else store.first_day(today)
        self.end = today
        self.days = (today - self.start).days + 1
        self.statuses = store.statuses(self.start, self.end)

    def summary(self):
        marked = len(self.statuses)
        quarrels = sum(self.statuses.values())
        marked_share = fraction(quarrels, marked) if marked else "пока нет отметок"
        return (
            f"Дневник · {self.start:%d.%m.%Y} — {self.end:%d.%m.%Y}\n"
            f"Дней со ссорой: {quarrels}\nДней без ссоры: {marked - quarrels}\n"
            f"Дней без отметки: {self.days - marked}\n\n"
            f"Доля дней со ссорой\nСреди всех дней — {fraction(quarrels, self.days)}\n"
            f"Среди отмеченных — {marked_share}"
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
        height = 2.85 if weekly else 1.65 + 2.95 * ((len(months) + columns - 1) // columns)
        fig = Figure(figsize=(width, height), dpi=135, facecolor=PAPER)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
        ax.axis("off")

        def text(x, y, value, size=12, color=INK, **options):
            ax.text(x, y, value, va="center", color=color, fontsize=size, **options)

        def cell(x, y, step, day, label):
            ax.add_patch(
                FancyBboxPatch(
                    (x + 0.035, y),
                    step - 0.07,
                    0.31,
                    boxstyle="round,pad=0.005,rounding_size=0.055",
                    facecolor=COLORS[self.statuses.get(day)],
                    edgecolor="none",
                )
            )
            text(x + step / 2, y + 0.155, label, ha="center")

        start, end = self.start, self.end
        if self.calendar_pages > 1:
            year, month = months[-1]
            start = max(start, date(*months[0], 1))
            end = min(end, date(year, month, calendar.monthrange(year, month)[1]))
        text(0.45, 0.39, "Календарь ссор", 23, weight="bold")
        text(0.45, 0.76, f"{start:%d.%m.%Y} — {end:%d.%m.%Y}", 12, MUTED)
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

        for i, (status, label) in enumerate(((1, "Была ссора"), (0, "Без ссоры"), (None, "Нет записи"))):
            x = 0.5 + i * (width - 0.8) / 3
            ax.add_patch(Circle((x, height - 0.32), 0.064, color=COLORS[status]))
            text(x + 0.13, height - 0.32, label, 11)
        out = BytesIO()
        FigureCanvasAgg(fig).print_png(out)
        out.seek(0)
        return out
