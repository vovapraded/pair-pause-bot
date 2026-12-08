from datetime import timedelta
from io import BytesIO
from math import ceil

PERIODS = {"неделя": 7, "месяц": 30, "всё": None}
LABELS = ("Без ссоры", "Была ссора", "Нет отметки")
COLORS = ("#358774", "#c65c47", "#dce1e6")


class DiaryStats:
    def __init__(self, store, period, today):
        days = PERIODS[period]
        self.start = today - timedelta(days=days - 1) if days else store.first_day(today)
        self.end = today
        self.days = (today - self.start).days + 1
        self.statuses = store.statuses(self.start, self.end)

    def summary(self):
        marked = len(self.statuses)
        quarrels = sum(self.statuses.values())
        text = (
            f"Дневник · {self.start:%d.%m.%Y} — {self.end:%d.%m.%Y}\n"
            f"Дней со ссорой: {quarrels}\nДней без ссоры: {marked - quarrels}\n"
            f"Дней без отметки: {self.days - marked}"
        )
        if marked:
            text += f"\nСо ссорой — {quarrels / marked:.0%} отмеченных дней."
        return text

    def chart(self):
        # Import the renderer on demand, in the chart worker.
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator

        width = ceil(self.days / 32)
        starts = list(range(0, self.days, width))
        unknown = [min(width, self.days - offset) for offset in starts]
        counts = [[0] * len(starts), [0] * len(starts), unknown]
        for day, status in self.statuses.items():
            bucket = (day - self.start).days // width
            counts[status][bucket] += 1
            unknown[bucket] -= 1

        fig = Figure(figsize=(8, 4), dpi=140, layout="constrained")
        ax = fig.subplots()
        bottom = [0] * len(starts)
        for label, color, values in zip(LABELS, COLORS, counts, strict=True):
            ax.bar(range(len(starts)), values, bottom=bottom, color=color, label=label, width=0.80)
            bottom = [a + b for a, b in zip(bottom, values, strict=True)]
        ticks = list(range(0, len(starts), ceil(len(starts) / 8)))
        ax.set_xticks(ticks, [(self.start + timedelta(days=starts[i])).strftime("%d.%m") for i in ticks])
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(0, max(bottom) * 1.12)
        ax.set_ylabel("Дни")
        if width > 1:
            ax.set_xlabel(f"Начало интервала · по {width} дн.")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        fig.suptitle(f"Дневник ссор · {self.start:%d.%m.%Y} — {self.end:%d.%m.%Y}", fontsize=15)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
        out = BytesIO()
        FigureCanvasAgg(fig).print_png(out)
        out.seek(0)
        return out
