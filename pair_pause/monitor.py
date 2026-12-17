"""Independent Linux/systemd monitor. Only sends messages, never polls Telegram."""

import logging
import os
import subprocess
import time
from pathlib import Path

import httpx

from .alerts import enqueue

LOG = logging.getLogger(__name__)
CHECK_SECONDS = 30


def counters(path, *keys):
    result = {}
    with path.open() as stream:
        for line in stream:
            fields = line.split()
            name = fields[0].rstrip(":")
            if name in keys:
                result[name] = int(fields[1])
    return result


class Health:
    def __init__(self, data, proc=Path("/proc")):
        self.data, self.proc = data, proc
        self.cpu = self.oom = self.restarts = None
        self.busy = self.inactive = 0
        self.active = set()

    def resources(self):
        memory = counters(self.proc / "meminfo", "MemAvailable", "MemTotal")
        free = memory["MemAvailable"]
        if free * 10 < memory["MemTotal"]:
            yield "ram", f"На ВМ осталось {free // 1024} МБ оперативной памяти"

        disk = os.statvfs(self.data)
        if disk.f_bavail * 10 < disk.f_blocks:
            mb = disk.f_bavail * disk.f_frsize // (1024 * 1024)
            yield "disk", f"На диске с базой осталось {mb} МБ"
        if disk.f_files and disk.f_favail * 20 < disk.f_files:
            yield "inodes", "На диске ВМ осталось меньше 5% свободных inode"

        kills = counters(self.proc / "vmstat", "oom_kill")["oom_kill"]
        if self.oom is not None and kills > self.oom:
            yield "oom", "На ВМ процесс завершён из-за нехватки памяти (OOM)"
        self.oom = kills

        with (self.proc / "stat").open() as stream:
            ticks = list(map(int, stream.readline().split()[1:9]))
        # Exclude guest time (already counted) and treat idle and I/O wait as idle.
        total, idle = sum(ticks), ticks[3] + ticks[4]
        if self.cpu is not None and total > self.cpu[0]:
            usage = 100 * (1 - (idle - self.cpu[1]) / (total - self.cpu[0]))
            self.busy = self.busy + 1 if usage >= 90 else 0
            if self.busy >= 2:
                yield "cpu", f"CPU на ВМ — {usage:.0f}% (минуту выше нормы)"
        self.cpu = total, idle

    def service(self):
        result = subprocess.run(
            ["systemctl", "show", "pair-pause.service", "-p", "ActiveState,NRestarts,Result"],
            check=True, timeout=5, capture_output=True, text=True,
        )
        state = dict(line.split("=", 1) for line in result.stdout.splitlines())
        restarts = int(state["NRestarts"])
        self.inactive = self.inactive + 1 if state["ActiveState"] != "active" else 0
        if state["Result"] == "oom-kill":
            yield "service", "Бот остановлен из-за нехватки памяти (OOM)."
        elif state["Result"] != "success" or state["ActiveState"] == "failed":
            yield "service", "Служба бота аварийно завершилась"
        elif self.inactive >= 2:
            yield "service", "Служба бота не работает."
        elif self.restarts is not None and restarts > self.restarts:
            yield "restart", "Бот перезапустился после сбоя"
        self.restarts = restarts

    def changes(self):
        current = set()
        for check in (self.resources, self.service):
            try:
                for key, text in check():
                    if key not in self.active:
                        yield text
                    if key not in ("oom", "restart"):
                        current.add(key)
            except (OSError, subprocess.SubprocessError, KeyError, ValueError, IndexError) as exc:
                current.add(check.__name__)
                if check.__name__ not in self.active:
                    yield f"Сбой проверки ВМ — {type(exc).__name__}"
        self.active = current


def deliver(path, token, recipient):
    """Remove only confirmed deliveries. Return seconds until the next attempt."""
    if recipient <= 0 or not token:
        raise ValueError("Check private recipient and Telegram configuration")
    try:
        response = httpx.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": recipient, "text": "⚠️ " + path.name.partition(" ")[2]},
            timeout=8,
        )
        body = response.json()
        if not response.is_success or body.get("ok") is not True:
            LOG.warning("Private alert rejected (HTTP %d)", response.status_code)
            return max(1, int(body.get("parameters", {}).get("retry_after", 60)))
    except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
        LOG.warning("Private alert not confirmed (%s)", type(exc).__name__)
        return 60
    path.unlink(missing_ok=True)
    LOG.info("Private alert delivered")
    return 1


def main():
    logging.basicConfig(level=logging.WARNING)
    LOG.setLevel(logging.INFO)
    directory = Path(os.environ["RUNTIME_DIRECTORY"])
    token, recipient = os.environ["TELEGRAM_BOT_TOKEN"], int(os.environ["PERSON_B_ID"])
    health = Health(Path(os.environ["DATABASE_PATH"]).parent)
    check_at = send_at = 0
    while True:
        now = time.monotonic()
        if now >= check_at:
            for text in health.changes():
                enqueue(directory, text)
            check_at = now + CHECK_SECONDS
        if now >= send_at:
            path = min(directory.glob("[0-9]* *"), default=None)
            if path:
                delay = deliver(path, token, recipient)
                send_at = time.monotonic() + delay
        time.sleep(1)


if __name__ == "__main__":
    main()
