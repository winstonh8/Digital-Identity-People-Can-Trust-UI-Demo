"""A plain-English, numbered log of what the backend is doing (NotMarkedIgnore).

Each step is written three ways at once:
  - appended to a text file in NotMarkedIgnore/run_logs/ (kept after the run),
  - printed to the terminal,
  - kept in memory so the live viewer page can show it.

Privacy: callers never pass the photo, the birth date, the HMAC key or the
credential signature, and IDs are shortened to their first 6 characters.
"""

import textwrap
import threading
import time
from datetime import datetime
from pathlib import Path

LABELS = {
    "server": "SERVER",
    "verify": "AGE CHECK",
    "credential": "CREDENTIAL",
    "session": "PLAY SESSION",
    "action": "CLICK / BET",
    "model": "MODEL",
    "stop": "STOPPED",
    "wipe": "WIPED",
    "rejected": "REJECTED",
}

WIDTH = 92

HEADER = """\
Safebet backend: step-by-step log
=================================
Started {started}

Every numbered step below is something the backend did, with a plain-English
explanation of what happened and why. Short one-line steps are single clicks
or bets; the longer ones are the important moments.

Left out on purpose: the licence photo, the birth date, the session's private
HMAC key and the credential's signature. IDs are cut to their first 6 characters,
so "check 3fA9xQ" is one age check and "session 81c0d2" is one play session.

"""


def short(value):
    """First 6 characters of an ID, enough to follow it through the log."""
    return str(value)[:6] if value else "none"


def _elapsed(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"+{minutes}m {seconds:02d}s"


class StepLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        self.steps = []
        self._lock = threading.Lock()
        self.path.write_text(HEADER.format(started=datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                             encoding="utf-8")

    def add(self, category, title, explanation="", details=None, ref=None, minor=False):
        """Record one step. ``minor`` steps (single clicks/bets) are one line long."""
        with self._lock:
            step = {
                "n": len(self.steps) + 1,
                "clock": datetime.now().strftime("%H:%M:%S"),
                "elapsed": _elapsed(time.time() - self.started),
                "category": category,
                "label": LABELS[category],
                "title": title,
                "explanation": explanation,
                "details": list(details or []),
                "ref": ref,
                "minor": minor,
            }
            self.steps.append(step)
            text = self._format(step)
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(text)
        print(text, end="", flush=True)
        return step

    def since(self, count):
        """Steps after the first ``count`` (what the viewer has not seen yet)."""
        with self._lock:
            return self.steps[count:]

    @staticmethod
    def _format(step):
        ref = f"  [{step['ref']}]" if step["ref"] else ""
        head = f"#{step['n']:04d}  {step['clock']}  ({step['elapsed']})  {step['label']}{ref}"
        if step["minor"]:
            return f"{head}  {step['title']}\n"
        lines = [head, "    " + step["title"].upper()]
        if step["explanation"]:
            lines += textwrap.wrap(step["explanation"], WIDTH, initial_indent="    ",
                                   subsequent_indent="    ")
        for detail in step["details"]:
            lines += textwrap.wrap(detail, WIDTH, initial_indent="      - ",
                                   subsequent_indent="        ")
        return "\n" + "\n".join(lines) + "\n\n"
