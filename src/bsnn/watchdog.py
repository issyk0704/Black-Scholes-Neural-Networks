"""The watchdog for bsnn-data's two daily jobs.

cron-job.org starts the 09:15 options card and the 16:30 snapshot collection. If it misses one (an outage, its
GitHub token expiring), nothing else would notice: no card that day, and a gap in the training snapshots. A workflow
in bsnn-data, on GitHub's own scheduler (so it doesn't depend on cron-job.org), runs this after each job:

    bsnn-watchdog check                       # the job due now, and whether today's record of it is missing
    bsnn-watchdog check --job card --day 2026-12-21
    bsnn-watchdog report card success <url>   # one Discord line after the workflow re-ran a missing job

The workflow re-runs a missing job once and posts one line to the levels channel's existing webhook, only when it
acted. Holidays are skipped (no card or snapshots on a US stock holiday), and so is a check that runs too late for
a re-run to help (GitHub's schedules can start late).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bsnn import __version__, market_data, paths

CARD_CHAINS = ("QQQ", "^NDX", "SPY", "^SPX", "DIA")   # the chains the card is built from
USER_AGENT = f"bsnn-watchdog/{__version__} (+https://github.com/issyk0704/Black-Scholes-Neural-Networks)"


@dataclass(frozen=True)
class Job:
    name: str
    workflow: str                   # the bsnn-data workflow that does it
    inputs: tuple[str, ...]         # workflow_dispatch inputs for the re-run (gh workflow run -f)
    start: dt.time                  # New York: from when its record should exist ...
    end: dt.time                    # ... and until when a re-run still does the job
    what: str                       # plain words for Discord


JOBS = {
    # A manual post as a separate card: the scheduled slot (08:30-10:30) may have passed.
    "card": Job("card", "levels.yml", ("post_now=true", "new_message=true"), dt.time(9, 40), dt.time(15, 30),
                "the 09:15 options card"),
    # The collector saves until 20:00 New York, while quotes still hold their closing values.
    "collect": Job("collect", "collect.yml", ("force=false",), dt.time(16, 45), dt.time(19, 45),
                   "the 16:30 options snapshots"),
}
HALF_DAY_CARD_END = dt.time(12, 30)   # stocks close at 13:00: a card after that is no use


def new_york(now=None) -> pd.Timestamp:
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    return (now.tz_localize("UTC") if now.tzinfo is None else now).tz_convert(market_data.MARKET_TZ)


def window_end(job: Job, day: dt.date) -> dt.time:
    return HALF_DAY_CARD_END if job.name == "card" and market_data.early_close(day) else job.end


def due_job(now=None) -> Job | None:
    """The job whose re-run window ``now`` falls in, on an NYSE trading day; None otherwise."""
    ny = new_york(now)
    if not market_data.business_day(ny.date()):
        return None
    for job in JOBS.values():
        if job.start <= ny.time() < window_end(job, ny.date()):
            return job
    return None


def card_posted(day: dt.date, data_dir: Path) -> bool:
    """levels_posted.txt keeps only the latest day's posts ("2026-12-21 daily", "2026-12-21 manual-10:02" ...)."""
    marker = data_dir / "levels_posted.txt"
    lines = marker.read_text().splitlines() if marker.exists() else []
    return any(line.split()[:1] == [f"{day:%Y-%m-%d}"] for line in lines)


def chains_missing(day: dt.date, data_dir: Path) -> list[str]:
    taken = pd.Timestamp(day.isoformat() + " 16:30", tz=market_data.MARKET_TZ)
    return [ticker for ticker in CARD_CHAINS
            if not market_data.option_snapshot_path(ticker, taken, data_dir / "options").exists()]


def problem(job: Job, day: dt.date, data_dir: Path) -> str | None:
    """Why today's record of ``job`` is missing, or None if it's there."""
    if job.name == "card":
        return None if card_posted(day, data_dir) else "no card was recorded"
    missing = chains_missing(day, data_dir)
    return f"no snapshot of {', '.join(missing)}" if missing else None


def check(now=None, job_name: str | None = None, data_dir: Path | None = None) -> dict:
    """What the workflow should do: {"job", "workflow", "inputs", "day", "reason"}; job "" = nothing."""
    ny = new_york(now)
    job = JOBS[job_name] if job_name else due_job(ny)
    if job is None:
        return {"job": "", "workflow": "", "inputs": "", "day": f"{ny:%Y-%m-%d}",
                "reason": "nothing to check now (a holiday, a weekend or outside both windows)"}
    reason = problem(job, ny.date(), Path(data_dir or paths.DATA_DIR))
    return {"job": job.name if reason else "", "workflow": job.workflow if reason else "",
            "inputs": " ".join(job.inputs) if reason else "", "day": f"{ny:%Y-%m-%d}",
            "reason": reason or f"{job.what} ran: nothing to do"}


def report_text(job_name: str, result: str, url: str, day: dt.date, reason: str = "") -> str:
    job = JOBS[job_name]
    why = f" ({reason})" if reason else ""
    head = f"🛡️ Watchdog, {day:%a %d %b}: {job.what} hadn't run{why}, so it re-ran it"
    if result == "success":
        return f"{head}: ✅ done."
    return f"{head}, and the re-run {'failed' if result == 'failure' else 'did not finish'} ❌ {url}"


def post_line(webhook_url: str, text: str) -> None:
    request = urllib.request.Request(webhook_url, data=json.dumps({"content": text}).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=20) as response:  # raises on HTTP errors
        if response.status not in (200, 204):
            raise RuntimeError(f"Discord answered {response.status}")


def _write_outputs(values: dict) -> None:
    lines = "".join(f"{key}={value}\n" for key, value in values.items())
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(lines)
    print(lines, end="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bsnn-watchdog", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="the job due now, and whether today's record of it is missing")
    c.add_argument("--job", choices=sorted(JOBS), help="check this job whatever the time")
    c.add_argument("--day", help="check this New York day (YYYY-MM-DD) instead of today; needs --job")
    r = sub.add_parser("report", help="post the Discord line after a re-run")
    r.add_argument("job", choices=sorted(JOBS))
    r.add_argument("result", help="the re-run's conclusion: success, failure, ...")
    r.add_argument("url", nargs="?", default="", help="the re-run's page")
    r.add_argument("--reason", default="", help="why it was re-run (check's reason)")
    args = parser.parse_args(argv)

    if args.command == "check":
        if args.day and not args.job:
            parser.error("--day needs --job")
        now = pd.Timestamp(args.day + " 12:00", tz=market_data.MARKET_TZ) if args.day else None
        _write_outputs(check(now, args.job))
        return 0

    text = report_text(args.job, args.result, args.url, new_york().date(), args.reason)
    print(text)
    webhook = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not webhook:
        print("DISCORD_WEBHOOK_URL is not set: nothing posted.", file=sys.stderr)
        return 1
    post_line(webhook, text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
