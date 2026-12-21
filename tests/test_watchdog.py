import datetime as dt

import pandas as pd
import pytest

from bsnn import watchdog


def ny(text):
    return pd.Timestamp(text, tz="America/New_York")


@pytest.mark.parametrize("when, job", [
    ("2026-12-21 10:30", "card"),      # Monday morning, after the 09:15 card
    ("2026-12-21 09:30", None),        # before the card's record is due
    ("2026-12-21 15:45", None),        # too late for a card to help
    ("2026-12-21 18:15", "collect"),   # after the 16:30 collection
    ("2026-12-21 20:00", None),        # quotes no longer usable: a re-run would save nothing
    ("2026-12-24 10:30", "card"),      # Christmas Eve morning
    ("2026-12-24 12:45", None),        # Christmas Eve: stocks close at 13:00
    ("2026-12-24 18:15", "collect"),   # Christmas Eve: the collection still runs
    ("2026-12-25 10:30", None),        # Christmas Day
    ("2027-01-01 18:15", None),        # New Year's Day
    ("2026-12-26 10:30", None),        # Saturday
])
def test_due_job(when, job):
    due = watchdog.due_job(ny(when))
    assert (due.name if due else None) == job


def test_the_schedule_lands_in_both_windows_in_winter_and_summer():
    """The workflow's crons (15:30 and 23:15 UTC) fall inside the windows whether New York is on EST or EDT."""
    for day in ("2026-12-21", "2027-06-21"):
        assert watchdog.due_job(pd.Timestamp(f"{day} 15:30", tz="UTC")).name == "card"
        assert watchdog.due_job(pd.Timestamp(f"{day} 23:15", tz="UTC")).name == "collect"


def test_a_missing_card_is_re_run_as_a_separate_card(tmp_path):
    (tmp_path / "levels_posted.txt").write_text("2026-12-18 daily\n2026-12-18 update-10:45\n")
    out = watchdog.check(ny("2026-12-21 10:30"), data_dir=tmp_path)
    assert out["job"] == "card" and out["workflow"] == "levels.yml"
    assert out["inputs"] == "post_now=true new_message=true"
    assert out["reason"] == "no card was recorded"


@pytest.mark.parametrize("entry", ["daily", "manual-10:02"])
def test_a_posted_card_needs_nothing(tmp_path, entry):
    (tmp_path / "levels_posted.txt").write_text(f"2026-12-21 {entry}\n")
    assert watchdog.check(ny("2026-12-21 10:30"), data_dir=tmp_path)["job"] == ""


def test_missing_snapshots_are_named_and_re_collected(tmp_path):
    options = tmp_path / "options"
    options.mkdir()
    for ticker in ("QQQ", "SPY", "DIA"):
        (options / f"{ticker}_options_2026-12-21.csv.gz").write_bytes(b"x")
    (options / "^NDX_options_2026-12-18.csv.gz").write_bytes(b"x")   # an older day doesn't count
    out = watchdog.check(ny("2026-12-21 18:15"), data_dir=tmp_path)
    assert out["job"] == "collect" and out["workflow"] == "collect.yml" and out["inputs"] == "force=false"
    assert out["reason"] == "no snapshot of ^NDX, ^SPX"
    for ticker in ("^NDX", "^SPX"):
        (options / f"{ticker}_options_2026-12-21.csv.gz").write_bytes(b"x")
    assert watchdog.check(ny("2026-12-21 18:15"), data_dir=tmp_path)["job"] == ""


def test_nothing_is_due_on_a_holiday(tmp_path):
    out = watchdog.check(ny("2026-12-25 10:30"), data_dir=tmp_path)
    assert out["job"] == "" and "holiday" in out["reason"]


def test_report_lines():
    day = dt.date(2026, 12, 21)
    assert watchdog.report_text("card", "success", "", day, "no card was recorded") == (
        "🛡️ Watchdog, Mon 21 Dec: the 09:15 options card hadn't run (no card was recorded), so it re-ran it: ✅ done.")
    assert watchdog.report_text("collect", "failure", "https://x/runs/1", day).endswith(
        "re-ran it, and the re-run failed ❌ https://x/runs/1")
    assert "did not finish" in watchdog.report_text("collect", "timeout", "u", day)


def test_check_cli_writes_github_outputs(tmp_path, monkeypatch, capsys):
    out_file = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out_file))
    monkeypatch.setattr(watchdog.paths, "DATA_DIR", tmp_path)
    assert watchdog.main(["check", "--job", "card", "--day", "2026-12-21"]) == 0
    written = out_file.read_text(encoding="utf-8")
    assert "job=card\n" in written and "workflow=levels.yml\n" in written and "day=2026-12-21\n" in written


def test_report_without_a_webhook_fails_without_posting(monkeypatch):
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    monkeypatch.setattr(watchdog, "post_line", lambda *a: pytest.fail("posted"))
    assert watchdog.main(["report", "card", "success"]) == 1
