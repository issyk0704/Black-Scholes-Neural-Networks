"""Which futures contract the levels use for the equity-index futures (NQ, ES, YM, RTY).

Our rule: the contract TradingView's continuous chart (NQ1!, ES1!, YM1!) shows, so the card and the chart agree on
every level: the front quarterly contract until the Tuesday of its expiry week, then the next one, from that CME
day's session (18:00 New York the evening before). Market Lab's Options page uses the same rule (lab.gamma).

Until 13 Dec 2026 the rule followed Yahoo's open interest per contract, but that ran a day or more stale in the roll
week (Dec 277,505 against Mar 21,365 the weekend before TradingView rolled), and when it couldn't be read the card
fell back to Yahoo's continuous NQ=F, which stays on the old contract until expiry. The two contracts differ by the
cost of carry (NQ Mar vs Dec is about 1%, 275+ points), so either would shift every level against the chart.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from bsnn import instruments

QUARTER_CODES = {3: "H", 6: "M", 9: "U", 12: "Z"}
MONTHS = {code: month for month, code in QUARTER_CODES.items()}
EXCHANGES = {"NQ": "CME", "ES": "CME", "RTY": "CME", "YM": "CBT"}  # Yahoo's suffix for each root


def expiry(year: int, month: int) -> dt.date:
    """Equity-index futures expire on the third Friday of the contract month."""
    first = dt.date(year, month, 1)
    return first + dt.timedelta(days=(4 - first.weekday()) % 7 + 14)


def quarterly_contracts(root: str, day: dt.date, count: int = 2) -> list[str]:
    """The next ``count`` quarterly contracts not yet expired on ``day``, nearest first, e.g.
    ["NQZ26.CME", "NQH27.CME"]."""
    found, year, month = [], day.year, day.month
    while len(found) < count:
        if month in QUARTER_CODES and expiry(year, month) >= day:
            found.append(f"{root}{QUARTER_CODES[month]}{year % 100:02d}.{EXCHANGES[root]}")
        month, year = (1, year + 1) if month == 12 else (month + 1, year)
    return found


def contract_name(ticker: str) -> str:
    """"NQZ26.CME" -> "Dec 26"; a continuous symbol such as "NQ=F" -> "front" (Yahoo's own roll)."""
    code = ticker.split(".")[0]
    if "." not in ticker or len(code) < 3 or code[-3] not in MONTHS:
        return "front"
    return f"{dt.date(2000, MONTHS[code[-3]], 1):%b} {code[-2:]}"


TV_ROLL_DAYS = 3                       # TradingView's NQ1! moves on on the Tuesday of expiry week
FUTURES_DAY_STARTS = dt.time(18, 0)    # a CME day opens at 18:00 New York the evening before
NY = "America/New_York"


def contract_expiry(ticker: str) -> dt.date:
    """"NQZ26.CME" -> 2026-12-18."""
    code = ticker.split(".")[0]
    return expiry(2000 + int(code[-2:]), MONTHS[code[-3]])


def root(ticker: str) -> str:
    """"NQZ26.CME" -> "NQ"."""
    return ticker.split(".")[0][:-3]


def following(ticker: str) -> str:
    """"NQZ26.CME" -> "NQH27.CME"."""
    return quarterly_contracts(root(ticker), contract_expiry(ticker) + dt.timedelta(days=1), count=1)[0]


def has_expired(ticker: str, day=None) -> bool:
    """Whether ``ticker`` is a quarterly contract past its last day at ``day`` (default now)."""
    return contract_name(ticker) != "front" and contract_expiry(ticker) < cme_day(day)


def roll_day(ticker: str) -> dt.date:
    """The CME day TradingView's continuous chart leaves ``ticker`` for the next contract: the Tuesday of its expiry
    week (NQZ26: Tue 15 Dec 2026, so from Monday's 18:00 New York open)."""
    return contract_expiry(ticker) - dt.timedelta(days=TV_ROLL_DAYS)


def cme_day(when=None) -> dt.date:
    """The CME trading day of ``when`` (default now): a time from 18:00 New York is already the next day's session.
    A plain date ("2026-12-10") is that day."""
    stamp = pd.Timestamp(when) if when is not None else pd.Timestamp.now(tz=NY)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(NY)
    day = stamp.date()
    return day + dt.timedelta(days=1) if stamp.time() >= FUTURES_DAY_STARTS else day


def active_contract(symbol: str, day=None) -> str | None:
    """The contract the card uses for ``symbol`` at ``day`` (default now; a time counts from the 18:00 open): the
    front quarterly one until the Tuesday of its expiry week, then the next. None for markets without the rule."""
    if symbol not in EXCHANGES:
        return None
    session = cme_day(day)
    front, following = quarterly_contracts(symbol, session)
    return following if session >= roll_day(front) else front


def futures_ticker(symbol: str, day=None) -> str:
    """The Yahoo symbol to price ``symbol`` with: the active contract, or the instrument's continuous symbol (GC=F)
    for markets without the rule."""
    return active_contract(symbol, day) or instruments.resolve(symbol).price_ticker
