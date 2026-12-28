import datetime as dt

import numpy as np
import pandas as pd
import pytest

from bsnn import contracts, levels, levels_cli, levels_record, levels_scorecard


def test_expiry_is_the_third_friday():
    assert contracts.expiry(2026, 12) == dt.date(2026, 12, 18)
    assert contracts.expiry(2027, 3) == dt.date(2027, 3, 19)


@pytest.mark.parametrize("day, expected", [
    ("2026-11-13", ["NQZ26.CME", "NQH27.CME"]),
    ("2026-12-18", ["NQZ26.CME", "NQH27.CME"]),  # expiry day: Dec still listed (it settles at the open)
    ("2026-12-19", ["NQH27.CME", "NQM27.CME"]),
])
def test_quarterly_contracts(day, expected):
    assert contracts.quarterly_contracts("NQ", pd.Timestamp(day).date()) == expected


def test_dow_contracts_trade_on_cbot():
    assert contracts.quarterly_contracts("YM", dt.date(2026, 11, 13)) == ["YMZ26.CBT", "YMH27.CBT"]


@pytest.mark.parametrize("day, expected", [
    ("2026-12-11", "NQZ26.CME"),                       # the Friday before: NQ1! still on Dec
    ("2026-12-14 17:59-05:00", "NQZ26.CME"),           # Monday of expiry week, before the futures open
    ("2026-12-14 18:00-05:00", "NQH27.CME"),           # Tuesday's session has opened: NQ1! is on Mar
    ("2026-12-14T23:30:00Z", "NQH27.CME"),             # the same evening in UTC
    ("2026-12-15", "NQH27.CME"),
    ("2026-12-18", "NQH27.CME"),                       # expiry day
    ("2026-12-21", "NQH27.CME"),                       # after expiry Mar is the front
])
def test_the_card_rolls_with_tradingviews_nq1_on_the_tuesday_of_expiry_week(day, expected):
    assert contracts.active_contract("NQ", day) == expected


def test_the_roll_day_and_markets_without_the_rule():
    assert contracts.roll_day("NQZ26.CME") == dt.date(2026, 12, 15)
    assert contracts.active_contract("YM", "2026-12-15") == "YMH27.CBT"
    assert contracts.futures_ticker("NQ", "2026-12-10") == "NQZ26.CME"   # never the continuous NQ=F
    assert contracts.active_contract("GC", "2026-12-10") is None
    assert contracts.futures_ticker("GC", "2026-12-10") == "GC=F"


@pytest.mark.parametrize("ticker, name", [("NQZ26.CME", "Dec 26"), ("YMH27.CBT", "Mar 27"), ("NQ=F", "front")])
def test_contract_name(ticker, name):
    assert contracts.contract_name(ticker) == name


def snapshot(ticker=None):
    raw = pd.DataFrame({"underlyingPrice": [100.0], "futuresPrice": [4_150.0], "snapshotTime": ["2026-12-09T21:30:00Z"]})
    return raw.assign(futuresTicker=ticker) if ticker else raw


def test_ratio_is_unchanged_while_the_contract_is_the_same():
    nq = levels.instruments.resolve("NQ")
    assert levels.futures_ratio(nq, snapshot("NQZ26.CME"), "NQZ26.CME") == pytest.approx(41.5)
    assert levels.futures_ratio(nq, snapshot("NQZ26.CME")) == pytest.approx(41.5)


def test_ratio_moves_to_the_new_contract_on_the_switch_day(monkeypatch):
    prices = {"NQZ26.CME": 28_000.0, "NQH27.CME": 28_330.0, "NQ=F": 28_000.0}
    monkeypatch.setattr(levels.market_data, "latest_price", lambda t: prices[t])
    nq = levels.instruments.resolve("NQ")
    switched = levels.futures_ratio(nq, snapshot("NQZ26.CME"), "NQH27.CME")
    assert switched == pytest.approx(41.5 * 28_330 / 28_000)  # levels shift up with the contract, ~1.2%
    old = levels.futures_ratio(nq, snapshot(), "NQZ26.CME")  # an older snapshot priced NQ=F, the same contract
    assert old == pytest.approx(41.5)


def test_a_failed_switch_price_leaves_the_market_out(monkeypatch):
    def down(ticker):
        raise OSError("Yahoo is down")

    monkeypatch.setattr(levels.market_data, "latest_price", down)
    with pytest.raises(OSError):
        levels.futures_ratio(levels.instruments.resolve("NQ"), snapshot("NQZ26.CME"), "NQH27.CME")


def test_card_and_record_name_the_contract():
    from test_levels import sample_levels

    card_levels = sample_levels(source="QQQ", ratio=41.4, measured_at=745.74, contract="NQH27.CME")
    assert levels_cli.market_embed(card_levels, 30_900.0)["description"].startswith("In NQ Mar 27 prices. ")
    assert levels_record.market_record(card_levels, 30_900.0)["futures_ticker"] == "NQH27.CME"
    continuous = sample_levels(source="QQQ", ratio=41.4, measured_at=745.74)
    assert levels_cli.market_embed(continuous, 30_900.0)["description"].startswith("In NQ prices. ")


def test_prices_come_from_our_contract(monkeypatch):
    monkeypatch.setattr(levels_cli.market_data, "latest_price", {"NQH27.CME": 28_330.0}.get)
    monkeypatch.setattr(contracts.pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp("2026-12-15", tz=tz)))
    assert levels_cli.current_prices(["NQ"]) == {"NQ": 28_330.0}


def _feeds(monkeypatch, futures=28_330.0, etf=640.0, ratio=41.25):
    """Yahoo's futures quote (ten minutes old in the session) and the ETF at its live price, with the ratio."""
    asked = []
    monkeypatch.setattr(levels_cli.market_data, "latest_price", {"NQH27.CME": futures, "QQQ": etf}.get)
    monkeypatch.setattr(levels_cli.market_data, "matching_futures_price",
                        lambda underlying, futures_ticker, spot: asked.append((underlying, futures_ticker)) or spot * ratio)
    monkeypatch.setattr(contracts.pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp("2026-12-15", tz=tz)))
    return asked


def test_inside_the_cash_session_the_card_is_priced_live_from_its_etf(monkeypatch):
    """15 Dec 2026: the 10:45 / 12:45 / 14:45 cards matched the market ten minutes before they posted (Yahoo's
    futures lag); in the session the price is the ETF's live price times the shared-minute ratio."""
    asked = _feeds(monkeypatch)
    at_1045 = pd.Timestamp("2026-12-15 10:45", tz="America/New_York").tz_convert("UTC")
    assert levels_cli.current_prices(["NQ"], at_1045) == {"NQ": 640.0 * 41.25}
    assert asked == [("QQQ", "NQH27.CME")]


def test_outside_the_session_the_card_keeps_the_futures_own_price(monkeypatch):
    asked = _feeds(monkeypatch)
    for when in ("2026-12-15 09:15", "2026-12-15 16:00", "2026-12-12 11:00"):    # pre-open, the close, a Saturday
        at = pd.Timestamp(when, tz="America/New_York").tz_convert("UTC")
        assert levels_cli.current_prices(["NQ"], at) == {"NQ": 28_330.0}
    assert asked == []


def test_without_the_etf_the_card_falls_back_to_the_futures_price(monkeypatch):
    _feeds(monkeypatch)
    def broken(*_):
        raise ValueError("no shared minute")
    monkeypatch.setattr(levels_cli.market_data, "matching_futures_price", broken)
    at = pd.Timestamp("2026-12-15 12:45", tz="America/New_York").tz_convert("UTC")
    assert levels_cli.current_prices(["NQ"], at) == {"NQ": 28_330.0}


@pytest.mark.parametrize("ticker, after", [("NQZ26.CME", "NQH27.CME"), ("ESH27.CME", "ESM27.CME"),
                                           ("YMU27.CBT", "YMZ27.CBT")])
def test_the_contract_after(ticker, after):
    assert contracts.following(ticker) == after


def test_a_contract_has_expired_the_day_after_its_last():
    assert not contracts.has_expired("NQZ26.CME", "2026-12-18")
    assert contracts.has_expired("NQZ26.CME", "2026-12-19")
    assert not contracts.has_expired("NQ=F", "2030-01-01") and not contracts.has_expired("GC=F", "2030-01-01")


def test_each_card_is_scored_against_the_contract_it_was_posted_in(tmp_path):
    import json

    (tmp_path / "2026-12-10.jsonl").write_text(json.dumps({"kind": "scheduled", "markets": [{
        "symbol": "NQ", "session": "2026-12-10", "futures_price": 28_330.0, "futures_ticker": "NQH27.CME",
        "horizons": [{"covers": ["day"], "end": "2026-12-10", "move_pct": 0.01, "call_wall_futures": 28_500.0,
                      "put_wall_futures": 28_100.0}]}]}) + "\n", encoding="utf-8")
    assert levels_scorecard.morning_cards(tmp_path)["ticker"].tolist() == ["NQH27.CME"]
