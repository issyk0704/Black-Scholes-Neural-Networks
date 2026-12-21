"""Implied moves and dealer gamma levels from one option-chain snapshot.

Both take a dataset from :func:`bsnn.features.build_dataset` for a single
underlying: one row per quoted contract, with implied vol solved from the mid.

**Implied move.** What the options market is pricing for the size of the move
(not its direction) by each expiry:

- the at-the-money straddle (call + put), roughly the expected absolute move;
- the one-standard-deviation move, S * IV * sqrt(T), the range price stays
  inside about 68% of the time if returns were normal. The straddle is about
  0.8 of it.

**Gamma exposure (GEX).** How much stock dealers must buy or sell per 1% move to
stay hedged, summed over open interest. It uses the common simplifying
assumption that dealers are long the calls and short the puts customers trade.
That isn't always true, so the levels are a guide, not a fact:

- positive net gamma: dealers sell rallies and buy dips, which damps moves;
- negative net gamma: dealers chase the move, which amplifies it;
- call wall: the strike above spot with the most call gamma, often resistance;
- put wall: the strike below spot with the most put gamma, often support.
  (Gamma peaks at the money, so without the above/below rule the "wall" tends to
  be the at-the-money strike, i.e. wherever price happened to be.)
- gamma flip: the price at which net gamma changes sign from negative (below) to positive
  (above), so price above it is calm and below it fast. When spot is fast it is the first
  such crossing above spot; when calm, the first below.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bsnn import market_data, pricing

TRADING_DAYS = 252
CONTRACT_SIZE = 100  # shares (or index units) per contract


def implied_moves(df: pd.DataFrame, max_atm_distance: float = 0.02) -> pd.DataFrame:
    """One row per expiry: ATM strike and IV, straddle, one-sigma move and its range.

    An expiry is skipped when no strike within ``max_atm_distance`` of spot has
    both a call and a put quoted; a far-away "ATM" strike would give a meaningless move.
    """
    rows = []
    for expiry, group in df.groupby("expiry"):
        calls = group[group["is_call"] == 1].set_index("K")
        puts = group[group["is_call"] == 0].set_index("K")
        both = calls.index.intersection(puts.index)
        S, T = group["S"].iloc[0], group["time_to_expiry"].iloc[0]
        if both.empty or np.abs(both - S).min() > max_atm_distance * S:
            continue
        strike = both[np.abs(both - S).argmin()]
        atm_iv = (calls.at[strike, "market_iv"] + puts.at[strike, "market_iv"]) / 2
        straddle = calls.at[strike, "mid"] + puts.at[strike, "mid"]
        move = S * atm_iv * np.sqrt(T)
        rows.append({"expiry": expiry, "days": T * 365, "spot": S, "atm_strike": strike, "atm_iv": atm_iv,
                     "straddle": straddle, "straddle_pct": straddle / S, "move": move, "move_pct": move / S,
                     "low": S - move, "high": S + move})
    return pd.DataFrame(rows).sort_values("days", ignore_index=True) if rows else pd.DataFrame()


def one_day_move(moves: pd.DataFrame, min_days: float = 1.0) -> dict | None:
    """The move priced for one trading day, from the nearest expiry at least ``min_days`` out.

    The same-day expiry is skipped: its implied vol is dominated by the hours left.
    """
    eligible = moves[moves["days"] >= min_days]
    if eligible.empty:
        return None
    row = eligible.iloc[0]
    move = row["spot"] * row["atm_iv"] / np.sqrt(TRADING_DAYS)
    return {"expiry": row["expiry"], "atm_iv": row["atm_iv"], "move": move, "move_pct": move / row["spot"],
            "low": row["spot"] - move, "high": row["spot"] + move}


CALENDAR_DAYS = 365  # implied vols are annualised over calendar time (see market_data.years_to_expiry)


def sessions_through(first_day, last_day) -> int:
    """NYSE trading days from ``first_day`` to ``last_day``, both included (at least one).

    US stock holidays don't count: Christmas week 2026 ends on a holiday Friday, the week's options expire on the
    Thursday, and counting the Friday made the week's 1σ about 12% too wide (five sessions' share of a four-session
    expiry)."""
    days = pd.bdate_range(pd.Timestamp(first_day).normalize(), pd.Timestamp(last_day).normalize())
    return max(sum(market_data.business_day(day.date()) for day in days), 1)


def horizon_move(moves: pd.DataFrame, first_day, last_day, min_days: float = 0.02) -> dict | None:
    """The move priced over the sessions from ``first_day`` to ``last_day``, e.g. a day, a week or a month.

    Takes the last expiry on or before ``last_day`` (the one that spans the horizon),
    or the nearest expiry if none falls inside it. Its total implied variance (ATM vol
    squared times its time to expiry, weekends included) is shared equally among its
    sessions from ``first_day``, and the horizon gets its sessions' share. So when the
    expiry falls on ``last_day`` this is exactly the move that expiry prices, and a
    Monday priced from a Friday expiry gets a fifth of that week, not the weekend's
    share too. Read during the session, today's expiry gives the move still priced to the
    close. Expiries under ``min_days`` (about half an hour) away are skipped.
    """
    eligible = moves[moves["days"] >= min_days]
    if eligible.empty:
        return None
    inside = eligible[pd.to_datetime(eligible["expiry"]) <= pd.Timestamp(last_day)]
    row = inside.iloc[-1] if not inside.empty else eligible.iloc[0]
    share = sessions_through(first_day, last_day) / sessions_through(first_day, row["expiry"])
    move = row["spot"] * row["atm_iv"] * np.sqrt(row["days"] / CALENDAR_DAYS * share)
    return {"expiry": row["expiry"], "atm_iv": row["atm_iv"], "move": move, "move_pct": move / row["spot"],
            "low": row["spot"] - move, "high": row["spot"] + move}


def _gex(df: pd.DataFrame, spot) -> np.ndarray:
    """Signed dollar gamma per 1% move for each contract, if the underlying were at ``spot``.

    A ``contract_size`` column, set by :func:`in_units_of`, overrides :data:`CONTRACT_SIZE`
    (rows added from a chain without one, which are blank, keep the standard size).
    """
    gamma = np.asarray(pricing.greeks(spot, df["K"].to_numpy(), df["time_to_expiry"].to_numpy(),
                                      df["risk_free_rate"].to_numpy(), df["market_iv"].to_numpy(),
                                      df["dividend_yield"].to_numpy(), df["is_call"].to_numpy() > 0)["gamma"])
    sign = np.where(df["is_call"].to_numpy() > 0, 1.0, -1.0)
    size = df["contract_size"].fillna(CONTRACT_SIZE).to_numpy() if "contract_size" in df else CONTRACT_SIZE
    return sign * gamma * df["open_interest"].to_numpy() * size * np.asarray(spot) ** 2 * 0.01


def in_units_of(df: pd.DataFrame, spot: float) -> pd.DataFrame:
    """``df`` restated for an underlying priced at ``spot``, with every contract's dollar gamma unchanged.

    Lets one market's option chains be added together, e.g. NDX options in QQQ
    prices: strikes, spot and option prices scale by spot / df's spot, and the
    contract size scales the other way, so each contract keeps its notional.
    Implied vols and times to expiry don't depend on the price scale.
    """
    scale = spot / float(df["S"].iloc[0])
    size = df["contract_size"] if "contract_size" in df else CONTRACT_SIZE
    prices = {col: df[col] * scale for col in ("S", "K", "bid", "ask", "mid")}
    return df.assign(**prices, contract_size=size / scale)


def within_days(df: pd.DataFrame, max_days: float | None) -> pd.DataFrame:
    return df if max_days is None else df[df["time_to_expiry"] * 365 <= max_days]


def expiring_between(df: pd.DataFrame, first, last) -> tuple[pd.DataFrame, bool]:
    """The contracts expiring from ``first`` to ``last`` (dates, inclusive), or the nearest
    expiry after ``first`` if none do.

    Returns (contracts, True if they expire inside the window).
    """
    expiries = pd.to_datetime(df["expiry"])
    later = df[expiries >= pd.Timestamp(first)]
    inside = later[pd.to_datetime(later["expiry"]) <= pd.Timestamp(last)]
    if not inside.empty or later.empty:
        return inside, True
    return later[later["expiry"] == later["expiry"].min()], False


def front_expiry(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """The contracts expiring today (0DTE), or the nearest expiry if none do.

    Returns (contracts, True if they expire on the snapshot day).
    """
    if df.empty:
        return df, False
    snapshot_day = market_data.market_date(df["snapshot"].iloc[0])
    expiries = pd.to_datetime(df["expiry"])
    today = df[expiries == snapshot_day]
    if not today.empty:
        return today, True
    return df[expiries == expiries.min()], False


def volume_by_strike(df: pd.DataFrame) -> pd.DataFrame:
    """Contracts traded so far in the session, calls and puts, at each strike.

    Shows where activity is concentrated; it can't say whether trades opened or
    closed positions, or who was buying.
    """
    calls = df[df["is_call"] == 1].groupby("K")["volume"].sum()
    puts = df[df["is_call"] == 0].groupby("K")["volume"].sum()
    return pd.concat({"call": calls, "put": puts}, axis=1).fillna(0.0).sort_index()


def gamma_by_strike(df: pd.DataFrame) -> pd.DataFrame:
    """Call, put and net gamma exposure ($ per 1% move) at each strike, at the current spot."""
    gex = df.assign(gex=_gex(df, df["S"].to_numpy()))
    calls = gex[gex["is_call"] == 1].groupby("K")["gex"].sum()
    puts = gex[gex["is_call"] == 0].groupby("K")["gex"].sum()
    out = pd.concat({"call": calls, "put": puts}, axis=1).fillna(0.0)
    return out.assign(net=out["call"] + out["put"]).sort_index()


def gamma_curve(df: pd.DataFrame, spots: np.ndarray) -> np.ndarray:
    """Total net gamma exposure if the underlying moved to each price in ``spots``."""
    return np.array([_gex(df, s).sum() for s in spots])


def gamma_levels(df: pd.DataFrame, width: float = 0.15, points: int = 301) -> dict:
    """Net gamma, call wall, put wall and gamma flip for the contracts in ``df``."""
    spot = float(df["S"].iloc[0])
    by_strike = gamma_by_strike(df)
    spots = spot * np.linspace(1 - width, 1 + width, points)
    curve = gamma_curve(df, spots)
    calls_above = by_strike.loc[by_strike.index > spot, "call"]
    puts_below = by_strike.loc[by_strike.index < spot, "put"]
    return {
        "spot": spot,
        "net": float(by_strike["net"].sum()),
        "call_wall": float(calls_above.idxmax()) if len(calls_above) and calls_above.max() > 0 else np.nan,
        "put_wall": float(puts_below.idxmin()) if len(puts_below) and puts_below.min() < 0 else np.nan,
        "flip": _pivot(spots, curve, spot),
        "curve": (spots, curve),
        "by_strike": by_strike,
    }


def _pivot(x: np.ndarray, y: np.ndarray, spot: float) -> float:
    """The gamma flip: where ``y`` (net gamma against price ``x``, ascending) turns from negative
    below to positive above, nearest to ``spot`` on the side that keeps "above = calm, below =
    fast" true at spot. Fast at spot: the first crossing above it; calm: the first below it.
    Linearly interpolated; NaN when there is none on that side within ``x``.

    The nearest crossing of either kind is not enough: a crossing the other way round (calm
    below, fast above) can sit closer, e.g. thin far-from-the-money strikes 12% below price,
    and would be read upside down.
    """
    crossings = np.where(np.sign(y[:-1]) * np.sign(y[1:]) < 0)[0]
    roots = x[crossings] - y[crossings] * (x[crossings + 1] - x[crossings]) / (y[crossings + 1] - y[crossings])
    rising = y[crossings + 1] > y[crossings]
    at_spot = float(np.interp(spot, x, y))
    if at_spot < 0:
        side = roots[rising & (roots > spot)]
        return float(side.min()) if side.size else np.nan
    side = roots[rising & (roots < spot)]
    return float(side.max()) if side.size else np.nan
