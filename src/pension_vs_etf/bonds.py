"""Returns of constant-maturity government bond ladders, and of hedging them into euros.

A ladder holds par bonds of a few fixed maturities in fixed weights and buys them again at every
observation date. Between two dates each bond earns its exact repricing return: it is bought at
par on the first date and valued on the second, at a maturity shorter by the elapsed time and on
the second date's curve. The return therefore includes the carry, the change of the curve and
the roll-down, and the same code serves daily and monthly dates. Two kinds of curve are
supported, as the archive stores them:

- `SpotCurve`: the six Svensson parameters of a spot curve with continuous compounding (the ECB
  euro area curves `YC`, from 2004-09-06), priced as bonds with annual coupons;
- `ParCurve`: par yields at a few maturities, with annual coupons (Bundesbank, Banca d'Italia BTP
  benchmarks) or semiannual coupons (US Treasury constant maturity yields). Yields between two
  stored maturities are interpolated linearly; outside the stored range the nearest one is used.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from pension_vs_etf import archive

log = logging.getLogger(__name__)

DAYS_PER_YEAR = 365.0
MAX_GAP_DAYS = 31  # a longer gap between two dates means missing data, not a holiday
MAX_RATE_AGE_DAYS = 10  # an older short rate is not used for the hedge carry
# A gap that ends after this date cuts into the simulations from 2000: warn about it.
WARN_AFTER = pd.Timestamp("1997-12-31")
SVENSSON_FIELDS = ("beta0", "beta1", "beta2", "beta3", "tau1", "tau2")

# Provisional weights of the ladders, to be calibrated on each benchmark index in module 2.
# Euro: a modified duration of about 6.6. US: about 5.1, nearer the duration of the US
# Treasury index; with 6.6 the ladder gained too much when rates fell, as in 2008.
EURO_GOVERNMENT_WEIGHTS = {2.0: 0.25, 5.0: 0.30, 10.0: 0.25, 20.0: 0.20}
US_TREASURY_WEIGHTS = {2.0: 0.40, 5.0: 0.30, 10.0: 0.20, 20.0: 0.10}
# Before the ECB curve starts (2004-09-06), euro area government bonds are an equal mix of a
# Bund ladder and a BTP ladder. From 2004-09 to 2012 this mix stayed within 0.65 points a year
# of the ladder on the ECB curve; no other share of Bund did better over 2004-2026.
EARLY_EURO_MIX = {"bund": 0.5, "btp": 0.5}

# Series of config/series.csv that the ladders use.
ECB_SVENSSON = {field: f"ecb_svensson_all_{field}" for field in SVENSSON_FIELDS}
# The Bund maturities stop at 20 years: the 30-year yield starts only in 2000-08.
BUND = {float(years): f"bund_{years}y" for years in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20)}
BTP = {3.0: "btp_3y", 5.0: "btp_5y", 10.0: "btp_10y", 30.0: "btp_30y"}
UST = {1.0: "ust_1y", 2.0: "ust_2y", 3.0: "ust_3y", 5.0: "ust_5y", 7.0: "ust_7y",
       10.0: "ust_10y", 20.0: "ust_20y"}
# Short rates of the currency hedge, the same maturity on both sides (see `hedge_carry`): the
# 3-month government rates, and the 1-year ones before the ECB curve starts in 2004-09.
EUR_SHORT_RATE, EUR_SHORT_RATE_EARLY = "ecb_yield_curve_aaa_3m", "bund_1y"
USD_SHORT_RATE, USD_SHORT_RATE_EARLY = "ust_3m", "ust_1y"
SERIES_USED = sorted({*ECB_SVENSSON.values(), *BUND.values(), *BTP.values(), *UST.values(),
                      EUR_SHORT_RATE, EUR_SHORT_RATE_EARLY, USD_SHORT_RATE,
                      USD_SHORT_RATE_EARLY})


class Curve(Protocol):
    def bond_returns(self, maturity: float) -> pd.Series: ...


def year_fractions(index: pd.DatetimeIndex) -> np.ndarray:
    """Years elapsed since the previous date, for every date (NaN for the first one)."""
    days = np.diff(index.values).astype("timedelta64[D]").astype(float)
    return np.concatenate([[np.nan], days / DAYS_PER_YEAR])


def payment_times(maturity: float, frequency: int) -> np.ndarray:
    """Times in years from issue to every payment of a bond: the coupons, the last one with the
    principal."""
    periods = maturity * frequency
    if periods < 1 or abs(periods - round(periods)) > 1e-9:
        raise ValueError(f"a maturity of {maturity} years needs a whole number of coupons")
    return np.arange(1, round(periods) + 1) / frequency


def interpolate(maturities: np.ndarray, values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """For every row of `values` (yields at the sorted `maturities`), the yield at the row's
    target maturity: linear between stored maturities, the nearest one outside them."""
    last = len(maturities) - 1
    upper = np.searchsorted(maturities, targets).clip(0, last)
    lower = np.where(targets >= maturities[last], last, (upper - 1).clip(0))
    span = maturities[upper] - maturities[lower]
    weight = np.divide(targets - maturities[lower], span, out=np.zeros(len(targets)),
                       where=span > 0)
    rows = np.arange(len(targets))
    return values[rows, lower] * (1 - weight) + values[rows, upper] * weight


def svensson(params: pd.DataFrame, times: np.ndarray) -> np.ndarray:
    """Spot rates (decimals, continuous compounding) from Svensson parameters given in percent
    and years: one row per row of `params`, at `times` in years (one row for all, or one per
    row of `params`)."""
    t = np.atleast_2d(times)
    b0, b1, b2, b3, t1, t2 = (params[field].to_numpy(dtype=float)[:, None]
                              for field in SVENSSON_FIELDS)
    x1, x2 = t / t1, t / t2
    a1 = (1 - np.exp(-x1)) / x1
    a2 = (1 - np.exp(-x2)) / x2
    return (b0 + b1 * a1 + b2 * (a1 - np.exp(-x1)) + b3 * (a2 - np.exp(-x2))) / 100


def _elapsed(index: pd.DatetimeIndex, frequency: int) -> np.ndarray:
    elapsed = year_fractions(index)
    if len(index) > 1:
        shortest, longest = np.nanmin(elapsed[1:]), np.nanmax(elapsed[1:])
        if shortest <= 0 or longest >= 1 / frequency:
            raise ValueError("the dates must be distinct and close enough that no coupon falls "
                             "between two of them")
    return elapsed


@dataclass(frozen=True)
class SpotCurve:
    """A spot curve given by its Svensson parameters on each date."""

    params: pd.DataFrame  # columns SVENSSON_FIELDS, indexed by date
    frequency: int = 1

    def bond_returns(self, maturity: float) -> pd.Series:
        """Return of a par bond bought on each previous date, valued on each date."""
        times = payment_times(maturity, self.frequency)
        params = self.params.sort_index()
        elapsed = _elapsed(params.index, self.frequency)
        discount = np.exp(-svensson(params, times) * times)
        coupon = (1 - discount[:, -1]) / discount.sum(axis=1) * self.frequency
        later = times[None, :] - elapsed[1:, None]
        discount_later = np.exp(-svensson(params.iloc[1:], later) * later)
        price = ((coupon[:-1, None] / self.frequency * discount_later).sum(axis=1)
                 + discount_later[:, -1])
        return pd.Series(np.concatenate([[np.nan], price - 1]), index=params.index,
                         name=f"{maturity:g}y")


@dataclass(frozen=True)
class ParCurve:
    """Par yields, in percent, at a few maturities (the columns, in years) on each date."""

    yields: pd.DataFrame
    frequency: int

    def bond_returns(self, maturity: float) -> pd.Series:
        """Return of a par bond bought on each previous date, valued on each date."""
        times = payment_times(maturity, self.frequency)
        frame = self.yields.sort_index().sort_index(axis=1)
        maturities = frame.columns.to_numpy(dtype=float)
        values = frame.to_numpy(dtype=float) / 100
        elapsed = _elapsed(frame.index, self.frequency)
        coupon = interpolate(maturities, values, np.full(len(frame), float(maturity)))
        later_yield = interpolate(maturities, values[1:], maturity - elapsed[1:])
        later = times[None, :] - elapsed[1:, None]
        f = self.frequency
        discount = (1 + later_yield[:, None] / f) ** (-f * later)
        price = (coupon[:-1, None] / f * discount).sum(axis=1) + discount[:, -1]
        return pd.Series(np.concatenate([[np.nan], price - 1]), index=frame.index,
                         name=f"{maturity:g}y")


def ladder_returns(curve: Curve, weights: Mapping[float, float]) -> pd.Series:
    """Return of a ladder rebalanced to fixed weights on every date (NaN on the first date)."""
    if not weights or abs(sum(weights.values()) - 1) > 1e-9:
        raise ValueError("the weights of a ladder must add up to 1")
    parts = [curve.bond_returns(maturity) * weight for maturity, weight in weights.items()]
    return pd.concat(parts, axis=1).sum(axis=1, min_count=len(parts)).rename("ladder")


def hedge_carry(index: pd.DatetimeIndex, home: pd.Series, foreign: pd.Series) -> pd.Series:
    """Extra return from hedging a foreign-currency asset into the home currency, for every
    period between two dates of `index`: the difference of the short rates (in percent, the
    last values known at the start of the period) times the elapsed time. This is covered
    interest parity with government bill rates on both sides; the forward points of a real
    hedge follow interbank rates, so the carry is only close to them. A rate older than
    `MAX_RATE_AGE_DAYS` is not used: the carry is NaN, so the gap shows as missing returns."""
    starts = index[:-1]
    age = pd.Timedelta(days=MAX_RATE_AGE_DAYS)
    home_rate = home.sort_index().reindex(starts, method="ffill", tolerance=age).to_numpy()
    foreign_rate = foreign.sort_index().reindex(starts, method="ffill", tolerance=age).to_numpy()
    carry = (home_rate - foreign_rate) / 100 * year_fractions(index)[1:]
    return pd.Series(np.concatenate([[np.nan], carry]), index=index, name="carry")


def splice(primary: pd.Series, fallback: pd.Series) -> pd.Series:
    """Returns of `fallback` until `primary` has its first return, then those of `primary`."""
    start = primary.dropna().index[0]
    return pd.concat([fallback[fallback.index < start], primary[primary.index >= start]])


def from_first_return(returns: pd.Series) -> pd.Series:
    """The returns from the date before the first valid one, which becomes the base date (NaN).
    A missing return after that is an error: it would hide a gap in the data."""
    first = returns.first_valid_index()
    if first is None:
        raise ValueError(f"{returns.name}: no returns")
    position = returns.index.get_loc(first)
    trimmed = returns.iloc[max(position - 1, 0):].copy()
    gaps = trimmed.iloc[1:].isna()
    if gaps.any():
        raise ValueError(f"{returns.name}: missing return on {gaps.idxmax().date()}")
    trimmed.iloc[0] = np.nan
    return trimmed


def calendar_year_returns(returns: pd.Series) -> pd.Series:
    """Compound return of every calendar year (the first year may be a partial one)."""
    growth = (1 + returns.dropna()).groupby(returns.dropna().index.year).prod() - 1
    return growth.rename(returns.name)


def to_levels(returns: pd.Series, base: float = 100.0) -> pd.Series:
    """An index that starts at `base` on the first date and compounds the returns after it."""
    return base * (1 + returns.fillna(0.0)).cumprod()


# --- the ladders of the models ------------------------------------------------------------------


def _frame(specs: Mapping[str, archive.SeriesSpec], root: Path,
           columns: Mapping[object, str]) -> pd.DataFrame:
    """The series of `columns` (key -> series id) on the dates they all share, from the end of
    the last gap longer than `MAX_GAP_DAYS` (the US 20-year yield, for example, is missing from
    1987 to 1993)."""
    data = {key: archive.load(specs[series_id], root) for key, series_id in columns.items()}
    frame = pd.concat(data, axis=1, join="inner").sort_index()
    gaps = np.flatnonzero(np.diff(frame.index.values) > np.timedelta64(MAX_GAP_DAYS, "D"))
    if not len(gaps):
        return frame
    kept = frame.iloc[gaps[-1] + 1:]
    if kept.index[0] > WARN_AFTER:
        log.warning("%s: no shared values from %s to %s; the dates before are dropped",
                    ", ".join(columns.values()), frame.index[gaps[-1]].date(),
                    kept.index[0].date())
    return kept


def euro_government(specs: Mapping[str, archive.SeriesSpec], root: Path,
                    weights: Mapping[float, float] = EURO_GOVERNMENT_WEIGHTS) -> pd.Series:
    """Euro area government bonds: the ECB curve of all governments from 2004-09-06, and before
    it the mix `EARLY_EURO_MIX` of a Bund ladder and a BTP ladder on their shared dates."""
    ecb = ladder_returns(SpotCurve(_frame(specs, root, ECB_SVENSSON)), weights)
    bund, btp = _frame(specs, root, BUND), _frame(specs, root, BTP)
    shared = bund.index.intersection(btp.index)
    early = (EARLY_EURO_MIX["bund"] * ladder_returns(ParCurve(bund.loc[shared], 1), weights)
             + EARLY_EURO_MIX["btp"] * ladder_returns(ParCurve(btp.loc[shared], 1), weights))
    return splice(ecb, early).rename("euro_government")


def us_treasuries(specs: Mapping[str, archive.SeriesSpec], root: Path,
                  weights: Mapping[float, float] = US_TREASURY_WEIGHTS) -> pd.Series:
    """US Treasuries in US dollars, from the constant maturity par yields."""
    return ladder_returns(ParCurve(_frame(specs, root, UST), 2), weights).rename("us_treasuries")


def short_rates(specs: Mapping[str, archive.SeriesSpec], root: Path) -> tuple[pd.Series,
                                                                              pd.Series]:
    """The euro and dollar government rates of the hedge: 3 months (the ECB AAA curve and the
    Treasury bill) from the start of the ECB curve, 1 year (Bund and Treasury) before it."""
    switch = archive.load(specs[EUR_SHORT_RATE], root).index[0]
    rates = []
    for later, early in ((EUR_SHORT_RATE, EUR_SHORT_RATE_EARLY),
                         (USD_SHORT_RATE, USD_SHORT_RATE_EARLY)):
        late_rate = archive.load(specs[later], root)
        early_rate = archive.load(specs[early], root)
        rates.append(pd.concat([early_rate[early_rate.index < switch],
                                late_rate[late_rate.index >= switch]]))
    return rates[0].rename("eur_short_rate"), rates[1].rename("usd_short_rate")


def us_treasuries_hedged(specs: Mapping[str, archive.SeriesSpec], root: Path,
                         weights: Mapping[float, float] = US_TREASURY_WEIGHTS) -> pd.Series:
    """US Treasuries hedged into euros: the dollar return plus the carry of the hedge. The
    series ends where the short rates stop: when one source is updated later than another,
    its last dates have no carry yet."""
    local = us_treasuries(specs, root, weights)
    carry = hedge_carry(local.index, *short_rates(specs, root))
    hedged = (local + carry).rename("us_treasuries_hedged_eur")
    return hedged.loc[: carry.last_valid_index()]


LADDERS = {
    "euro_government": euro_government,
    "us_treasuries": us_treasuries,
    "us_treasuries_hedged_eur": us_treasuries_hedged,
}
