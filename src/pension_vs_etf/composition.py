"""Monthly history of the new composition of Fon.Te. Dinamico, and of the two ETF indexes.

The weights are those of the benchmark in the call for managers of July 2025 (45% bonds, 55%
equities), rebalanced every month. Equities are the MSCI indexes of the benchmark. Government
bonds are the ladders of `bonds`. Credit, high yield, emerging market debt and inflation-linked
bonds (21.5%) have no data in the archive: they are rough proxies, a government ladder plus a
share of the excess return of equities, which are too mild in a crisis such as 2008. The variant
`credit_as_government` replaces them with the euro government ladder, taxed as government
bonds, to measure how much they matter.

The sleeves in local currency are held hedged into euros: North America earns its local return
plus the hedge carry (euro minus dollar short rate), like the hedged bonds. Europe in local
currency gets no carry: the archive has no short rates for the pound, the Swiss franc and the
Nordic currencies, about half of the index, so its hedge is assumed to cost nothing.

The result is one row per month with the gross return of the fund's composition, the part of
it that comes from government bonds (taxed at 12.5% instead of 20% in the fund), the returns of
MSCI World and MSCI ACWI in euros (the ETFs) and the euro area inflation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pension_vs_etf import archive, bonds


@dataclass(frozen=True)
class Component:
    name: str
    weight: float
    government: bool  # government or white-list bonds: 62.5% of their result is taxed
    description: str


COMPONENTS = (
    Component("EG00", 0.135, True, "ICE BofA Euro Government"),
    Component("N0Q1", 0.100, True, "ICE BofA Global ex-Euro Government, hedged into euros"),
    Component("EG0I", 0.050, True, "ICE BofA Euro Inflation-Linked Government"),
    Component("DGOV", 0.025, True, "ICE BofA US Emerging Markets External Sovereign, hedged"),
    Component("C0A0", 0.075, False, "ICE BofA US Corporate, hedged into euros"),
    Component("ER00", 0.050, False, "ICE BofA Euro Corporate"),
    Component("HW00", 0.015, False, "ICE BofA Global High Yield, hedged into euros"),
    Component("NA_EUR", 0.110, False, "MSCI North America, net total return in euros"),
    Component("NA_LOC", 0.110, False,
              "MSCI North America, net total return in local currency, hedged into euros"),
    Component("EUROPE_LOC", 0.185, False, "MSCI Europe, net total return, local currency"),
    Component("EM_EUR", 0.085, False, "MSCI Emerging Markets, net total return in euros"),
    Component("PACIFIC_EUR", 0.060, False, "MSCI Pacific, net total return in euros"),
)
WEIGHTS = {c.name: c.weight for c in COMPONENTS}
GOVERNMENT = tuple(c.name for c in COMPONENTS if c.government)
GOVERNMENT_SHARE = sum(c.weight for c in COMPONENTS if c.government)
# The components without data of their own, built as proxies.
PROXIES = ("EG0I", "DGOV", "C0A0", "ER00", "HW00")

# Ladder weights of the proxies (from the first prototype).
INFLATION_LINKED_WEIGHTS = {2.0: 0.20, 5.0: 0.30, 10.0: 0.30, 20.0: 0.20}
EURO_CORPORATE_WEIGHTS = {2.0: 0.35, 5.0: 0.45, 10.0: 0.20}
EXPECTED_INFLATION = 0.02  # yearly, taken out of realised inflation for the linkers
# Share of the equity excess return added to each credit proxy.
EQUITY_BETA = {"DGOV": 0.40, "C0A0": 0.25, "ER00": 0.12, "HW00": 0.45}

MSCI = {
    "NA_EUR": "msci_north_america_netr_eur",
    "NA_LOC": "msci_north_america_netr_loc",
    "EUROPE_LOC": "msci_europe_netr_loc",
    "EM_EUR": "msci_emerging_markets_netr_eur",
    "EM_USD": "msci_emerging_markets_netr_usd",
    "PACIFIC_EUR": "msci_pacific_netr_eur",
    "WORLD_EUR": "msci_world_netr_eur",
    "ACWI_EUR": "msci_acwi_netr_eur",
}
HICP = "hicp_euro_area"
SERIES_USED = sorted({*MSCI.values(), HICP, *bonds.SERIES_USED})
COLUMNS = ["fund", "government", "world", "acwi", "inflation"]
# The last value of a month may fall this many days before its end; an older one means that the
# series stopped before the end of the month. In 2001-2026 the largest gap of the series used,
# a weekend plus a holiday, is 3 days (December 2001, March 2002).
MAX_STALE_DAYS = 4


def month_ends(start: str, end: str) -> pd.DatetimeIndex:
    """The month ends from the month before `start` (the base) to `end`, as 'YYYY-MM'."""
    first, last = pd.Period(start, freq="M"), pd.Period(end, freq="M")
    if last < first:
        raise ValueError(f"the history ends ({end}) before it starts ({start})")
    return pd.period_range(first - 1, last, freq="M").to_timestamp(how="end").normalize()


def monthly_returns(levels: pd.Series, ends: pd.DatetimeIndex) -> pd.Series:
    """Returns between the last values of consecutive months; the first month is the base. A
    month whose last value falls more than `MAX_STALE_DAYS` before its end is refused."""
    months = levels.index.to_period("M")
    last = levels.groupby(months).last()
    last_date = levels.index.to_series(index=levels.index).groupby(months).max()
    last.index = last_date.index = last.index.to_timestamp(how="end").normalize()
    age = (ends.to_series(index=ends) - last_date.reindex(ends)).dt.days
    stale = age > MAX_STALE_DAYS
    if stale.any():
        month = stale.idxmax()
        raise ValueError(f"{levels.name}: the last value of {month:%Y-%m} is on "
                         f"{last_date[month]:%Y-%m-%d}, more than {MAX_STALE_DAYS} days before "
                         f"the end of the month")
    values = last.reindex(ends)
    return (values / values.shift(1) - 1).iloc[1:].rename(levels.name)


def monthly_carry(rates: pd.Series, ends: pd.DatetimeIndex) -> pd.Series:
    """Return of cash over each month: the rate (percent) known at the previous month end, at
    most `MAX_STALE_DAYS` old."""
    known = rates.sort_index().reindex(ends[:-1], method="ffill",
                                       tolerance=pd.Timedelta(days=MAX_STALE_DAYS))
    if known.isna().any():
        raise ValueError(f"{rates.name}: no rate in the {MAX_STALE_DAYS} days before "
                         f"{known.index[known.isna().to_numpy()][0]:%Y-%m-%d}")
    days = np.diff(ends.values).astype("timedelta64[D]").astype(float)
    return pd.Series(known.to_numpy() / 100 * days / bonds.DAYS_PER_YEAR, index=ends[1:])


def _levels(returns: pd.Series) -> pd.Series:
    return bonds.to_levels(bonds.from_first_return(returns))


def component_returns(specs: Mapping[str, archive.SeriesSpec], root: Path, start: str,
                      end: str) -> pd.DataFrame:
    """Monthly returns of every component, of MSCI World and ACWI in euros, and the euro area
    inflation, from `start` to `end` (months as 'YYYY-MM')."""
    missing = [series_id for series_id in SERIES_USED if series_id not in specs]
    if missing:
        raise ValueError(f"series missing from the configuration: {', '.join(missing)}")
    ends = month_ends(start, end)
    msci = {key: monthly_returns(archive.load(specs[series_id], root), ends)
            for key, series_id in MSCI.items()}
    inflation = monthly_returns(archive.load(specs[HICP], root), ends)
    eur_rate, usd_rate = bonds.short_rates(specs, root)
    eur_cash, usd_cash = monthly_carry(eur_rate, ends), monthly_carry(usd_rate, ends)

    def ladder(build, weights=None) -> pd.Series:
        daily = build(specs, root) if weights is None else build(specs, root, weights)
        return monthly_returns(_levels(daily), ends)

    euro_government = ladder(bonds.euro_government)
    treasuries_hedged = ladder(bonds.us_treasuries_hedged)
    table = pd.DataFrame({
        "EG00": euro_government,
        "N0Q1": treasuries_hedged,
        "EG0I": ladder(bonds.euro_government, INFLATION_LINKED_WEIGHTS)
        + inflation - EXPECTED_INFLATION / 12,
        "DGOV": treasuries_hedged + EQUITY_BETA["DGOV"] * (msci["EM_USD"] - usd_cash),
        "C0A0": treasuries_hedged + EQUITY_BETA["C0A0"] * (msci["NA_LOC"] - usd_cash),
        "ER00": ladder(bonds.euro_government, EURO_CORPORATE_WEIGHTS)
        + EQUITY_BETA["ER00"] * (msci["EUROPE_LOC"] - eur_cash),
        "HW00": eur_cash + EQUITY_BETA["HW00"] * (msci["NA_LOC"] - usd_cash),
        "NA_LOC": msci["NA_LOC"] + eur_cash - usd_cash,
        **{name: msci[name] for name in ("NA_EUR", "EUROPE_LOC", "EM_EUR", "PACIFIC_EUR")},
        "world": msci["WORLD_EUR"],
        "acwi": msci["ACWI_EUR"],
        "inflation": inflation,
    })
    missing = table.columns[table.isna().any()].tolist()
    if missing:
        first = table[missing].isna().idxmax().min()
        raise ValueError(f"no monthly value from {first:%Y-%m} for: {', '.join(missing)}; "
                         f"check [history] start and end")
    table.index.name = "month"
    return table


def government_components(credit_as_government: bool = False) -> list[str]:
    """The components taxed as government bonds; in the variant, the proxies too, since they
    then hold euro government bonds."""
    names = set(GOVERNMENT) | (set(PROXIES) if credit_as_government else set())
    return [name for name in WEIGHTS if name in names]


def government_share(credit_as_government: bool = False) -> float:
    return sum(WEIGHTS[name] for name in government_components(credit_as_government))


def history(components: pd.DataFrame, credit_as_government: bool = False) -> pd.DataFrame:
    """The monthly table of the simulation: `COLUMNS`."""
    returns = components[list(WEIGHTS)].copy()
    if credit_as_government:
        for name in PROXIES:
            returns[name] = components["EG00"]
    weights = pd.Series(WEIGHTS)
    if abs(weights.sum() - 1) > 1e-12:
        raise ValueError("the weights of the composition must add up to 1")
    government = government_components(credit_as_government)
    return pd.DataFrame({
        "fund": returns.mul(weights).sum(axis=1),
        "government": returns[government].mul(weights[government]).sum(axis=1),
        "world": components["world"],
        "acwi": components["acwi"],
        "inflation": components["inflation"],
    })


def whole_periods(index: pd.DatetimeIndex, years: int = 5) -> list[tuple[int, int]]:
    """The first and last year of every period of `years` calendar years in a monthly history,
    from its first whole year on. Empty when less than a period would be left without one."""
    start = index[0].year + (index[0].month > 1)
    end = index[-1].year - (index[-1].month < 12)
    if len(index) < 2 * 12 * years:
        return []
    return [(first, first + years - 1) for first in range(start, end - years + 2, years)]


def without_years(components: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """The history without the calendar years from `first` to `last`. The months before and
    after them become neighbours, so a few blocks of the bootstrap join the two."""
    years = components.index.year
    return components[(years < first) | (years > last)]
